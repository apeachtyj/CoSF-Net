import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch



def sha(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

def load_development(root):
    root = Path(root)
    split = json.loads((root / 'patient_split.json').read_text())
    groups = [set(split[k]) for k in ('train', 'val', 'test')]
    if any((len(split[k]) != len(set(split[k])) for k in split)):
        raise ValueError('Duplicate patient in split')
    if any((groups[i] & groups[j] for i in range(3) for j in range(i))):
        raise ValueError('Patient overlap between splits')
    rows = pd.read_csv(root / 'development/development_rows.csv', dtype={'subject_id': str})
    validate_rows(rows, split, ('train', 'val'), labels=True)
    with np.load(root / 'development/raw.npz', allow_pickle=False) as archive:
        ids, fc = (archive['subject_ids'].astype(str), archive['fc'])
    validate_fc(ids, fc, groups[0] | groups[1])
    return (split, rows, dict(zip(ids, fc)))

def validate_rows(rows, split, names, labels):
    required = ['subject_id', 'group', 'sex', 'baseline_age', 'baseline_ADAS', 't_months']
    if labels:
        required += ['target_ADAS']
    if not set(required) <= set(rows.columns):
        raise ValueError(f'Missing columns: {set(required) - set(rows.columns)}')
    expected = set().union(*(set(split[k]) for k in names))
    if set(rows.subject_id) != expected:
        raise ValueError('Row patient IDs differ from fixed split')
    if 'split' in rows:
        for name in names:
            if set(rows.loc[rows.split == name, 'subject_id']) != set(split[name]):
                raise ValueError('Incorrect row split membership')
    baseline = ['group', 'sex', 'baseline_age', 'baseline_ADAS']
    if rows.groupby('subject_id')[baseline].nunique(dropna=False).gt(1).any().any():
        raise ValueError('Clinical baseline varies across visits of a patient')
    times = pd.to_numeric(rows.t_months, errors='raise').to_numpy(float)
    if not np.isfinite(times).all() or (times <= 0).any():
        raise ValueError('Follow-up must have finite actual t_months > 0')
    if rows.duplicated(['subject_id', 't_months']).any():
        raise ValueError('Duplicate patient/time records')
    if labels and (not np.isfinite(rows.target_ADAS.to_numpy(float)).all()):
        raise ValueError('Missing/nonfinite target; targets are never imputed')

def validate_fc(ids, fc, expected):
    if len(set(ids)) != len(ids) or set(ids) != expected:
        raise ValueError('FC IDs differ from fixed patient split')
    if fc.ndim != 3 or fc.shape[0] != len(ids) or fc.shape[1] != fc.shape[2]:
        raise ValueError('FC must have shape [patients, N, N]')
    if not np.isfinite(fc).all() or not np.allclose(fc, fc.transpose(0, 2, 1), atol=1e-05):
        raise ValueError('FC must be finite and symmetric; no silent FC repair')
    if np.abs(fc).max() > 1.00001:
        raise ValueError('Expected raw Pearson FC in [-1,1]')

class Preprocessor:

    def fit(self, train):
        people = train.drop_duplicates('subject_id')
        x = people[['baseline_age', 'baseline_ADAS']].to_numpy(float)
        if np.isinf(x).any() or np.isnan(x).all(0).any():
            raise ValueError('Invalid training clinical columns')
        self.median = np.nanmedian(x, axis=0)
        x = np.where(np.isnan(x), self.median, x)
        self.mean, self.scale = (x.mean(0), np.maximum(x.std(0), 1e-08))
        self.categories = {k: sorted(people[k].dropna().astype(str).unique()) for k in ['group', 'sex']}
        weights = 1 / train.groupby('subject_id').subject_id.transform('size').to_numpy()
        t = train.t_months.to_numpy(float)
        self.time_mean = float(np.average(t, weights=weights))
        self.time_scale = float(max(np.sqrt(np.average((t - self.time_mean) ** 2, weights=weights)), 1e-08))
        self.fit_subjects = sorted(people.subject_id)
        return self

    def clinical(self, people, enabled=True):
        if not enabled:
            return np.empty((len(people), 0), dtype='float32')
        x = people[['baseline_age', 'baseline_ADAS']].to_numpy(float)
        if np.isinf(x).any():
            raise ValueError('Infinite baseline clinical value')
        parts = [(np.where(np.isnan(x), self.median, x) - self.mean) / self.scale]
        for key, categories in self.categories.items():
            values = people[key].fillna('__MISSING__').astype(str).to_numpy()
            parts.append(np.column_stack([values == value for value in categories] + [~np.isin(values, categories)]))
        return np.concatenate(parts, 1).astype('float32')

    def state(self):
        return {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in vars(self).items()}

    @classmethod
    def restore(cls, state):
        obj = cls()
        obj.__dict__.update(state)
        for key in ['median', 'mean', 'scale']:
            setattr(obj, key, np.array(state[key]))
        return obj


def load_thickness(root):
    split = json.loads((root / 'patient_split.json').read_text())
    rows = pd.read_csv(root / 'development/development_rows.csv', dtype={'subject_id': str})
    validate_rows(rows, split, ('train', 'val'), labels=True)
    with np.load(root / 'development/raw.npz', allow_pickle=False) as archive:
        ids = archive['subject_ids'].astype(str)
        thickness = archive['s'].copy()
        names = archive['roi_names'].astype(str)
    if set(ids) != set(split['train']) | set(split['val']) or len(set(ids)) != len(ids):
        raise ValueError('Thickness patient mismatch')
    if thickness.shape != (len(ids), len(names)) or len(set(names)) != len(names):
        raise ValueError('Thickness ROI mismatch')
    if np.isinf(thickness).any() or (thickness[np.isfinite(thickness)] <= 0).any():
        raise ValueError('Invalid raw millimeter thickness')
    if rows.groupby('subject_id').datetime_date.nunique().max() != 1:
        raise ValueError('Image date varies across a patient visits')
    image = pd.to_datetime(rows.datetime_date)
    target = pd.to_datetime(rows.target_assessment_date)
    if (image >= target).any():
        raise ValueError('Cached image date is not before a prediction target')
    return (split, rows, dict(zip(ids, thickness)), names)


REGIONS = {'parahippocampal': ['PHA1', 'PHA2', 'PHA3', 'TF'], 'lateral_temporal': ['TE1a', 'TE1m', 'TE1p', 'TE2a', 'TE2p'], 'temporal_pole': ['TGd', 'TGv'], 'inferior_parietal': ['PGi', 'PGp', 'PGs', 'PFm'], 'precuneus': ['7Am', '7Pm', '7m', 'PCV', 'POS2'], 'posterior_cingulate': ['23c', 'd23ab', 'v23ab', '31a', '31pd', '31pv']}

class ThicknessScale:

    def fit(self, matrix, ids):
        matrix = np.asarray(matrix, float)
        if len(set(ids)) != len(ids) or matrix.shape[0] != len(ids):
            raise ValueError('Fit thickness requires unique patients')
        self.valid = np.isfinite(matrix).any(0)
        if not self.valid.any() or np.isinf(matrix).any():
            raise ValueError('Invalid fit thickness')
        x = matrix[:, self.valid]
        self.median = np.nanmedian(x, axis=0)
        x = np.where(np.isnan(x), self.median, x)
        self.mean = x.mean(0)
        self.scale = np.maximum(x.std(0), 1e-08)
        self.ids = list(ids)
        return self

    def raw(self, matrix):
        x = np.asarray(matrix, float)[:, self.valid]
        if np.isinf(x).any():
            raise ValueError('Infinite query thickness')
        return np.where(np.isnan(x), self.median, x)

    def transform(self, matrix):
        return (self.raw(matrix) - self.mean) / self.scale

def roi_mapping(names):
    names = list(names)
    result = {}
    for label, parcels in REGIONS.items():
        expected = [f'{side}_{p}_ROI' for side in ['L', 'R'] for p in parcels]
        missing = set(expected) - set(names)
        if missing:
            raise ValueError(f'Missing fixed region parcels: {sorted(missing)}')
        result[label] = [names.index(n) for n in expected]
    return result


def load_yeo_mapping(names, level=17, path=Path(__file__).resolve().parent / 'atlas.csv'):
    if level not in [7, 17]:
        raise ValueError('Expected Yeo7 or Yeo17')
    names = np.asarray(names, dtype=str)
    if len(set(names)) != len(names):
        raise ValueError('Duplicate model ROI names')
    frame = pd.read_csv(path)
    label = 'Yeo' + str(level)
    description = 'YeoDesc' + str(level)
    if not {'MMP', label, description} <= set(frame):
        raise ValueError('Missing atlas columns')
    if frame.MMP.isna().any() or frame.MMP.duplicated().any():
        raise ValueError('Nonunique atlas ROI names')
    absent = set(names) - set(frame.MMP)
    if absent:
        raise ValueError('Missing model ROI mappings: ' + str(sorted(absent)))
    aligned = frame.set_index('MMP').loc[names].copy()
    numeric = pd.to_numeric(aligned[label], errors='raise').to_numpy()
    if not np.isfinite(numeric).all() or not np.equal(numeric, numeric.astype(int)).all():
        raise ValueError('Invalid network IDs')
    labels = numeric.astype(int)
    if set(labels) != set(range(1, level + 1)):
        raise ValueError('Missing or unknown networks')
    membership = (labels[None, :] == np.arange(1, level + 1)[:, None]).astype('float32')
    if not np.equal(membership.sum(0), 1).all():
        raise ValueError('Nonexclusive assignment')
    metadata = []
    for index in range(1, level + 1):
        text = aligned.loc[labels == index, description].dropna().unique()
        if len(text) != 1:
            raise ValueError('Inconsistent network description')
        metadata.append(dict(id=index, description=str(text[0]), count=int((labels == index).sum())))
    return (membership, dict(level=level, roi_names=names.tolist(), networks=metadata, excluded_atlas_rois=sorted(set(frame.MMP) - set(names)), alignment='exact ROI name; not CSV row position'))


def arrays(rows, fc, thickness, prep, scale, pool, device='cuda'):
    ids = sorted(rows.subject_id.unique())
    people = rows.drop_duplicates('subject_id').set_index('subject_id').loc[ids]
    x = np.stack([fc[i] for i in ids]).astype('float32')
    x = (x + x.transpose(0, 2, 1)) / 2
    x[:, np.arange(x.shape[1]), np.arange(x.shape[1])] = 0
    f = np.stack([np.maximum(x, 0), np.maximum(-x, 0)], 1)
    f = f / np.maximum(f.sum((-1, -2), keepdims=True), 1e-08)
    values = dict(s=scale.transform(np.stack([thickness[i] for i in ids])).astype('float32'), fc=x, present=(abs(x).sum((1, 2)) > 0).astype('float32'), clinical=prep.clinical(people), time=((rows.t_months.to_numpy() - prep.time_mean) / prep.time_scale).astype('float32')[:, None], index=pd.Categorical(rows.subject_id, categories=ids).codes.copy().astype('int64'))
    return {k: torch.as_tensor(v, device=device) for k, v in values.items()}

def items_for(fit, a):
    ids = sorted(fit.subject_id.unique())
    items = []
    for i, sid in enumerate(ids):
        keep = np.flatnonzero(fit.subject_id.to_numpy() == sid)
        items.append((a['s'][i], a['fc'][i], a['present'][i], a['clinical'][i], a['time'][keep], torch.tensor(fit.target_ADAS.to_numpy()[keep], device=a['s'].device, dtype=torch.float32)))
    return items

def collate(items):
    s, fc, p, c, t, y = zip(*items)
    counts = torch.tensor([len(v) for v in t], device=s[0].device)
    return (dict(s=torch.stack(s), fc=torch.stack(fc), present=torch.stack(p), clinical=torch.stack(c), time=torch.cat(t), index=torch.repeat_interleave(torch.arange(len(items), device=s[0].device), counts)), torch.cat(y))
