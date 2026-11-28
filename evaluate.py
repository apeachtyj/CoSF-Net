"""Evaluate a frozen checkpoint; save predictions before opening Test labels."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import json
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import torch
from data.loader import arrays, Preprocessor, ThicknessScale, validate_rows, validate_fc, sha
from model.net import CoSFNet
from utils.common import predict, scores, write_json

HOME = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=HOME.parent/'CoTraj-Net'/'data')
    parser.add_argument('--run', type=Path, default=HOME/'outputs'/'pretrained')
    parser.add_argument('--out', type=Path, default=HOME/'outputs'/datetime.now().strftime('test_%Y%m%d_%H%M%S'))
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    torch.set_num_threads(4)
    args.out.mkdir(parents=True, exist_ok=False)
    split = json.loads((args.data/'patient_split.json').read_text())
    query = pd.read_csv(args.data/'test/inputs.csv', dtype={'subject_id':str})
    validate_rows(query, split, ('test',), labels=False)
    with np.load(args.data/'test/raw.npz', allow_pickle=False) as raw:
        ids, fc, thickness, names = raw['subject_ids'].astype(str), raw['fc'], raw['s'], raw['roi_names'].astype(str)
    validate_fc(ids, fc, set(split['test']))
    prep = Preprocessor.restore(json.loads((args.run/'preprocessor.json').read_text()))
    assert set(prep.fit_subjects) == set(split['train'])
    scale = ThicknessScale()
    with np.load(args.run/'transforms.npz', allow_pickle=False) as tr:
        for key in ['mean', 'scale', 'median', 'valid']:
            setattr(scale, key, tr[key])
        pool = tr['pool']
        np.testing.assert_array_equal(names, tr['roi_names'])
    a = arrays(query, dict(zip(ids,fc)), dict(zip(ids,thickness)), prep, scale, pool, args.device)
    model = CoSFNet(len(names), a['clinical'].shape[1], prep).to(args.device)
    checkpoint = args.run/'model.pt'
    checkpoint_hash = sha(checkpoint)
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True), strict=True)
    p = query[['subject_id', 't_months', 'target_assessment_date']].copy()
    p['prediction'] = predict(model, a)
    p.to_csv(args.out/'predictions_before_labels.csv', index=False)
    write_json(args.out/'prediction_lock.json', dict(checkpoint_sha256=checkpoint_hash,
        predictions_sha256=sha(args.out/'predictions_before_labels.csv'), labels_read=False,
        historical_test_exposed=True, independent_confirmation=False))
    labels = pd.read_csv(args.data/'test/labels.csv', dtype={'subject_id':str})
    keys = ['subject_id', 'target_assessment_date']
    assert not labels.duplicated(keys).any()
    assert set(map(tuple, query[keys].to_numpy())) == set(map(tuple, labels[keys].to_numpy()))
    p = p.merge(labels[keys+['target_ADAS']], on=keys, validate='one_to_one')
    p.to_csv(args.out/'predictions.csv', index=False)
    table = pd.DataFrame(scores(p))
    values = []
    for horizon in table.horizon:
        masks = {'all':np.ones(len(p),bool), '0_12':p.t_months<12,
                 '12_24':(p.t_months>=12)&(p.t_months<24),
                 '24_36':(p.t_months>=24)&(p.t_months<36), '36_plus':p.t_months>=36}
        mask = masks.get(horizon)
        if mask is None:
            values.append(None)
            continue
        g = p.loc[mask]
        denominator = ((g.target_ADAS-g.target_ADAS.mean())**2).sum()
        values.append(float(1-((g.prediction-g.target_ADAS)**2).sum()/denominator) if denominator>0 else None)
    table['R2'] = values
    table.to_csv(args.out/'metrics.csv', index=False)
    assert sha(checkpoint) == checkpoint_hash
    print(table.to_string(index=False))
    print('Saved:', args.out)


if __name__ == '__main__':
    main()
