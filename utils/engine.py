"""Shared training setup and optimizer; no dependency on the old project."""
import numpy as np
import torch
from data.loader import arrays, load_development, load_thickness, Preprocessor, ThicknessScale, roi_mapping


def development(data, device):
    split, rows, fc = load_development(data)
    _, _, thickness, names = load_thickness(data)
    fit, held = [rows[rows.split == k].reset_index(drop=True) for k in ['train', 'val']]
    ids = sorted(fit.subject_id.unique())
    assert set(ids).isdisjoint(held.subject_id)
    prep = Preprocessor().fit(fit)
    scale = ThicknessScale().fit(np.stack([thickness[s] for s in ids]), ids)
    assert scale.valid.all()
    regions = []
    for indices in roi_mapping(names).values():
        for side in ['L', 'R']:
            regions.append([i for i in indices if str(names[i]).startswith(side+'_')])
    pool = np.zeros((13, len(names)), np.float32)
    pool[0] = 1/len(names)
    for j, indices in enumerate(regions, 1):
        pool[j, indices] = 1/len(indices)
    a = arrays(fit, fc, thickness, prep, scale, pool, device)
    b = arrays(held, fc, thickness, prep, scale, pool, device)
    return fit, held, names, prep, scale, pool, a, b


def optimizer(model):
    groups = [dict(params=model.head.parameters(), lr=.001, weight_decay=0.),
              dict(params=model.time_fusion.parameters(), lr=.001, weight_decay=.01)]
    image = [v for k, v in model.named_parameters()
             if not k.startswith(('head.', 'time_fusion.'))
             and k not in ['fusion.reference_logit', 'fusion.pool_gain']]
    groups += [dict(params=image, lr=.0001, weight_decay=.01),
               dict(params=[model.fusion.reference_logit, model.fusion.pool_gain],
                    lr=.001, weight_decay=.01)]
    for group in groups:
        group['params'] = list(group['params'])
    assigned = [id(p) for g in groups for p in g['params']]
    assert len(assigned) == len(set(assigned)) == len(list(model.parameters()))
    return torch.optim.Adam(groups)
