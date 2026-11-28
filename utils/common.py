import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import json
from pathlib import Path
import random
import numpy as np
import torch
from torch.nn import functional as F

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)

def training_data_loss(prediction, target, patient, batch_patients, total_patients, total_records, objective):
    if objective == 'record_l1':
        return F.l1_loss(prediction, target, reduction='sum') * total_patients / (batch_patients * total_records)
    raise ValueError(f'Unknown training objective: {objective}')
class EarlyStopping:

    def __init__(self, patience=20, min_delta=0.0001):
        self.patience, self.min_delta = (patience, min_delta)
        self.best, self.best_epoch, self.bad_epochs = (float('inf'), 0, 0)

    def update(self, value, epoch):
        improved = value < self.best - self.min_delta
        if improved:
            self.best, self.best_epoch, self.bad_epochs = (value, epoch, 0)
        else:
            self.bad_epochs += 1
        return (improved, self.bad_epochs >= self.patience)
def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
def scores(frame):
    records = []
    for label, keep in [('all', np.ones(len(frame), bool)), ('0_12', (frame.t_months >= 0) & (frame.t_months < 12)), ('12_24', (frame.t_months >= 12) & (frame.t_months < 24)), ('24_36', (frame.t_months >= 24) & (frame.t_months < 36)), ('36_plus', frame.t_months >= 36)]:
        g = frame.loc[keep].copy()
        if not len(g):
            continue
        error = (g.prediction - g.target_ADAS).abs()
        records.append(dict(horizon=label, records=len(g), patients=g.subject_id.nunique(), MAE=float(error.mean()), RMSE=float(np.sqrt(np.mean(error ** 2))), patient_MAE=float(error.groupby(g.subject_id).mean().mean())))
    return records

@torch.no_grad()
def predict(model, a):
    model.eval()
    return model(**a).cpu().numpy()
