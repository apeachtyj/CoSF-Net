"""Train the selected CoSF-Net from scratch; only Train/Val are read."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from model.net import CoSFNet
from data.loader import items_for, collate, sha
from utils.engine import development, optimizer
from utils.common import seed_all, EarlyStopping, training_data_loss, predict, scores, write_json

HOME = Path(__file__).resolve().parent
DEFAULT_DATA = HOME.parent/'CoTraj-Net'/'data'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--out', type=Path, default=HOME/'outputs'/datetime.now().strftime('train_%Y%m%d_%H%M%S'))
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('--epochs must be positive')
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    fit, held, names, prep, scale, pool, a, b = development(args.data, args.device)
    write_json(args.out/'preprocessor.json', prep.state())
    np.savez_compressed(args.out/'transforms.npz', mean=scale.mean, scale=scale.scale,
                        median=scale.median, valid=scale.valid, pool=pool, roi_names=names)
    write_json(args.out/'protocol.json', dict(model='CoSF-Net', seed=args.seed,
        epochs=args.epochs, patience=10, min_delta=.0001, batch_patients=16,
        loss='record_l1 + operator curvature', selection='minimum Val record MAE',
        test_read=False, checkpoint_loaded=False, historical_test_exposed=True,
        fit_ids=sorted(fit.subject_id.unique()), held_ids=sorted(held.subject_id.unique()),
        source_sha256={str(p.relative_to(HOME)):sha(p) for p in HOME.rglob('*.py')}))
    seed_all(args.seed)
    model = CoSFNet(len(names), a['clinical'].shape[1], prep).to(args.device)
    model.calibrate(a['s'], scale, pool)
    model.calibrate_fusion(a, names)
    opt = optimizer(model)
    loader = DataLoader(items_for(fit, a), batch_size=16, shuffle=True,
                        generator=torch.Generator().manual_seed(args.seed+1000), collate_fn=collate)
    stop = EarlyStopping(10, .0001)
    best, history = float('inf'), []
    seed_all(args.seed+2000)
    for epoch in range(1, args.epochs+1):
        model.train()
        losses = []
        for mini, target in loader:
            opt.zero_grad(set_to_none=True)
            prediction = model(**mini)
            loss = training_data_loss(prediction, target, mini['index'], len(mini['s']),
                                      fit.subject_id.nunique(), len(fit), 'record_l1')
            loss = loss + model.regularization_loss()
            assert torch.isfinite(loss)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        val_prediction = predict(model, b)
        val_mae = float(np.mean(abs(val_prediction-held.target_ADAS.to_numpy())))
        _, done = stop.update(val_mae, epoch)
        if val_mae < best:
            best, best_epoch = val_mae, epoch
            torch.save({k:v.detach().cpu().clone() for k,v in model.state_dict().items()}, args.out/'model.pt')
        history.append(dict(epoch=epoch, objective=float(np.mean(losses)), val_MAE=val_mae))
        pd.DataFrame(history).to_csv(args.out/'curves.csv', index=False)
        print(f'epoch={epoch} Val MAE={val_mae:.6f} best={best:.6f} at {best_epoch}', flush=True)
        if done:
            break
    model.load_state_dict(torch.load(args.out/'model.pt', weights_only=True))
    prediction = held[['subject_id', 't_months', 'target_ADAS']].copy()
    prediction['prediction'] = predict(model, b)
    prediction.to_csv(args.out/'val_predictions.csv', index=False)
    pd.DataFrame(scores(prediction)).to_csv(args.out/'val_metrics.csv', index=False)
    write_json(args.out/'result.json', dict(model='CoSF-Net', best_epoch=best_epoch,
        best_val_MAE=best, epochs_run=epoch, parameters=sum(p.numel() for p in model.parameters()),
        checkpoint_sha256=sha(args.out/'model.pt'), test_read=False))
    print('Saved:', args.out)


if __name__ == '__main__':
    main()
