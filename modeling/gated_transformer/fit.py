"""Nested, leakage-aware pair-held-out CV for the gated transformer.

Outer 5-fold GroupKFold is the only performance evaluation.
Inner group-held-out validation chooses training duration; final model refits
all 24 outer-training dyads for that number of epochs (no access to outer test).
"""
from __future__ import annotations
import copy
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from .data import Trial, collate
from .net import GatedTwoTransformer


@dataclass
class Config:
    seed: int=42
    folds: int=5
    epochs: int=40
    patience: int=8
    batch_size: int=32
    lr: float=0.0005
    weight_decay: float=0.01
    d_model: int=32
    heads: int=4
    layers: int=1
    dropout: float=0.15
    aux_loss: float=0.15
    device: str='cpu'
    fold_limit: int=0


class IndexedTrials(Dataset):
    def __init__(self, samples):
        self.samples = samples
    def __len__(self):
        return len(self.samples)
    def __getitem__(self, ix):
        return self.samples[ix]


def _seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _loader(trials, batch_size, shuffle, seed):
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(IndexedTrials(trials), batch_size=batch_size,
                      shuffle=shuffle, collate_fn=collate,
                      num_workers=0, generator=generator)


def _target_stats(data: list[Trial]):
    y = np.array([x.y for x in data], dtype=float)
    return float(y.mean()), max(float(y.std()), 0.10)


def _one_epoch(model, loader, optimizer, device, mean, scale, aux_weight):
    model.train()
    total = 0.0
    n = 0
    for b in loader:
        inp = b['intra'].to(device)
        ext = b['inter'].to(device)
        mask = b['mask'].to(device)
        target = (b['y'].to(device)-mean)/scale
        output = model(inp, ext, mask)
        loss = torch.nn.functional.smooth_l1_loss(output['prediction'], target)
        if aux_weight > 0:
            loss = loss + aux_weight * 0.5 * (
                torch.nn.functional.smooth_l1_loss(output['expert_intra'], target) +
                torch.nn.functional.smooth_l1_loss(output['expert_inter'], target))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        n += len(target)
        total += float(loss.detach())*len(target)
    return total/n


@torch.no_grad()
def predict(model, trials, config, mean, scale):
    model.eval()
    loader = _loader(trials, config.batch_size, False, config.seed)
    outputs = []
    for b in loader:
        pred = model(b['intra'].to(config.device), b['inter'].to(config.device),
                     b['mask'].to(config.device))
        arr = torch.stack([pred['prediction'], pred['expert_intra'], pred['expert_inter'],
                           pred['gate'][:, 0], pred['gate'][:, 1]], dim=-1).cpu().numpy()
        arr[:, :3] = np.clip(arr[:, :3]*scale + mean, 1.0, 7.0)
        outputs.append(arr)
    return np.concatenate(outputs, axis=0)


def _make_model(config):
    return GatedTwoTransformer(config.d_model, config.heads, config.layers,
                               config.dropout).to(config.device)


def _new_optimizer(model, config):
    return torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)


def _train_for_epochs(data, config, seed, epochs, mean, scale):
    _seed(seed)
    model = _make_model(config)
    optimizer = _new_optimizer(model, config)
    loader = _loader(data, config.batch_size, True, seed)
    for _ in range(epochs):
        _one_epoch(model, loader, optimizer, config.device, mean, scale, config.aux_loss)
    return model


def choose_epochs(inner_train, inner_val, config, seed):
    """Use ONLY outer-training dyads to choose epoch count."""
    mean, scale = _target_stats(inner_train)
    _seed(seed)
    model = _make_model(config)
    optimizer = _new_optimizer(model, config)
    loader = _loader(inner_train, config.batch_size, True, seed)
    truth = np.array([sample.y for sample in inner_val])
    best_score = float('inf')
    best_epoch = 1
    patience_counter = 0
    curve = []
    for ep in range(1, config.epochs+1):
        loss = _one_epoch(model, loader, optimizer, config.device, mean, scale, config.aux_loss)
        pr = predict(model, inner_val, config, mean, scale)[:, 0]
        mae = float(np.abs(pr-truth).mean())
        curve.append({'epoch':ep, 'inner_train_loss':loss, 'inner_val_MAE':mae})
        if mae < best_score-1e-5:
            best_score = mae
            best_epoch = ep
            patience_counter = 0
        else:
            patience_counter += 1
        if patience_counter >= config.patience:
            break
    return best_epoch, best_score, curve


def group_split_indices(samples, config):
    groups = np.array([x.pair for x in samples], dtype=int)
    if len(set(groups)) < config.folds:
        raise ValueError('Not enough independent pairs for grouped folds')
    cv = GroupKFold(n_splits=config.folds)
    for fold, (train_idx, test_idx) in enumerate(cv.split(np.zeros(len(samples)), groups=groups), 1):
        if set(groups[train_idx]) & set(groups[test_idx]):
            raise AssertionError('Outer leakage: same pair in train and test')
        yield fold, train_idx, test_idx


def _condition_baseline(training, testing):
    all_y = [t.y for t in training]
    overall = float(np.mean(all_y))
    by_condition = {}
    for cond in (0, 1):
        subset = [t.y for t in training if t.condition == cond]
        by_condition[cond] = float(np.mean(subset)) if subset else overall
    return np.array([by_condition[t.condition] for t in testing]), overall


def _paired_ci(predict_df, seed, iterations=4000):
    """Bootstrap pairs, not trials: model minus condition baseline (MAE)."""
    pair_delta = (predict_df.assign(
        diff=(predict_df.prediction-predict_df.rating_mean).abs() -
             (predict_df.condition_baseline-predict_df.rating_mean).abs())
        .groupby('pair')['diff'].mean().to_numpy())
    rng = np.random.default_rng(seed+9917)
    drawn = rng.choice(pair_delta, size=(iterations, len(pair_delta)), replace=True)
    return float(pair_delta.mean()), [float(x) for x in np.quantile(drawn.mean(axis=1), [0.025, 0.975])]


def run_cv(samples: list[Trial], config: Config, output: Path,
           *, save_checkpoints=True):
    if config.epochs < 1 or config.patience < 1:
        raise ValueError('epochs and patience must be >= 1')
    if config.fold_limit < 0 or config.fold_limit > config.folds:
        raise ValueError('fold_limit must be 0 or between 1 and folds')
    if config.device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA unavailable')
    if config.device == 'mps' and not torch.backends.mps.is_available():
        raise ValueError('MPS unavailable')
    output.mkdir(parents=True, exist_ok=True)
    _seed(config.seed)
    results = []
    fold_rows = []
    all_curves = []
    included = []
    for fold, outer_train_idx, test_idx in group_split_indices(samples, config):
        if config.fold_limit and fold > config.fold_limit:
            break
        outer_train = [samples[i] for i in outer_train_idx]
        outer_test = [samples[i] for i in test_idx]
        pair_outer = np.array([t.pair for t in outer_train])
        inner_split = GroupShuffleSplit(n_splits=1, test_size=0.20,
                                       random_state=config.seed + 73*fold)
        ti, vi = next(inner_split.split(np.zeros(len(outer_train)), groups=pair_outer))
        inner_train = [outer_train[i] for i in ti]
        inner_val = [outer_train[i] for i in vi]
        train_p = {t.pair for t in inner_train}
        val_p = {t.pair for t in inner_val}
        test_p = {t.pair for t in outer_test}
        assert not (train_p & val_p or train_p & test_p or val_p & test_p)
        best_epoch, val_mae, curve = choose_epochs(inner_train, inner_val, config,
                                                   config.seed+fold)
        all_curves.extend([{'fold': fold, **item} for item in curve])
        mean, scale = _target_stats(outer_train)
        model = _train_for_epochs(outer_train, config, config.seed+1000+fold,
                                  best_epoch, mean, scale)
        prediction = predict(model, outer_test, config, mean, scale)
        cond_baseline, global_mean = _condition_baseline(outer_train, outer_test)
        for i, sample in enumerate(outer_test):
            results.append({
                'fold':fold, 'pair':sample.pair, 'trial':sample.trial,
                'condition':sample.condition, 'rating_mean':sample.y,
                'n_windows':len(sample.intra),
                'prediction':float(prediction[i,0]),
                'expert_intra':float(prediction[i,1]),
                'expert_inter':float(prediction[i,2]),
                'gate_intra':float(prediction[i,3]),
                'gate_inter':float(prediction[i,4]),
                'mean_baseline':global_mean,
                'condition_baseline':float(cond_baseline[i]),
            })
        true = np.array([s.y for s in outer_test])
        score = float(np.abs(prediction[:,0] - true).mean())
        condscore = float(np.abs(cond_baseline-true).mean())
        fold_rows.append({'fold':fold, 'n_train_pairs':len({s.pair for s in outer_train}),
                          'n_inner_train_pairs':len(train_p), 'n_inner_val_pairs':len(val_p),
                          'n_test_pairs':len(test_p), 'n_test_trials':len(outer_test),
                          'selected_epochs':best_epoch,'inner_val_MAE':val_mae,
                          'outer_MAE':score,'outer_condition_MAE':condscore,
                          'outer_delta_MAE':score-condscore})
        included.extend((s.pair,s.trial) for s in outer_test)
        if save_checkpoints:
            torch.save({'model_state_dict':model.cpu().state_dict(),
                        'config':asdict(config),'target_mean':mean,'target_scale':scale,
                        'fold':fold,'train_pairs':sorted({s.pair for s in outer_train}),
                        'test_pairs':sorted(test_p),'epochs':best_epoch},
                       output / f'fold_{fold:02d}_checkpoint.pt')
        print(f'Fold {fold} | train pairs={len({s.pair for s in outer_train})} '
              f'| test pairs={len(test_p)} | epochs={best_epoch} '
              f'| Gated MAE={score:.4f} | Condition MAE={condscore:.4f}', flush=True)
    df = pd.DataFrame(results).sort_values(['pair','trial']).reset_index(drop=True)
    fd = pd.DataFrame(fold_rows)
    if df[['pair','trial']].duplicated().any():
        raise AssertionError('Trial predicted more than once')
    if not config.fold_limit and len(df) != len(samples):
        raise AssertionError('Missing out-of-fold predictions')
    if not np.allclose(df.gate_intra+df.gate_inter,1,atol=1e-5):
        raise AssertionError('Gate weights do not add to 1')
    df.to_csv(output / 'oof_predictions.csv',index=False)
    fd.to_csv(output / 'fold_metrics.csv',index=False)
    pd.DataFrame(all_curves).to_csv(output / 'inner_validation_curves.csv',index=False)
    y = df.rating_mean.to_numpy()
    summary = {'n_pairs_tested':int(df.pair.nunique()), 'n_trials_tested':len(df),
               'n_folds_tested':int(df.fold.nunique()), 'is_full_grouped_cv':not bool(config.fold_limit),
               'config':asdict(config),'MAE':{},'RMSE':{},'R2':{},
               'notes':['Pair held out in outer folds; epoch count tuned on inner held-out pairs only.',
                        'Graph inputs never contain labels, conditions or pair IDs.',
                        'Condition baseline fitted only to outer training pairs.',
                        'Comparisons are descriptive; model hyperparameters were fixed in advance.',
                        'A/B swap-invariant intra mean+absolute-difference and inter symmetrized edges.',
                        'Window overlap makes within-trial windows correlated; each trial is a single target.',
                        'Only 30 independent pairs; neural model may overfit; inspect pair-level CIs.',
                        'PLV may reflect music-driven common signals; surrogate checks remain exploratory.']}
    for name in ['prediction','expert_intra','expert_inter','condition_baseline','mean_baseline']:
        diff = df[name].to_numpy()-y
        summary['MAE'][name] = float(np.mean(np.abs(diff)))
        summary['RMSE'][name] = float(np.sqrt(np.mean(diff**2)))
        summary['R2'][name] = float(1-np.sum(diff**2)/np.sum((y-y.mean())**2)) if np.var(y)>1e-10 else None
    delta, ci = _paired_ci(df, config.seed)
    summary['pair_avg_delta_MAE_model_minus_condition'] = delta
    summary['pair_bootstrap_95pct_CI_delta'] = ci
    (output/'summary.json').write_text(json.dumps(summary,indent=2))
    print('\nGATED TRANSFORMER RESULTS (smaller MAE better)')
    for name, v in summary['MAE'].items():
        print(f'  {name:>21}: MAE={v:.4f} | RMSE={summary["RMSE"][name]:.4f}')
    print(f'  Pair-average MAE delta (model-condition): {delta:+.4f} | 95% pair-bootstrap [{ci[0]:+.4f}, {ci[1]:+.4f}]')
    print(f'\nSaved: {output}')
    return df, summary
