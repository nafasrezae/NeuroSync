#!/usr/bin/env python3
"""Research ablations for NeuroSync v01 Transformer, grouped at the DYAD level.

Compare independently trained intra/inter Transformer experts, 50/50 averaging,
inner-validation-tuned constant mixing, and condition + shrunken inter EEG residual.
Uses ONLY data from outer training dyads for epochs and mixing selection.
Never changes v01 outputs, preprocessing, or connectivity data.
"""
from __future__ import annotations
import argparse
import copy
import json
import random
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gated_transformer.data import DEFAULT_PAIRS, Trial, collate, load_trials
from gated_transformer.net import TemporalExpert

MODELS = ('condition_baseline', 'mean_baseline', 'intra_only', 'inter_only',
          'average_50_50', 'inner_weighted', 'condition_plus_inter_residual')


class TrialDataset(Dataset):
    def __init__(self, data): self.data = data
    def __len__(self): return len(self.data)
    def __getitem__(self, idx): return self.data[idx]


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def loader(data, batch, shuffle, seed):
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(TrialDataset(data), batch_size=batch, shuffle=shuffle,
                      collate_fn=collate, num_workers=0, generator=generator)


def baselines(train: list[Trial], test: list[Trial]):
    """Fit condition-specific and overall mean on TRAIN labels only."""
    all_y = np.asarray([t.y for t in train], dtype=float)
    overall = float(all_y.mean())
    means = {int(c): float(np.mean([t.y for t in train if t.condition == c]))
             if any(t.condition == c for t in train) else overall for c in (0, 1)}
    return np.asarray([means[t.condition] for t in test]), np.full(len(test), overall), means


def configure_model(kind: str, d_model: int, heads: int, layers: int, dropout: float):
    # Import to preserve exactly the v01 feature dimensions (3510, 1890).
    from gated_transformer.data import INTRA_DIM, INTER_DIM
    if kind not in ('intra', 'inter', 'residual'):
        raise ValueError(f'Invalid expert kind: {kind}')
    width = INTRA_DIM if kind == 'intra' else INTER_DIM
    return TemporalExpert(width, d_model=d_model, heads=heads, layers=layers, dropout=dropout)


def stats(data):
    y = np.array([t.y for t in data], dtype=float)
    return float(y.mean()), max(float(y.std()), .1)


def _input(batch, kind, device):
    field = 'intra' if kind == 'intra' else 'inter'
    return batch[field].to(device), batch['mask'].to(device)


def _one_epoch(model, data_loader, optimizer, kind, device, mean, scale,
               cond_means, residual_penalty):
    model.train()
    for batch in data_loader:
        inp, mask = _input(batch, kind, device)
        y = batch['y'].to(device)
        if kind == 'residual':
            # Train-only condition mean; no test y or condition enters EEG expert.
            # Use its known experimental condition as an external offset.
            # The collate function does not include condition, so condition values
            # are injected only into a dataset wrapper below.
            baseline = batch['condition_baseline'].to(device)
            target = (y - baseline) / scale
        else:
            target = (y - mean) / scale
        _, pred = model(inp, mask)
        loss = F.smooth_l1_loss(pred, target)
        if kind == 'residual' and residual_penalty > 0:
            loss = loss + residual_penalty * pred.square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()


class ResidualDataset(Dataset):
    """Attach TRAIN-FITTED condition baseline to each batch without touching Trial."""
    def __init__(self, trials, condition_means):
        self.trials, self.condition_means = trials, condition_means
    def __len__(self): return len(self.trials)
    def __getitem__(self, idx):
        t = self.trials[idx]
        return t, self.condition_means[t.condition]


def residual_collate(items):
    b = collate([x[0] for x in items])
    b['condition_baseline'] = torch.tensor([x[1] for x in items], dtype=torch.float32)
    return b


def residual_loader(trials, cond_means, batch, shuffle, seed):
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(ResidualDataset(trials, cond_means), batch_size=batch,
                      shuffle=shuffle, collate_fn=residual_collate, num_workers=0,
                      generator=generator)


@torch.no_grad()
def predict(model, test: list[Trial], kind: str, device: str,
            batch_size: int, mean: float, scale: float,
            cond_means: dict[int, float]):
    model.eval()
    pr = []
    if kind == 'residual':
        data = residual_loader(test, cond_means, batch_size, False, 0)
    else:
        data = loader(test, batch_size, False, 0)
    for b in data:
        inp, mask = _input(b, kind, device)
        _, result = model(inp, mask)
        value = result.cpu().numpy() * scale
        if kind == 'residual':
            value = value + b['condition_baseline'].numpy()
        else:
            value = value + mean
        pr.append(np.clip(value, 1.0, 7.0))
    return np.concatenate(pr)


def _fit_best(inner_train, inner_val, kind, params, seed):
    """Inner group-val selects only number of epochs; return inner validation prediction."""
    seed_all(seed)
    model = configure_model(kind, params.d_model, params.heads, params.layers, params.dropout).to(params.device)
    mean, scale = stats(inner_train)
    _, _, cond_means = baselines(inner_train, inner_train)
    opt = torch.optim.AdamW(model.parameters(), lr=params.lr, weight_decay=params.weight_decay)
    if kind == 'residual':
        batches = residual_loader(inner_train, cond_means, params.batch_size, True, seed)
    else:
        batches = loader(inner_train, params.batch_size, True, seed)
    truth = np.asarray([t.y for t in inner_val])
    best_epoch, best_score, best_state = 1, float('inf'), None
    wait = 0
    for epoch in range(1, params.epochs + 1):
        _one_epoch(model, batches, opt, kind, params.device, mean, scale,
                   cond_means, params.residual_penalty)
        p = predict(model, inner_val, kind, params.device, params.batch_size,
                    mean, scale, cond_means)
        score = np.abs(p - truth).mean()
        if score < best_score - 1e-5:
            best_score, best_epoch = float(score), epoch
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
        if wait >= params.patience:
            break
    model.load_state_dict(best_state)
    val_pred = predict(model, inner_val, kind, params.device, params.batch_size,
                       mean, scale, cond_means)
    return best_epoch, best_score, val_pred


def _fit_full(full_train, test, kind, params, epochs, seed):
    seed_all(seed)
    model = configure_model(kind, params.d_model, params.heads, params.layers, params.dropout).to(params.device)
    mean, scale = stats(full_train)
    _, _, cond_means = baselines(full_train, full_train)
    opt = torch.optim.AdamW(model.parameters(), lr=params.lr, weight_decay=params.weight_decay)
    if kind == 'residual':
        batches = residual_loader(full_train, cond_means, params.batch_size, True, seed)
    else:
        batches = loader(full_train, params.batch_size, True, seed)
    for _ in range(epochs):
        _one_epoch(model, batches, opt, kind, params.device, mean, scale,
                   cond_means, params.residual_penalty)
    return predict(model, test, kind, params.device, params.batch_size,
                   mean, scale, cond_means)


def choose_fixed_weight(y, pred_intra, pred_inter):
    """Inner validation only: weight on INTRA expert; deterministic tie-break favors Inter."""
    weights = np.linspace(0.0, 1.0, 11)
    losses = [float(np.mean(np.abs(y - (w * pred_intra + (1-w) * pred_inter))))
              for w in weights]
    i = int(np.argmin(losses))
    return float(weights[i]), float(losses[i])


def choose_residual_scale(y, cond_pred, residual_pred):
    """Inner validation only: gamma=0 is exact Condition-only baseline."""
    gammas = (0.0, .25, .5, 1.0)
    residual = residual_pred - cond_pred
    losses = [float(np.mean(np.abs(y - np.clip(cond_pred + g*residual, 1, 7))))
              for g in gammas]
    return float(gammas[int(np.argmin(losses))])


def pair_bootstrap_ci(df: pd.DataFrame, name: str, seed=42, n_boot=4000):
    """Uncertainty resampled at independent dyad level, not window or trial."""
    errs = (df[name] - df.rating_mean).abs() - (df.condition_baseline - df.rating_mean).abs()
    pmean = pd.DataFrame({'pair': df.pair, 'delta': errs}).groupby('pair').delta.mean().to_numpy()
    rng = np.random.default_rng(seed)
    samples = rng.choice(pmean, size=(n_boot, len(pmean)), replace=True)
    ci = np.quantile(samples.mean(1), [.025, .975])
    return float(pmean.mean()), [float(ci[0]), float(ci[1])]


def run_cv(samples: list[Trial], params, out: Path):
    if params.device == 'cuda' and not torch.cuda.is_available(): raise ValueError('CUDA unavailable')
    if params.device == 'mps' and not torch.backends.mps.is_available(): raise ValueError('MPS unavailable')
    if params.d_model % params.heads: raise ValueError('d-model must be multiple of heads')
    if params.epochs < 1 or params.patience < 1: raise ValueError('epochs/patience must be positive')
    if params.folds > len({t.pair for t in samples}): raise ValueError('Not enough pairs for CV')
    out.mkdir(parents=True, exist_ok=True)
    groups = np.array([t.pair for t in samples])
    outer = GroupKFold(n_splits=params.folds)
    preds, fold_rows = [], []
    for fold, (itr, ite) in enumerate(outer.split(np.zeros(len(samples)), groups=groups), 1):
        if params.smoke and fold > 1: break
        tr = [samples[i] for i in itr]
        te = [samples[i] for i in ite]
        assert not {t.pair for t in tr} & {t.pair for t in te}
        insplit = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=params.seed+73*fold)
        i_train, i_val = next(insplit.split(np.zeros(len(tr)), groups=[t.pair for t in tr]))
        itrain, ival = [tr[i] for i in i_train], [tr[i] for i in i_val]
        assert not ({t.pair for t in itrain} & {t.pair for t in ival})
        yval = np.asarray([t.y for t in ival], dtype=float)
        ytest = np.asarray([t.y for t in te], dtype=float)
        inner_cond, _, _ = baselines(itrain, ival)
        test_cond, test_mean, _ = baselines(tr, te)

        epochs = {}
        val_preds = {}
        outer_preds = {}
        for j, kind in enumerate(('intra','inter','residual')):
            ep, sc, pval = _fit_best(itrain, ival, kind, params,
                                    params.seed+fold*100+j)
            epochs[kind] = ep
            val_preds[kind] = pval
            outer_preds[kind] = _fit_full(tr, te, kind, params, ep,
                                          params.seed+1000+fold*100+j)
        w, wval = choose_fixed_weight(yval, val_preds['intra'], val_preds['inter'])
        gamma = choose_residual_scale(yval, inner_cond, val_preds['residual'])
        predictions = {
            'condition_baseline': test_cond,
            'mean_baseline': test_mean,
            'intra_only': outer_preds['intra'],
            'inter_only': outer_preds['inter'],
            'average_50_50': .5 * (outer_preds['intra']+outer_preds['inter']),
            'inner_weighted': w*outer_preds['intra']+(1-w)*outer_preds['inter'],
            'condition_plus_inter_residual': np.clip(test_cond+gamma*(outer_preds['residual']-test_cond),1,7),
        }
        for k,t in enumerate(te):
            preds.append({'fold':fold,'pair':t.pair,'trial':t.trial,'rating_mean':t.y,
                          'condition':t.condition,'n_windows':len(t.intra),
                          **{name:float(v[k]) for name,v in predictions.items()}})
        fold_rows.append({'fold':fold,'train_pairs':len(set(t.pair for t in tr)),
                          'test_pairs':len(set(t.pair for t in te)),
                          'epochs_intra':epochs['intra'],'epochs_inter':epochs['inter'],
                          'epochs_residual':epochs['residual'],
                          'inner_weight_on_intra':w,'inner_residual_gamma':gamma,
                          **{f'MAE_{name}':float(np.mean(np.abs(v-ytest))) for name,v in predictions.items()}})
        print(f"Fold {fold}: intra={epochs['intra']}ep, inter={epochs['inter']}ep, "
              f"residual={epochs['residual']}ep | weight(intra)={w:.2f} "
              f"residual_gamma={gamma:.2f} | condition={fold_rows[-1]['MAE_condition_baseline']:.4f} "
              f"inter={fold_rows[-1]['MAE_inter_only']:.4f} "
              f"weighted={fold_rows[-1]['MAE_inner_weighted']:.4f} "
              f"condition+residual={fold_rows[-1]['MAE_condition_plus_inter_residual']:.4f}",flush=True)
    df = pd.DataFrame(preds).sort_values(['pair','trial']).reset_index(drop=True)
    fold_df = pd.DataFrame(fold_rows)
    if df[['pair','trial']].duplicated().any(): raise AssertionError('Duplicate trial in OOF')
    if not params.smoke and len(df) != len(samples): raise AssertionError('Missing trials in OOF')
    df.to_csv(out/'oof_predictions.csv',index=False)
    fold_df.to_csv(out/'fold_metrics.csv',index=False)
    summary = []
    for m in MODELS:
        y = df.rating_mean.to_numpy()
        p = df[m].to_numpy()
        rec = {'model':m,'n_pairs':int(df.pair.nunique()),'n_trials':len(df),
               'MAE':float(np.abs(p-y).mean()),'RMSE':float(np.sqrt(np.mean((p-y)**2)))}
        if m != 'condition_baseline':
            delta, ci = pair_bootstrap_ci(df,m,params.seed)
            rec.update({'pair_avg_delta_vs_condition':delta,'CI95_low':ci[0],'CI95_high':ci[1]})
        summary.append(rec)
    summary_df = pd.DataFrame(summary).sort_values('MAE')
    summary_df.to_csv(out/'summary.csv',index=False)
    (out/'configuration.json').write_text(json.dumps(vars(params),indent=2,default=str))
    print('\nABLATION RESULTS (lower MAE better)')
    print(summary_df.round(4).to_string(index=False), flush=True)
    print(f'\nSaved: {out}')
    if params.smoke: print('SMOKE ONLY: One outer fold. Not a reportable evaluation.')
    return df, summary_df


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--out',type=Path,default=None)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--folds',type=int,default=5)
    parser.add_argument('--epochs',type=int,default=40)
    parser.add_argument('--patience',type=int,default=8)
    parser.add_argument('--batch-size',type=int,default=32)
    parser.add_argument('--lr',type=float,default=.0005)
    parser.add_argument('--weight-decay',type=float,default=.01)
    parser.add_argument('--residual-penalty',type=float,default=.1)
    parser.add_argument('--d-model',type=int,default=32)
    parser.add_argument('--heads',type=int,default=4)
    parser.add_argument('--layers',type=int,default=1)
    parser.add_argument('--dropout',type=float,default=.15)
    parser.add_argument('--device',choices=('cpu','cuda','mps'),default='cpu')
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--pairs',nargs='+',type=int,default=list(DEFAULT_PAIRS))
    params=parser.parse_args()
    if params.smoke:
        params.epochs = min(params.epochs,3)
        params.patience = min(params.patience,2)
    root=params.root.resolve()
    out=params.out or root/'outputs'/'modeling'/('transformer_ablations_smoke' if params.smoke else 'transformer_ablations_v02')
    if not out.is_absolute(): out = root/out
    samples=load_trials(root, params.pairs)
    print(f'Loaded {len(samples)} trials, {len(set(t.pair for t in samples))} independent pairs')
    print('Train/inner-validation/outer-test are separated by pair; condition offset fitted from TRAIN only.')
    run_cv(samples,params,out)


if __name__=='__main__': main()
