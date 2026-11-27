#!/usr/bin/env python3
"""Nested, pair-held-out diagnostics for NeuroSync trial-level PLV.

Does not change EEG, connectivity features, or target CSVs.
Selection of Ridge alpha occurs only inside each outer training fold.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BANDS = ('delta', 'theta', 'alpha', 'beta', 'low_gamma')
ALPHAS = (1., 10., 100., 1000., 10000.)


def feature_sets(columns: list[str]) -> dict[str, list[str]]:
    names = [c for c in columns if any(c.startswith(b + '_') for b in BANDS)
             and '_wpli' not in c]
    names = sorted(names)
    compact = [f'{b}_{f}' for b in BANDS
               for f in ('intra_A_mean', 'intra_B_mean', 'inter_AB_mean')]
    inter_means = [f'{b}_inter_AB_mean' for b in BANDS]
    intra = [c for c in names if any(x in c for x in ('_intra_A_', '_intra_B_', '_intra_mean_both'))]
    inter = [c for c in names if ('_inter_' in c and '_inter_minus_intra' not in c)]
    result = dict(inter_5=inter_means, compact_15=compact,
                  intra_only=intra, inter_only=inter, all_plv=names)
    for key, subset in result.items():
        missing = sorted(set(subset).difference(names))
        if missing or not subset:
            raise ValueError(f'Invalid {key} features; missing={missing}')
    if len(names) != 90:
        print(f'NOTE: found {len(names)} PLV columns (previous Ridge had 90).')
    return result


def read_dataset(root: Path):
    feature_path = root / 'outputs/connectivity/trial_features_all.csv'
    target_path = root / 'outputs/connectivity/trial_targets_all.csv'
    f = pd.read_csv(feature_path)
    t = pd.read_csv(target_path)
    target_cols = ['pair', 'trial', 'rating_mean', 'condition']
    if not set(target_cols).issubset(t.columns):
        raise ValueError(f'Missing target columns: {set(target_cols)-set(t.columns)}')
    if any(c.startswith('rating_') or c in ('condition', 'tone_sequence') for c in f.columns):
        raise ValueError('Features unexpectedly contain behavioral targets or covariates')
    if f[['pair', 'trial']].duplicated().any() or t[['pair', 'trial']].duplicated().any():
        raise ValueError('Duplicate (pair,trial) keys')
    merged = f.merge(t[target_cols], on=['pair', 'trial'], how='inner', validate='one_to_one',
                     indicator=True)
    if len(merged) != len(f) or len(merged) != len(t):
        raise ValueError('Feature/target rows do not match exactly')
    merged = merged.drop(columns='_merge').sort_values(['pair', 'trial']).reset_index(drop=True)
    if not np.isfinite(merged['rating_mean'].to_numpy(float)).all():
        raise ValueError('Nonfinite ratings')
    if not merged['rating_mean'].between(1, 7).all():
        raise ValueError('Ratings outside 1..7')
    c = pd.to_numeric(merged['condition'], errors='raise').to_numpy(float)
    if not np.isfinite(c).all() or not np.isin(c, [0.,1.]).all():
        raise ValueError('Condition must be 0/1')
    fsets = feature_sets(f.columns.tolist())
    for key, cols in fsets.items():
        vals = merged[cols].to_numpy(dtype=float)
        if not np.isfinite(vals).all():
            raise ValueError(f'Nonfinite PLV input in {key}; investigate before regression')
    return merged, fsets


def train_mean_by_condition(y_train, cond_train, cond_test):
    overall = float(np.mean(y_train))
    conditional = {k: float(np.mean(y_train[cond_train == k]))
                   for k in (0., 1.) if np.any(cond_train == k)}
    return np.array([conditional.get(x, overall) for x in cond_test])


def pipeline(alpha: float):
    return make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                         Ridge(alpha=float(alpha)))


def select_alpha(X, y, groups, inner_folds=4, alphas=ALPHAS):
    inner = GroupKFold(n_splits=inner_folds)
    errors = {a: [] for a in alphas}
    for tr, va in inner.split(X, y, groups):
        assert not set(groups[tr]).intersection(groups[va])
        for alpha in alphas:
            m = pipeline(alpha)
            m.fit(X[tr], y[tr])
            prediction = np.clip(m.predict(X[va]), 1., 7.)
            errors[alpha].extend(abs(y[va] - prediction))
    # Deterministic tie-break prefers stronger shrinkage.
    return min(alphas, key=lambda a: (float(np.mean(errors[a])), -float(a)))


def nested_group_cv(df, fsets, outer_folds=5, inner_folds=4):
    y = df['rating_mean'].to_numpy(float)
    groups = df['pair'].to_numpy(int)
    condition = df['condition'].to_numpy(float)
    if len(np.unique(groups)) < max(outer_folds, inner_folds+1):
        raise ValueError('Not enough distinct pairs for grouped nested CV')
    pred = {'mean_baseline': np.full(len(df), np.nan),
            'condition_baseline': np.full(len(df), np.nan)}
    for name in fsets:
        pred[name] = np.full(len(df), np.nan)
    folds = []
    alpha_records = []
    for i, (train, test) in enumerate(GroupKFold(n_splits=outer_folds).split(df, y, groups), start=1):
        train_pairs, test_pairs = set(groups[train]), set(groups[test])
        assert train_pairs.isdisjoint(test_pairs)
        pred['mean_baseline'][test] = np.mean(y[train])
        pred['condition_baseline'][test] = train_mean_by_condition(
            y[train], condition[train], condition[test])
        folds.extend({'pair': int(groups[j]), 'trial': int(df.iloc[j]['trial']), 'fold':i}
                     for j in test)
        alphas_text=[]
        for name, cols in fsets.items():
            X = df[cols].to_numpy(float)
            best_alpha = select_alpha(X[train], y[train], groups[train], inner_folds)
            fitted = pipeline(best_alpha).fit(X[train], y[train])
            pred[name][test] = np.clip(fitted.predict(X[test]), 1., 7.)
            alpha_records.append({'outer_fold': i, 'model': name, 'best_alpha': best_alpha,
                                  'n_train_pairs': len(train_pairs), 'n_test_pairs': len(test_pairs)})
            alphas_text.append(f'{name}={best_alpha:g}')
        print(f'Fold {i} | train pairs={len(train_pairs)}, test pairs={len(test_pairs)} | '
              + '; '.join(alphas_text))
    if not all(np.isfinite(p).all() for p in pred.values()):
        raise AssertionError('Missing out-of-fold predictions')
    predictions = df[['pair', 'trial', 'condition', 'rating_mean']].copy()
    for name,p in pred.items(): predictions['pred_'+name] = p
    table=[]
    for name,p in pred.items():
        pair_mae = [mean_absolute_error(y[groups==g], p[groups==g]) for g in np.unique(groups)]
        table.append({'model':name, 'features':0 if name.endswith('baseline') else len(fsets[name]),
                      'MAE':mean_absolute_error(y,p),
                      'pair_averaged_MAE':float(np.mean(pair_mae)),
                      'RMSE':float(np.sqrt(mean_squared_error(y,p))),
                      'R2':float(r2_score(y,p)),
                      'Pearson':float(np.corrcoef(y,p)[0,1]) if np.std(p)>0 else np.nan,
                      'MAE_minus_mean_baseline':float(mean_absolute_error(y,p)-mean_absolute_error(y,pred['mean_baseline']))})
    return predictions, pd.DataFrame(table).sort_values('MAE'), pd.DataFrame(alpha_records), pd.DataFrame(folds)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--outer-folds',type=int,default=5)
    p.add_argument('--inner-folds',type=int,default=4)
    args=p.parse_args()
    root=args.root.expanduser().resolve()
    df, fsets=read_dataset(root)
    print(f'Trials: {len(df)} | pairs: {df.pair.nunique()} | rating mean={df.rating_mean.mean():.3f}, SD={df.rating_mean.std():.3f}')
    print('PLV feature subsets:', {k:len(v) for k,v in fsets.items()})
    print('Condition counts:',df.condition.value_counts().to_dict())
    print('Mean rating by condition:',df.groupby('condition').rating_mean.mean().round(3).to_dict())
    print('Across-pair rating mean range:',[round(x,3) for x in
          (df.groupby('pair').rating_mean.mean().min(),df.groupby('pair').rating_mean.mean().max())])
    predictions, summary, alphas, folds = nested_group_cv(df, fsets, args.outer_folds, args.inner_folds)
    print('\nOUT-OF-FOLD RESULTS (lower MAE is better)')
    print(summary.round(4).to_string(index=False))
    out=root/'outputs/connectivity/baseline_diagnostics'
    out.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(out/'nested_cv_predictions.csv',index=False)
    summary.to_csv(out/'nested_cv_summary.csv',index=False)
    alphas.to_csv(out/'selected_alphas.csv',index=False)
    folds.to_csv(out/'fold_assignments.csv',index=False)
    (out/'feature_sets.json').write_text(json.dumps(fsets,indent=2))
    print('\nSaved diagnostics to:',out)
    print('No EEG or connectivity source files changed.')


if __name__=='__main__': main()
