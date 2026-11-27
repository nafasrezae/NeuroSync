#!/usr/bin/env python3
"""Test whether trial-level EEG PLV improves a training-only condition baseline.

Non-destructive. Nested GroupKFold by pair; inner model selection by pair.
Features derived only from existing connectivity CSVs. No test-pair labels used
in baseline estimation, scaling, hyperparameter selection or model fitting.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from baseline_check import feature_sets, read_dataset, train_mean_by_condition

DEFAULT_ALPHAS = (1., 10., 100., 1000., 10000., 100000., 1000000.)
DEFAULT_MODELS = ('inter_5', 'compact_15', 'intra_only', 'inter_only', 'all_plv')


def _model(alpha: float):
    # Input integrity checked by baseline_check.read_dataset (no missing PLV).
    return make_pipeline(StandardScaler(), Ridge(alpha=float(alpha)))


def fit_conditional_residual_predict(x_train, y_train, c_train, x_test, c_test, alpha):
    """Fit PLV only to training residuals after train-only condition baseline."""
    y_train = np.asarray(y_train, float)
    c_train = np.asarray(c_train, float)
    c_test = np.asarray(c_test, float)
    baseline_train = train_mean_by_condition(y_train, c_train, c_train)
    baseline_test = train_mean_by_condition(y_train, c_train, c_test)
    model = _model(alpha)
    model.fit(np.asarray(x_train, float), y_train - baseline_train)
    return np.clip(baseline_test + model.predict(np.asarray(x_test, float)), 1.0, 7.0)


def select_alpha_incremental(x, y, c, groups, n_splits=4, alphas=DEFAULT_ALPHAS):
    """Model selection based on inner held-out pair MAE only."""
    splits = list(GroupKFold(n_splits=n_splits).split(x, y, groups))
    errors = {float(a): [] for a in alphas}
    for train, valid in splits:
        if not set(groups[train]).isdisjoint(groups[valid]):
            raise AssertionError('Inner pair leakage')
        for alpha in errors:
            pred = fit_conditional_residual_predict(
                x[train], y[train], c[train], x[valid], c[valid], alpha)
            errors[alpha].extend(abs(y[valid]-pred))
    # Ties favor stronger regularization, including shrinkage toward condition-only.
    return min(errors, key=lambda a: (np.mean(errors[a]), -a))


def pair_bootstrap_mae_delta(y, pred, reference, groups, *, n_boot=5000, seed=42):
    """Cluster bootstrap CI for pair-mean MAE difference (new - reference).

    Treat as exploratory: held-out predictions share overlapping training folds,
    so confidence intervals are descriptive, not exact inferential guarantees.
    """
    unique = np.unique(groups)
    differences = np.array([
        np.mean(abs(y[groups == p]-pred[groups == p]))
        - np.mean(abs(y[groups == p]-reference[groups == p])) for p in unique
    ])
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(unique), size=(n_boot, len(unique)))
    boot = differences[draws].mean(axis=1)
    return {
        'pair_avg_MAE_delta_vs_condition': float(np.mean(differences)),
        'paired_bootstrap_CI95_low': float(np.quantile(boot, .025)),
        'paired_bootstrap_CI95_high': float(np.quantile(boot, .975)),
        'n_pairs_better_than_condition': int(np.sum(differences < 0)),
        'n_pairs': int(len(unique)),
    }, unique, differences


def evaluate(df, sets, *, outer_splits=5, inner_splits=4, alphas=DEFAULT_ALPHAS,
             bootstrap_draws=5000, verbose=True):
    if len(np.unique(df.pair)) < max(outer_splits,inner_splits + 1):
        raise ValueError('Insufficient unique pairs')
    y = df.rating_mean.to_numpy(float)
    c = df.condition.to_numpy(float)
    groups = df.pair.to_numpy(int)
    pred = {'mean_baseline': np.full(len(df), np.nan),
            'condition_baseline': np.full(len(df), np.nan)}
    pred.update({f'condition_plus_{name}': np.full(len(df), np.nan) for name in sets})
    selected = []
    fold_indices = np.full(len(df), -1, int)
    for fold, (tr,te) in enumerate(GroupKFold(n_splits=outer_splits).split(df,y,groups),start=1):
        assert set(groups[tr]).isdisjoint(groups[te])
        fold_indices[te] = fold
        pred['mean_baseline'][te] = np.mean(y[tr])
        pred['condition_baseline'][te] = train_mean_by_condition(y[tr],c[tr],c[te])
        params=[]
        for name, columns in sets.items():
            if not columns or not set(columns).issubset(df.columns):
                raise ValueError(f'Invalid columns in {name}')
            X=df[columns].to_numpy(float)
            if not np.isfinite(X).all():
                raise ValueError(f'PLV features contain nonfinite values in {name}')
            a=select_alpha_incremental(X[tr],y[tr],c[tr],groups[tr],inner_splits,alphas)
            pred[f'condition_plus_{name}'][te]=fit_conditional_residual_predict(
                X[tr],y[tr],c[tr],X[te],c[te],a)
            selected.append({'fold':fold,'model':f'condition_plus_{name}',
                             'alpha':a,'train_pairs':int(len(set(groups[tr]))),
                             'test_pairs':int(len(set(groups[te])))})
            params.append(f'{name}={a:g}')
        if verbose:
            print(f'Fold {fold}: {len(set(groups[tr]))} train pairs, '
                  f'{len(set(groups[te]))} test pairs | ' + '; '.join(params), flush=True)
    if (fold_indices == -1).any() or not all(np.isfinite(v).all() for v in pred.values()):
        raise AssertionError('Missing out-of-fold predictions')
    out=df[['pair','trial','condition','rating_mean']].copy()
    out.insert(2,'fold',fold_indices)
    for key,p in pred.items():
        out[f'pred_{key}']=p
    records=[]
    deltas=[]
    for name,p in pred.items():
        pair_maes=np.array([np.mean(abs(y[groups == pair]-p[groups == pair]))
                           for pair in np.unique(groups)])
        stats={'model':name,
               'n_features':len(sets[name.removeprefix('condition_plus_')])
               if name.startswith('condition_plus_') else 0,
               'MAE':float(mean_absolute_error(y,p)),
               'pair_avg_MAE':float(pair_maes.mean()),
               'RMSE':float(np.sqrt(mean_squared_error(y,p))),
               'R2':float(r2_score(y,p)),
               'Pearson':float(np.corrcoef(y,p)[0,1]) if np.std(p)>0 else np.nan}
        if name not in ('condition_baseline','mean_baseline'):
            boost, unique, diffs=pair_bootstrap_mae_delta(
                y,p,pred['condition_baseline'],groups,n_boot=bootstrap_draws)
            stats.update(boost)
            deltas.extend({'pair':int(pair),'model':name,
                           'MAE_delta_vs_condition':float(d)} for pair,d in zip(unique,diffs))
        else:
            stats.update({k:np.nan for k in ('pair_avg_MAE_delta_vs_condition',
                'paired_bootstrap_CI95_low','paired_bootstrap_CI95_high',
                'n_pairs_better_than_condition','n_pairs')})
        records.append(stats)
    summary=pd.DataFrame(records).sort_values('MAE').reset_index(drop=True)
    return out,summary,pd.DataFrame(selected),pd.DataFrame(deltas)


def main():
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    arg.add_argument('--bootstrap-draws',type=int,default=5000)
    arg.add_argument('--outer-folds',type=int,default=5)
    arg.add_argument('--inner-folds',type=int,default=4)
    args=arg.parse_args()
    if args.bootstrap_draws<100:
        arg.error('bootstrap draws must be >=100')
    root=args.root.expanduser().resolve()
    # Pandas 3.x warns of DataFrame column block fragmentation at merge;
    # this performance warning does not affect values or validation.
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',pd.errors.PerformanceWarning)
        df,feature_dict=read_dataset(root)
    features={m: feature_dict[m] for m in DEFAULT_MODELS}
    print(f'Pairs: {df.pair.nunique()}, trials: {len(df)}')
    print('Comparing CONDITION-ONLY vs CONDITION + PLV with nested pair-held-out CV.')
    print('Features:',{k:len(v) for k,v in features.items()})
    predictions,summary,alphas,deltas=evaluate(
        df,features,outer_splits=args.outer_folds,inner_splits=args.inner_folds,
        bootstrap_draws=args.bootstrap_draws)
    out=root/'outputs/connectivity/baseline_diagnostics/incremental_condition'
    out.mkdir(parents=True,exist_ok=True)
    predictions.to_csv(out/'predictions.csv',index=False)
    summary.to_csv(out/'summary.csv',index=False)
    alphas.to_csv(out/'selected_alphas.csv',index=False)
    deltas.to_csv(out/'pair_deltas.csv',index=False)
    (out/'run_info.json').write_text(json.dumps({
        'outer_folds':args.outer_folds,'inner_folds':args.inner_folds,
        'alphas':list(DEFAULT_ALPHAS),'feature_sets':features,
        'bootstrap_draws':args.bootstrap_draws,
        'bootstrap_note':'Exploratory paired cluster bootstrap of pooled out-of-fold pair errors; intervals are not exact independent-sample tests.'},indent=2))
    print('\nOUT-OF-FOLD RESULTS (smaller MAE better):')
    print(summary[['model','n_features','MAE','pair_avg_MAE','R2',
        'pair_avg_MAE_delta_vs_condition','paired_bootstrap_CI95_low',
        'paired_bootstrap_CI95_high','n_pairs_better_than_condition']].round(4).to_string(index=False))
    print('\nSaved to',out)
    print('No existing EEG, connectivity or baseline outputs were modified.')

if __name__=='__main__':
    main()
