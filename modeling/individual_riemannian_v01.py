#!/usr/bin/env python3
"""NeuroSync Phase 2: dyad-held-out prediction of A and B individual ratings.

Shared, exchange-equivariant person-level Ridge: [self EEG, partner EEG,
(optional) orientation-preserving joint log-SPD cross block]. Predictions are
produced separately for A and B; only training dyads fit data-dependent steps.

Reads existing QC-approved Riemannian SPD and behavior caches. Read-only inputs.
Not a classifier and not a guaranteed EEG decoding result. Exploratory study.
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

import riemannian_v01 as riem
import riemannian_independent_v02 as indep
import behavior_riemannian_v01 as previous

VERSION = '1.0.0'
OUT = 'outputs/modeling/individual_riemannian_v01'
VIEWS = ('self', 'self_partner', 'self_partner_inter')
BEHAVIOR_ALPHAS = (1., 10., 100.)
EEG_ALPHAS = (1e4, 1e5, 1e6)
GAMMAS = (0., 0.5, 1.)


def subject_rows(trial_indices):
    """Each selected trial contributes exactly A then B, with no inter-trial mixing."""
    ids = np.asarray(trial_indices, dtype=int)
    return np.stack((2 * ids, 2 * ids + 1), axis=1).reshape(-1)


def make_person_views(independent: np.ndarray, joint: np.ndarray | None = None,
                      views=VIEWS) -> dict[str, np.ndarray]:
    """Return person-ordered [A0,B0,A1,B1,...] feature matrices.

    Self/partner blocks come from *independently fitted* 27x27 OAS covariances.
    Joint log cross-block is orientation-correct (AB for A, BA for B); it is not
    a pure phase-coupling statistic, nor an independently regularized block.
    """
    if not views or any(v not in VIEWS for v in views):
        raise ValueError(f'Unknown person view(s): {views}')
    c = np.asarray(independent)
    if c.ndim != 5 or c.shape[1:] != (len(riem.BANDS), 2, 27, 27):
        raise ValueError(f'Expected [trials,{len(riem.BANDS)},2,27,27], got {c.shape}')
    if not np.isfinite(c).all() or not np.allclose(c, c.swapaxes(-1, -2), atol=1e-7):
        raise ValueError('Independent covariances must be symmetric and finite')
    n, bands = c.shape[:2]
    d = 27 * 28 // 2
    sides = np.empty((n, bands, 2, d), dtype=np.float32)
    for ti in range(n):
        for bi in range(bands):
            for pi in (0, 1):
                sides[ti, bi, pi] = riem.vech_scaled(riem.symmetric_log_spd(c[ti, bi, pi]))
    a = sides[:, :, 0, :].reshape(n, bands * d)
    b = sides[:, :, 1, :].reshape(n, bands * d)
    own = np.stack([a, b], axis=1).reshape(n * 2, bands * d)
    partner = np.stack([b, a], axis=1).reshape(n * 2, bands * d)
    result = {}
    if 'self' in views:
        result['self'] = own
    if 'self_partner' in views:
        result['self_partner'] = np.concatenate([own, partner], axis=1)
    if 'self_partner_inter' in views:
        if joint is None:
            raise ValueError('Joint 54-channel SPD required for inter-block view')
        full = np.asarray(joint)
        if full.shape != (n, bands, 54, 54):
            raise ValueError(f'Joint covariance shape {full.shape} mismatches {(n, bands, 54, 54)}')
        ab = np.empty((n, bands, 27 * 27), dtype=np.float32)
        ba = np.empty_like(ab)
        for ti in range(n):
            for bi in range(bands):
                logc = riem.symmetric_log_spd(full[ti, bi])
                block = np.float32(np.sqrt(2.)) * logc[:27, 27:]
                ab[ti, bi] = block.reshape(-1)
                ba[ti, bi] = block.T.reshape(-1)
        both = np.stack([ab.reshape(n, -1), ba.reshape(n, -1)], axis=1).reshape(n * 2, -1)
        result['self_partner_inter'] = np.concatenate([own, partner, both], axis=1)
    if any(not np.isfinite(x).all() for x in result.values()):
        raise ValueError('Nonfinite features in SPD view')
    return result


def load_real_data(root: Path, views=VIEWS):
    """Load same 30-pair, 1198-trial cohort used in previous Phase 1 models."""
    full, canonical, channels = riem.load_all_covariances(root)
    required = {'pair', 'trial', 'condition', 'rating_A', 'rating_B', 'rating_mean'}
    if not required.issubset(canonical):
        raise ValueError(f'Canonical table missing personal labels {required-set(canonical)}')
    frame = canonical[list(('pair', 'trial', 'condition', 'rating_A', 'rating_B', 'rating_mean'))].copy()
    if frame[['rating_A', 'rating_B', 'rating_mean']].isna().any().any():
        raise ValueError('Missing personal rating target')
    if not frame[['rating_A', 'rating_B']].stack().between(1, 7).all():
        raise ValueError('Individual ratings must be in 1..7')
    if not np.allclose((frame.rating_A + frame.rating_B) / 2,
                       frame.rating_mean, atol=1e-8, rtol=0):
        raise ValueError('Joint label does not equal average of two validated individual labels')
    if frame[['pair', 'trial']].duplicated().any():
        raise ValueError('Duplicate trial keys')
    behavior = previous.load_behavior_for_canonical(root, canonical)
    if not np.array_equal(behavior[['pair', 'trial']].to_numpy(int),
                          frame[['pair', 'trial']].to_numpy(int)):
        raise ValueError('Behavior features do not match canonical trial order')
    if not np.array_equal(behavior['condition'].to_numpy(int), frame['condition'].to_numpy(int)):
        raise ValueError('Behavior conditions differ from canonical metadata')
    frame['mean_synchronization_performance'] = behavior['mean_synchronization_performance'].to_numpy(float)
    independent = indep.load_independent(root, canonical, channels)
    designs = make_person_views(independent, full if 'self_partner_inter' in views else None, views)
    print(f'Loaded {len(frame)} trials from {frame.pair.nunique()} pairs, '
          f'{len(frame)*2} person-trial targets; designs='
          f'{ {k: v.shape[1] for k, v in designs.items()} }', flush=True)
    return frame, designs


def flatten_person_targets(frame: pd.DataFrame):
    """No mean-rating target is used for Phase 2 learning."""
    if not {'rating_A', 'rating_B', 'condition', 'pair', 'trial',
            'mean_synchronization_performance'}.issubset(frame):
        raise ValueError('Missing person target or task columns')
    y = frame[['rating_A', 'rating_B']].to_numpy(dtype=float).reshape(-1)
    cond = np.repeat(frame['condition'].to_numpy(dtype=int), 2)
    groups = np.repeat(frame['pair'].to_numpy(dtype=int), 2)
    xb = np.repeat(frame[['mean_synchronization_performance']].to_numpy(dtype=float), 2, axis=0)
    if not np.isfinite(y).all() or not np.isin(cond, (0, 1)).all() or not np.isfinite(groups).all():
        raise ValueError('Invalid targets, condition or dyad IDs')
    return y, cond, groups, xb


def condition_predict(ytrain, ctrain, cother):
    """Exchange-invariant condition averages from training individuals only."""
    mean = float(np.mean(ytrain))
    means = {i: float(np.mean(ytrain[ctrain == i])) if np.any(ctrain == i) else mean
             for i in (0, 1)}
    return np.array([means[int(c)] for c in cother], dtype=float)


def fit_behavior(xtr, ytr, ctr, xte, cte, alpha, gamma):
    """Return in-sample training and unseen-sample behavior predictions."""
    base_train = condition_predict(ytr, ctr, ctr)
    base_test = condition_predict(ytr, ctr, cte)
    if gamma == 0:
        return base_train, base_test
    model = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                          Ridge(alpha=float(alpha)))
    model.fit(xtr, ytr - base_train)
    return (np.clip(base_train + gamma * model.predict(xtr), 1., 7.),
            np.clip(base_test + gamma * model.predict(xte), 1., 7.))


def pair_average_mae(y, pred, groups):
    if not np.isfinite(pred).all():
        raise ValueError('Incomplete validation predictions')
    uniq, inv = np.unique(groups, return_inverse=True)
    err = np.abs(np.asarray(y) - np.asarray(pred))
    return float(np.mean(np.bincount(inv, weights=err) / np.bincount(inv)))


def _select(candidates, y, groups):
    return min(candidates, key=lambda k: (pair_average_mae(y, candidates[k], groups),
                                          k[1], -k[0]))


def choose_behavior(xb, y, c, g, *, inner=4, alphas=BEHAVIOR_ALPHAS, gammas=GAMMAS):
    """Inner dyad-CV across BOTH individuals, never splitting a recorded pair."""
    if 0. not in gammas:
        raise ValueError('Gamma=0 required for safe baseline')
    options = {(a, gamma): np.full(len(y), np.nan) for a in alphas for gamma in gammas}
    for tr, val in GroupKFold(n_splits=inner).split(xb, y, g):
        if set(g[tr]) & set(g[val]):
            raise AssertionError('Inner training/validation dyads overlap')
        for alpha in alphas:
            _, pred = fit_behavior(xb[tr], y[tr], c[tr], xb[val], c[val], alpha, 1.)
            base = condition_predict(y[tr], c[tr], c[val])
            for gamma in gammas:
                options[alpha, gamma][val] = np.clip(base + gamma * (pred - base), 1., 7.)
    return _select(options, y, g)


def eeg_residual_fit(xtr, y_resid, xte, alpha):
    """Train-only reference, scaler and regularized multi-target EEG regression."""
    xtr = np.asarray(xtr)
    xte = np.asarray(xte)
    target = np.asarray(y_resid)
    if xtr.ndim != 2 or xte.ndim != 2 or xtr.shape[1] != xte.shape[1]:
        raise ValueError('Invalid feature shapes')
    if target.ndim != 2 or target.shape != (len(xtr), 2):
        raise ValueError('Targets must have condition and behavior residual columns')
    if not np.isfinite(xtr).all() or not np.isfinite(xte).all() or not np.isfinite(target).all():
        raise ValueError('Nonfinite EEG inputs or residual targets')
    reference = xtr.mean(axis=0)  # log-Euclidean reference, train only
    model = make_pipeline(StandardScaler(), Ridge(alpha=float(alpha), solver='lsqr', tol=1e-5))
    model.fit(xtr - reference, target)
    pred = model.predict(xte - reference)
    if pred.shape != (len(xte), 2):
        raise AssertionError('Ridge multi-target predictions are malformed')
    return pred


def choose_eeg_both(xg, xb, y, c, g, behavior_hyper, *, inner=4,
                    alphas=EEG_ALPHAS, gammas=GAMMAS):
    """Select EEG amplitude separately for condition-only and behavior baselines."""
    if 0. not in gammas:
        raise ValueError('EEG gamma=0 required')
    options_c = {(a, gamma): np.full(len(y), np.nan) for a in alphas for gamma in gammas}
    options_b = {(a, gamma): np.full(len(y), np.nan) for a in alphas for gamma in gammas}
    for tr, val in GroupKFold(n_splits=inner).split(xg, y, g):
        if set(g[tr]) & set(g[val]):
            raise AssertionError('Inner dyad overlap')
        c_tr = condition_predict(y[tr], c[tr], c[tr])
        c_val = condition_predict(y[tr], c[tr], c[val])
        b_tr, b_val = fit_behavior(xb[tr], y[tr], c[tr], xb[val], c[val], *behavior_hyper)
        resid = np.column_stack([y[tr] - c_tr, y[tr] - b_tr])
        for alpha in alphas:
            change = eeg_residual_fit(xg[tr], resid, xg[val], alpha)
            for gamma in gammas:
                options_c[alpha, gamma][val] = np.clip(c_val + gamma * change[:, 0], 1., 7.)
                options_b[alpha, gamma][val] = np.clip(b_val + gamma * change[:, 1], 1., 7.)
    return _select(options_c, y, g), _select(options_b, y, g)


def predict_eeg_both(xg_train, xg_test, xb_train, xb_test, ytrain,
                     ctrain, ctest, behavior_hyper, eeg_hyper_c, eeg_hyper_b):
    c_tr = condition_predict(ytrain, ctrain, ctrain)
    c_te = condition_predict(ytrain, ctrain, ctest)
    b_tr, b_te = fit_behavior(xb_train, ytrain, ctrain, xb_test, ctest, *behavior_hyper)
    if eeg_hyper_c[1] == 0. and eeg_hyper_b[1] == 0.:
        return c_te.copy(), b_te.copy()
    a_c, g_c = eeg_hyper_c
    a_b, g_b = eeg_hyper_b
    resid = np.column_stack([ytrain - c_tr, ytrain - b_tr])
    if a_c == a_b:
        change = eeg_residual_fit(xg_train, resid, xg_test, a_c)
        change_c, change_b = change[:, 0], change[:, 1]
    else:
        change_c = (eeg_residual_fit(xg_train, resid, xg_test, a_c)[:, 0]
                    if g_c else np.zeros(len(ctest)))
        change_b = (eeg_residual_fit(xg_train, resid, xg_test, a_b)[:, 1]
                    if g_b else np.zeros(len(ctest)))
    return (np.clip(c_te + g_c * change_c, 1., 7.),
            np.clip(b_te + g_b * change_b, 1., 7.))


def bootstrap_comparison(y, p1, p2, groups, *, draws=2000, seed=2026):
    uniq = np.unique(groups)
    differences = np.array([
        np.abs(y[groups == pair] - p1[groups == pair]).mean()
        - np.abs(y[groups == pair] - p2[groups == pair]).mean()
        for pair in uniq
    ])
    if not len(differences):
        raise ValueError('No held-out dyads')
    rng = np.random.default_rng(seed)
    boot = differences[rng.integers(0, len(differences), (draws, len(differences)))].mean(axis=1)
    return (float(differences.mean()), float(np.quantile(boot, .025)),
            float(np.quantile(boot, .975)), int((differences < 0).sum()))


def metrics(y, pred):
    return dict(MAE=float(mean_absolute_error(y, pred)),
                RMSE=float(np.sqrt(mean_squared_error(y, pred))),
                R2=float(r2_score(y, pred)) if len(y) > 1 and np.std(y) > 1e-9 else float('nan'),
                accuracy_within_0_5_percent=float(100 * np.mean(np.abs(y-pred) <= .5)),
                accuracy_within_1_0_percent=float(100 * np.mean(np.abs(y-pred) <= 1.)))


def report(frame: pd.DataFrame, predictions: dict[str, np.ndarray], fold: np.ndarray,
           *, draws=2000, save_dir=None, smoke=False, selected=None):
    """Wide per-trial OOF predictions; compact per-person, pooled and discrepancy summaries."""
    count = len(frame)
    evaluated = fold > 0
    if not evaluated.any():
        raise ValueError('No held-out predictions')
    f = frame.loc[evaluated].copy().reset_index(drop=True)
    fold_used = fold[evaluated]
    pairs = f.pair.to_numpy(int)
    actual = f[['rating_A', 'rating_B']].to_numpy(float)
    oof = f[['pair', 'trial', 'condition', 'rating_A', 'rating_B', 'rating_mean',
             'mean_synchronization_performance']].copy()
    oof.insert(2, 'fold', fold_used)
    primary_base = predictions['condition_only'][evaluated]
    for name, arr in predictions.items():
        pred = arr[evaluated]
        if pred.shape != (len(f), 2) or not np.isfinite(pred).all():
            raise ValueError(f'Incomplete/malformed OOF predictions for {name}')
        oof[f'{name}_A'] = pred[:, 0]
        oof[f'{name}_B'] = pred[:, 1]
        oof[f'{name}_mean'] = pred.mean(axis=1)
        oof[f'{name}_difference_A_minus_B'] = pred[:, 0] - pred[:, 1]
    summary = []
    for name, full in predictions.items():
        pred = full[evaluated]
        for target in ('A', 'B', 'pooled', 'mean', 'difference_A_minus_B'):
            if target == 'A':
                yy, pp, bb, gg = actual[:, 0], pred[:, 0], primary_base[:, 0], pairs
            elif target == 'B':
                yy, pp, bb, gg = actual[:, 1], pred[:, 1], primary_base[:, 1], pairs
            elif target == 'pooled':
                yy, pp, bb, gg = actual.reshape(-1), pred.reshape(-1), primary_base.reshape(-1), np.repeat(pairs, 2)
            elif target == 'mean':
                yy, pp, bb, gg = actual.mean(axis=1), pred.mean(axis=1), primary_base.mean(axis=1), pairs
            else:
                yy, pp, bb, gg = actual[:, 0]-actual[:, 1], pred[:, 0]-pred[:, 1], primary_base[:, 0]-primary_base[:, 1], pairs
            diff, low, high, better = bootstrap_comparison(yy, pp, bb, gg, draws=draws)
            summary.append(dict(model=name, target=target, n_trials=len(f),
                                n_pairs=len(np.unique(pairs)), n_predictions=len(yy),
                                **metrics(yy, pp),
                                pair_avg_delta_MAE_vs_condition=diff,
                                CI95_low=low, CI95_high=high, n_pairs_better=better))
    summary = pd.DataFrame(summary).sort_values(['target', 'MAE']).reset_index(drop=True)
    comparisons = [('condition_behavior', 'condition_only')]
    for v in VIEWS:
        if f'condition_{v}' in predictions:
            comparisons.extend([(f'condition_{v}', 'condition_only'),
                                (f'behavior_{v}', 'condition_behavior')])
    if 'condition_self_partner' in predictions and 'condition_self' in predictions:
        comparisons.extend([('condition_self_partner', 'condition_self'),
                            ('behavior_self_partner', 'behavior_self')])
    if 'condition_self_partner_inter' in predictions and 'condition_self_partner' in predictions:
        comparisons.extend([('condition_self_partner_inter', 'condition_self_partner'),
                            ('behavior_self_partner_inter', 'behavior_self_partner')])
    paired = []
    for model1, model2 in comparisons:
        for target in ('pooled', 'A', 'B'):
            idx = slice(None) if target == 'pooled' else (0 if target == 'A' else 1)
            y = actual.reshape(-1) if target == 'pooled' else actual[:, idx]
            p1 = predictions[model1][evaluated].reshape(-1) if target == 'pooled' else predictions[model1][evaluated][:, idx]
            p2 = predictions[model2][evaluated].reshape(-1) if target == 'pooled' else predictions[model2][evaluated][:, idx]
            g = np.repeat(pairs, 2) if target == 'pooled' else pairs
            d, lo, hi, nb = bootstrap_comparison(y, p1, p2, g, draws=draws)
            paired.append(dict(model_1=model1, model_2=model2, target=target,
                               pair_avg_MAE_1_minus_2=d, CI95_low=lo, CI95_high=hi,
                               n_pairs_model1_better=nb, n_pairs=len(np.unique(pairs))))
    paired = pd.DataFrame(paired)
    if save_dir is not None:
        output = Path(save_dir)
        output.mkdir(parents=True, exist_ok=True)
        oof.to_csv(output/'oof_individual_predictions.csv', index=False)
        summary.to_csv(output/'summary.csv', index=False)
        paired.to_csv(output/'paired_model_comparisons.csv', index=False)
        pd.DataFrame(selected or []).to_csv(output/'chosen_parameters.csv', index=False)
        pair_errors = []
        for pair, part in oof.groupby('pair'):
            row = {'pair': int(pair), 'fold': int(part.fold.iloc[0]),
                   'n_trials': len(part), 'rating_A_mean': float(part.rating_A.mean()),
                   'rating_B_mean': float(part.rating_B.mean()),
                   'rating_difference_abs_mean': float(np.mean(np.abs(part.rating_A - part.rating_B)))}
            for name in predictions:
                row[f'{name}_MAE_A'] = float(np.mean(np.abs(part[f'{name}_A'] - part.rating_A)))
                row[f'{name}_MAE_B'] = float(np.mean(np.abs(part[f'{name}_B'] - part.rating_B)))
            pair_errors.append(row)
        pd.DataFrame(pair_errors).to_csv(output/'pair_errors.csv', index=False)
        (output/'run_info.json').write_text(json.dumps({
            'version': VERSION,
            'n_trials': len(f), 'n_pairs': int(len(np.unique(pairs))),
            'n_person_trials': 2*len(f), 'smoke_only': bool(smoke),
            'objective': 'two individual JointAgencyRatings on the same trial',
            'ordering': 'person 1/A first and person 2/B second; no target averaging',
            'evaluation': 'pair-wise held-out nested CV; 2 ratings from each trial remain in one dyad fold',
            'source_cohort': 'same 1198 QC-approved trials / 30 pairs as Phase 1',
            'geometry': 'independent 27ch OAS log-Euclidean own/partner plus optional oriented 54ch log-SPD cross-block',
            'geometry_reference': 'mean of log-SPD features and standardization fit on training pairs only',
            'behavior': 'MeanSynchronizationPerformance from same trial; available only after observing performance',
            'shared_model': 'one exchange-equivariant pooled person-level Ridge producing separate A/B predictions',
            'warnings': [
                'Exploratory; same 30 pairs have been used repeatedly to examine model candidates.',
                'No independent external test set; confidence intervals do not correct model search.',
                'Adding log-full cross block does not establish true inter-brain synchronization.',
                'The two person-trial targets of each trial are statistically dependent, not independent samples.',
                'No pretrial interpretation for same-trial behavioral synchronization.',
                'Gamma is selected for pair-averaged individual MAE, not mean-rating or disagreement MAE.'
            ]
        }, indent=2))
    print('\nINDIVIDUAL JOINT AGENCY — HELD-OUT TEST RESULTS (lower MAE better)', flush=True)
    print(summary.loc[summary.target.isin(('A', 'B', 'pooled')),
                      ['model','target','n_pairs','n_trials','MAE','RMSE','R2',
                       'accuracy_within_1_0_percent','pair_avg_delta_MAE_vs_condition',
                       'CI95_low','CI95_high']].round(4).to_string(index=False), flush=True)
    print('\nINCREMENTAL PERSON-LEVEL COMPARISONS (pooled A/B; negative = model 1 better)', flush=True)
    print(paired.loc[paired.target.eq('pooled')].round(4).to_string(index=False), flush=True)
    if save_dir is not None:
        print(f'\nSaved: {save_dir}', flush=True)
    if smoke:
        print('SMOKE ONLY: one outer fold — NOT a reportable full evaluation', flush=True)
    return summary, oof, paired


def run_cv(frame: pd.DataFrame, designs: dict[str, np.ndarray], *,
           outer=5, inner=4, alphas_b=BEHAVIOR_ALPHAS, alphas_e=EEG_ALPHAS,
           gammas=GAMMAS, draws=2000, max_outer_folds=None, save_dir=None):
    n = len(frame)
    yy, cc, gg, bb = flatten_person_targets(frame)
    if n == 0 or len(np.unique(gg)) < max(outer, inner):
        raise ValueError('Not enough independent pairs for nested CV')
    if not designs or any(v not in VIEWS for v in designs):
        raise ValueError('No known EEG views')
    if not set(gammas) & {0.}:
        raise ValueError('Gamma=0 is mandatory')
    if any(x.shape[0] != 2*n or not np.isfinite(x).all() for x in designs.values()):
        raise ValueError('Features must have two finite individual rows per trial')
    name_to_view = {'condition_only': None, 'condition_behavior': None}
    for v in designs:
        name_to_view['condition_'+v] = v
        name_to_view['behavior_'+v] = v
    pred = {name: np.full((n, 2), np.nan) for name in name_to_view}
    folds = np.zeros(n, dtype=int)
    chosen=[]
    gp = frame.pair.to_numpy(int)
    for fi, (tri, tei) in enumerate(GroupKFold(n_splits=outer).split(np.zeros(n), gp, gp), 1):
        if max_outer_folds is not None and fi > max_outer_folds:
            break
        if set(gp[tri]) & set(gp[tei]):
            raise AssertionError('Outer pair contamination')
        si_tr, si_te = subject_rows(tri), subject_rows(tei)
        ytr, ctr, gtr, btr = yy[si_tr], cc[si_tr], gg[si_tr], bb[si_tr]
        yte, cte, bte = yy[si_te], cc[si_te], bb[si_te]
        baseline_test = condition_predict(ytr, ctr, cte)
        behavior_hyper = choose_behavior(btr, ytr, ctr, gtr,
                                         inner=inner, alphas=alphas_b, gammas=gammas)
        _, behavior_test = fit_behavior(btr, ytr, ctr, bte, cte, *behavior_hyper)
        pred['condition_only'][tei] = baseline_test.reshape(len(tei), 2)
        pred['condition_behavior'][tei] = behavior_test.reshape(len(tei), 2)
        folds[tei] = fi
        chosen.append(dict(fold=fi, model='condition_behavior', alpha=float(behavior_hyper[0]),
                           gamma=float(behavior_hyper[1]), train_pairs=len(set(gp[tri])),
                           test_pairs=len(set(gp[tei]))))
        details=[]
        for view, matrix in designs.items():
            xtr, xte = matrix[si_tr], matrix[si_te]
            hc, hb = choose_eeg_both(xtr, btr, ytr, ctr, gtr, behavior_hyper,
                                     inner=inner, alphas=alphas_e, gammas=gammas)
            pc, pb = predict_eeg_both(xtr, xte, btr, bte, ytr, ctr, cte, behavior_hyper, hc, hb)
            pred['condition_'+view][tei] = pc.reshape(len(tei), 2)
            pred['behavior_'+view][tei] = pb.reshape(len(tei), 2)
            for prefix, (alpha, gamma) in [('condition', hc), ('behavior', hb)]:
                chosen.append(dict(fold=fi, model=f'{prefix}_{view}', alpha=float(alpha),
                                   gamma=float(gamma), train_pairs=len(set(gp[tri])),
                                   test_pairs=len(set(gp[tei]))))
            details.append(f'{view}:c(a={hc[0]:g},g={hc[1]:g})/b(a={hb[0]:g},g={hb[1]:g})')
        print(f'Fold {fi}: {len(set(gp[tri]))} train, {len(set(gp[tei]))} test pairs '
              f'| behavior(a={behavior_hyper[0]:g},g={behavior_hyper[1]:g}) '
              + ' ; '.join(details), flush=True)
    return report(frame, pred, folds, draws=draws, save_dir=save_dir,
                  smoke=max_outer_folds is not None, selected=chosen)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    flags = ap.add_mutually_exclusive_group(required=True)
    flags.add_argument('--smoke', action='store_true')
    flags.add_argument('--evaluate', action='store_true')
    ap.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument('--views', nargs='+', choices=VIEWS, default=list(VIEWS))
    ap.add_argument('--bootstrap-draws', type=int, default=2000)
    args = ap.parse_args(argv)
    frame, designs = load_real_data(args.root.expanduser().resolve(), tuple(args.views))
    out = args.root.expanduser().resolve() / OUT
    if args.smoke:
        run_cv(frame, designs, outer=5, inner=2,
               alphas_b=(1., 100.), alphas_e=(1e5,),
               gammas=(0., 1.), draws=100,
               max_outer_folds=1, save_dir=out/'smoke')
    else:
        run_cv(frame, designs, draws=args.bootstrap_draws, save_dir=out)


if __name__ == '__main__':
    main()
