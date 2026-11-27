#!/usr/bin/env python3
"""NeuroSync Phase II: held-out dyad Mean/Difference dual-head Log-Euclidean Ridge.

Individual targets are y_A and y_B. The symmetric head predicts their mean;
the antisymmetric head predicts their SIGNED difference (A-B). This is a
low-capacity supervised exploratory benchmark, not a claim of decoding success.

Input: existing QC-approved independent-person 27x27 OAS SPD caches, original
labels and same-trial behavior features. No preprocessing/model files modified.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import individual_riemannian_v01 as indiv
import behavior_erp_v01 as behavior

VERSION = '1.0.0'
OUTPUT = 'outputs/modeling/individual_mean_difference_v01'
MEAN_EEG_ALPHAS = (1e4, 1e5, 1e6)
DIFF_EEG_ALPHAS = (1e4, 1e5, 1e6)
EEG_GAMMAS = (0., .25, .5, 1.)
# Behavior is re-fit identically to the previously evaluated mean-rating model.
BEHAVIOR_ALPHAS = behavior.ALPHAS
BEHAVIOR_GAMMAS = behavior.GAMMAS


def make_symmetry_features(person_rows: np.ndarray):
    """[2*n,p] A,B interleaved -> [n,2*p] invariant and [n,p] anti-invariant.

    The symmetric view contains both pair mean and |A-B| of log-SPD features.
    The signed view retains A-B orientation; swapping persons reverses sign.
    """
    x = np.asarray(person_rows, dtype=np.float64)
    if x.ndim != 2 or len(x) % 2 or x.shape[1] < 1 or not np.isfinite(x).all():
        raise ValueError('Expected finite interleaved A,B person features [2*n,p]')
    a, b = x[::2], x[1::2]
    difference = a - b
    invariant = np.concatenate([.5 * (a+b), np.abs(difference)], axis=1)
    return invariant, difference


def swap_person_rows(person_rows):
    x = np.asarray(person_rows)
    return x.reshape(-1, 2, x.shape[1])[:, ::-1, :].reshape(x.shape)


def validate_frame(frame):
    needed = ('pair', 'trial', 'condition', 'rating_A', 'rating_B',
              'rating_mean', 'mean_synchronization_performance')
    if not set(needed).issubset(frame):
        raise ValueError('Missing canonical individual ratings or behavior input')
    if frame[list(needed)].isna().any().any():
        raise ValueError('Missing canonical trial, score, condition or behavior')
    if frame[['pair', 'trial']].duplicated().any():
        raise ValueError('Duplicate dyad-trial key')
    y = frame[['rating_A', 'rating_B']].to_numpy(float)
    if not np.isfinite(y).all() or np.any((y < 1) | (y > 7)):
        raise ValueError('Ratings must be in [1,7]')
    if not np.allclose(y.mean(axis=1), frame['rating_mean'], atol=1e-9, rtol=0):
        raise ValueError('Individual targets do not agree with validated mean')
    if not frame['condition'].isin((0, 1)).all():
        raise ValueError('Condition must be coded 0 or 1')
    if not np.isfinite(frame.mean_synchronization_performance.to_numpy(float)).all():
        raise ValueError('Behavior covariate is not finite')


def load_real_data(root: Path):
    frame, designs = indiv.load_real_data(root, views=('self',))
    validate_frame(frame)
    symmetric, signed = make_symmetry_features(designs['self'])
    print(f'Loaded {len(frame)} trials, {frame.pair.nunique()} dyads; '
          f'mean EEG features={symmetric.shape[1]}, signed-difference EEG '
          f'features={signed.shape[1]}', flush=True)
    return frame, symmetric, signed


def conditional_mean(y_train, cond_train, cond_other):
    return behavior.condition_pred(y_train, cond_train, cond_other)


def fit_behavior(xtr, ytr, ctr, xte, cte, alpha, gamma):
    """Exactly the prior behavior baseline, using training-dyad targets only."""
    ctrain, res_train = behavior.fit_predict(xtr, ytr, ctr, xtr, ctr, alpha)
    ctest, res_test = behavior.fit_predict(xtr, ytr, ctr, xte, cte, alpha)
    return (np.clip(ctrain + gamma*res_train, 1., 7.),
            np.clip(ctest + gamma*res_test, 1., 7.))


def pair_mae(y, pred, groups):
    err = np.abs(np.asarray(y, float) - np.asarray(pred, float))
    if len(err) != len(groups) or not np.isfinite(err).all():
        raise ValueError('Incomplete paired validation predictions')
    return float(np.mean([err[np.asarray(groups) == p].mean()
                          for p in np.unique(groups)]))


def choose_behavior(xb, ymean, condition, pair, *, inner=4,
                    alphas=BEHAVIOR_ALPHAS, gammas=BEHAVIOR_GAMMAS):
    return behavior.choose_inner(xb, ymean, condition, pair, inner,
                                 alphas=alphas, gammas=gammas)


def fit_eeg_mean(xtr, yresid, xte, alpha):
    """Train-only log-Euclidean reference and scaler; ordinary mean Ridge."""
    if not (np.isfinite(xtr).all() and np.isfinite(xte).all()
            and np.isfinite(yresid).all()):
        raise ValueError('Nonfinite mean EEG inputs')
    reference = xtr.mean(axis=0)
    estimator = make_pipeline(StandardScaler(),
                              Ridge(alpha=float(alpha), solver='lsqr', tol=1e-6))
    estimator.fit(xtr-reference, yresid)
    return estimator.predict(xte-reference)


def fit_eeg_difference(xtr, dtr, xte, alpha):
    """Anti-equivariant head: no intercept and NO centering of A-B features.

    Scaling is still FIT on training dyads only; with_mean=False ensures that
    changing A/B orientation negates outputs, rather than adding an intercept.
    """
    if not (np.isfinite(xtr).all() and np.isfinite(xte).all()
            and np.isfinite(dtr).all()):
        raise ValueError('Nonfinite difference EEG inputs')
    estimator = make_pipeline(StandardScaler(with_mean=False),
                              Ridge(alpha=float(alpha), solver='lsqr', tol=1e-6,
                                    fit_intercept=False))
    estimator.fit(xtr, dtr)
    return estimator.predict(xte)


def choose_heads(xmean, xdiff, xb, target_mean, target_diff, c, pairs,
                 behavior_hyper, *, inner=4,
                 mean_alphas=MEAN_EEG_ALPHAS,
                 diff_alphas=DIFF_EEG_ALPHAS, gammas=EEG_GAMMAS):
    """Nested dyad-only selection. Difference MAE is an EXPLICIT selection target.

    Mean EEG hyperparameters minimize held-out pair-mean MAE of mean ratings.
    Signed difference parameters minimize held-out pair-mean MAE of A-B. This
    prevents an apparent person-score improvement from silently becoming proof
    of disagreement decoding. Gamma=0 is always an available null head.
    """
    if 0. not in gammas:
        raise ValueError('Gamma=0 null head is mandatory')
    if len(np.unique(pairs)) < inner:
        raise ValueError('Too few training pairs for inner cross-validation')
    opts_mean = {(a, g): np.full(len(target_mean), np.nan)
                 for a in mean_alphas for g in gammas}
    opts_diff = {(a, g): np.full(len(target_diff), np.nan)
                 for a in diff_alphas for g in gammas}
    for tr, va in GroupKFold(n_splits=inner).split(xmean, target_mean, pairs):
        if set(pairs[tr]) & set(pairs[va]):
            raise AssertionError('Inner dyad leakage')
        btr, bva = fit_behavior(xb[tr], target_mean[tr], c[tr],
                               xb[va], c[va], *behavior_hyper)
        for alpha in mean_alphas:
            chg = fit_eeg_mean(xmean[tr], target_mean[tr] - btr,
                               xmean[va], alpha)
            for gamma in gammas:
                opts_mean[alpha, gamma][va] = np.clip(bva + gamma*chg, 1., 7.)
        for alpha in diff_alphas:
            dchange = fit_eeg_difference(xdiff[tr], target_diff[tr],
                                         xdiff[va], alpha)
            for gamma in gammas:
                opts_diff[alpha, gamma][va] = gamma*dchange
    # Conservative ties: prefer no EEG, then stronger regularization.
    mean_hyper = min(opts_mean, key=lambda k: (pair_mae(target_mean, opts_mean[k], pairs),
                                               k[1], -k[0]))
    diff_hyper = min(opts_diff, key=lambda k: (pair_mae(target_diff, opts_diff[k], pairs),
                                               k[1], -k[0]))
    return mean_hyper, diff_hyper


def reconstruct(m, d):
    """Reconstruct A/B with clip at physical 1..7 rating scale."""
    m = np.asarray(m, float)
    d = np.asarray(d, float)
    if m.shape != d.shape:
        raise ValueError('Mean and difference must be parallel vectors')
    return np.clip(np.column_stack((m+d/2, m-d/2)), 1., 7.)


def predict_heads(xmean_tr, xmean_te, xdiff_tr, xdiff_te,
                  xb_tr, xb_te, y_mean_tr, y_diff_tr, c_tr, c_te,
                  behavior_hyper, mean_hyper, diff_hyper):
    btr, bte = fit_behavior(xb_tr, y_mean_tr, c_tr,
                           xb_te, c_te, *behavior_hyper)
    m_alpha, m_gamma = mean_hyper
    d_alpha, d_gamma = diff_hyper
    mdiff = np.zeros(len(c_te), float)
    if m_gamma:
        mdiff = fit_eeg_mean(xmean_tr, y_mean_tr-btr, xmean_te, m_alpha)
    pred_m = np.clip(bte + m_gamma*mdiff, 1., 7.)
    pred_d = (d_gamma*fit_eeg_difference(xdiff_tr, y_diff_tr, xdiff_te, d_alpha)
              if d_gamma else np.zeros(len(c_te), float))
    return bte, pred_m, pred_d


def bootstrap_mae(y, p1, p2, pairs, *, draws=2000, seed=2026):
    p = np.asarray(pairs)
    diffs = np.array([np.abs(y[p==i]-p1[p==i]).mean()
                      - np.abs(y[p==i]-p2[p==i]).mean() for i in np.unique(p)])
    rng = np.random.default_rng(seed)
    bs = diffs[rng.integers(len(diffs), size=(draws, len(diffs)))].mean(1)
    return dict(pair_avg_MAE_1_minus_2=float(diffs.mean()),
                CI95_low=float(np.quantile(bs, .025)),
                CI95_high=float(np.quantile(bs, .975)),
                n_pairs_model1_better=int((diffs < -1e-10).sum()))


def safe_corr(a, b):
    if np.std(a) < 1e-10 or np.std(b) < 1e-10:
        return float('nan')
    return float(np.corrcoef(a, b)[0, 1])


def continuous_metrics(y, pred, *, signed=False, pairs=None):
    y, pred = np.asarray(y), np.asarray(pred)
    result = dict(MAE=float(mean_absolute_error(y, pred)),
                  RMSE=float(np.sqrt(mean_squared_error(y, pred))),
                  R2=float(r2_score(y, pred)) if np.std(y)>1e-10 else float('nan'),
                  accuracy_within_0_5_percent=float(100*np.mean(np.abs(y-pred)<=.5)),
                  accuracy_within_1_0_percent=float(100*np.mean(np.abs(y-pred)<=1.)))
    if signed:
        result.update(pearson_r=safe_corr(y, pred),
                      sd_true=float(np.std(y)), sd_pred=float(np.std(pred)),
                      fraction_predicted_abs_ge_1=float(np.mean(np.abs(pred)>=1)),
                      fraction_true_abs_ge_1=float(np.mean(np.abs(y)>=1)))
        if pairs is not None:
            g = np.asarray(pairs)
            yy = y - pd.Series(y).groupby(g).transform('mean').to_numpy()
            pp = pred - pd.Series(pred).groupby(g).transform('mean').to_numpy()
            result['within_pair_centered_r'] = safe_corr(yy, pp)
        mask = np.abs(y) >= 1
        result['nonzero_sign_accuracy_percent'] = (
            float(100*np.mean(np.sign(y[mask])==np.sign(pred[mask])))
            if mask.any() else float('nan'))
    return result


def compare_old_behavior(root, oof, *, atol=2e-5, required=True):
    """Reproduce exact previous Condition+Behavior out-of-fold mean predictions."""
    file = root / 'outputs/modeling/behavior_erp_v01/oof_predictions.csv'
    if not file.exists():
        if required:
            raise FileNotFoundError(f'Missing original behavioral OOF: {file}')
        return False
    old = pd.read_csv(file)
    keys = list(map(tuple, oof[['pair','trial']].to_numpy(int)))
    oldkeys = list(map(tuple, old[['pair','trial']].to_numpy(int)))
    if set(keys) != set(oldkeys) or len(keys) != len(old):
        raise ValueError('Behavior OOF and dual-head OOF cohort differ')
    old = old.set_index(['pair','trial']).loc[keys].reset_index()
    for col, val in (('fold', oof['fold']), ('rating_mean', oof['rating_mean'])):
        if not np.allclose(old[col], val, atol=1e-9, rtol=0):
            raise ValueError(f'Behavior OOF mismatch: {col}')
    for col, predicted in (('condition_baseline', oof['condition_zero_mean']),
                           ('condition_plus_behavior', oof['behavior_zero_mean'])):
        if not np.allclose(old[col], predicted, atol=atol, rtol=0):
            deviation = float(np.max(np.abs(old[col]-predicted)))
            raise ValueError(f'Frozen prior baseline differs in {col}; max abs error {deviation}')
    print('PASS: condition and behavior mean predictions reproduce frozen prior OOF.', flush=True)
    return True


def summarise(oof, models, *, draws=2000, out=None, prior_root=None, smoke=False):
    actual = oof[['rating_A','rating_B']].to_numpy(float)
    true_mean = actual.mean(axis=1)
    true_diff = actual[:,0]-actual[:,1]
    gp = oof['pair'].to_numpy(int)
    all_rows = []
    for name in models:
        pr = oof[[f'{name}_A', f'{name}_B']].to_numpy(float)
        pdiff = pr[:,0]-pr[:,1]
        for target, y, predicted in (
            ('A',actual[:,0],pr[:,0]),('B',actual[:,1],pr[:,1]),
            ('pooled',actual.reshape(-1),pr.reshape(-1)),
            ('mean',true_mean,pr.mean(axis=1)),
            ('difference_A_minus_B',true_diff,pdiff)):
            groups = np.repeat(gp,2) if target=='pooled' else gp
            values=continuous_metrics(y,predicted,
                                     signed=(target=='difference_A_minus_B'),
                                     pairs=groups)
            values.update(model=name,target=target,n_pairs=len(np.unique(gp)),
                          n_trials=len(oof), n_predictions=len(y))
            all_rows.append(values)
    summary = pd.DataFrame(all_rows).sort_values(['target','MAE']).reset_index(drop=True)
    pairs_to_compare = [
        ('behavior_zero','condition_zero'),
        ('behavior_mean_eeg_zero','behavior_zero'),
        ('behavior_diff_eeg','behavior_zero'),
        ('behavior_both_eeg','behavior_zero'),
        ('behavior_both_eeg','behavior_mean_eeg_zero'),
        ('behavior_both_eeg','behavior_diff_eeg')]
    if 'previous_behavior_self' in models:
        pairs_to_compare.append(('behavior_both_eeg','previous_behavior_self'))
    paired=[]
    for n1,n2 in pairs_to_compare:
        for target in ('pooled','mean','difference_A_minus_B'):
            if target=='pooled':
                y=actual.reshape(-1); g=np.repeat(gp,2)
                a=oof[[f'{n1}_A',f'{n1}_B']].to_numpy().reshape(-1)
                b=oof[[f'{n2}_A',f'{n2}_B']].to_numpy().reshape(-1)
            elif target=='mean':
                y=true_mean;g=gp
                a=oof[[f'{n1}_A',f'{n1}_B']].to_numpy().mean(axis=1)
                b=oof[[f'{n2}_A',f'{n2}_B']].to_numpy().mean(axis=1)
            else:
                y=true_diff;g=gp
                a=oof[f'{n1}_A'].to_numpy()-oof[f'{n1}_B'].to_numpy()
                b=oof[f'{n2}_A'].to_numpy()-oof[f'{n2}_B'].to_numpy()
            paired.append(dict(model_1=n1, model_2=n2,target=target,
                               **bootstrap_mae(y,a,b,g,draws=draws)))
    comparisons=pd.DataFrame(paired)
    # Separate between-person disagreement diagnostics for interpretability.
    difference_summary=summary.loc[summary.target=='difference_A_minus_B'].copy()
    person_summary=summary.loc[summary.target.isin(('A','B','pooled'))].copy()
    if out is not None:
        out=Path(out);out.mkdir(parents=True, exist_ok=True)
        oof.to_csv(out/'oof_mean_difference_predictions.csv',index=False)
        summary.to_csv(out/'summary.csv',index=False)
        person_summary.to_csv(out/'person_summary.csv',index=False)
        difference_summary.to_csv(out/'difference_summary.csv',index=False)
        comparisons.to_csv(out/'paired_model_comparisons.csv',index=False)
    print('\nDUAL-HEAD PERSON-LEVEL HELD-OUT RESULTS',flush=True)
    print(person_summary[['model','target','MAE','RMSE','R2',
                          'accuracy_within_1_0_percent']].round(4).to_string(index=False),flush=True)
    print('\nSIGNED DIFFERENCE A-B: CRITICAL TEST',flush=True)
    print(difference_summary[['model','MAE','RMSE','R2','pearson_r',
                              'within_pair_centered_r','sd_pred']].round(4).to_string(index=False),flush=True)
    print('\nPAIR BOOTSTRAP COMPARISONS (negative means model_1 better)',flush=True)
    print(comparisons.loc[comparisons.target.isin(('pooled','difference_A_minus_B'))]
          .round(4).to_string(index=False),flush=True)
    if smoke:
        print('\nSMOKE ONLY; ONE OUTER FOLD — do not report as full evaluation.',flush=True)
    return summary,comparisons


def evaluate(frame, xmean, xdiff, *, outer=5, inner=4, max_outer_folds=None,
             out=None, root=None, verify_prior=False, draws=2000,
             behavior_alphas=BEHAVIOR_ALPHAS, behavior_gammas=BEHAVIOR_GAMMAS,
             mean_alphas=MEAN_EEG_ALPHAS, diff_alphas=DIFF_EEG_ALPHAS,
             gammas=EEG_GAMMAS):
    validate_frame(frame)
    n=len(frame)
    if xmean.shape[0]!=n or xdiff.shape[0]!=n or not np.isfinite(xmean).all() or not np.isfinite(xdiff).all():
        raise ValueError('EEG feature matrices must match trials and be finite')
    group=frame.pair.to_numpy(int)
    if len(np.unique(group)) < max(outer,inner+1):
        raise ValueError('Not enough dyads for nested validation')
    if 0. not in gammas:
        raise ValueError('Difference head needs gamma=0 baseline')
    yy=frame[['rating_A','rating_B']].to_numpy(float)
    ym=yy.mean(axis=1); yd=yy[:,0]-yy[:,1]
    c=frame.condition.to_numpy(int)
    xb=frame[['mean_synchronization_performance']].to_numpy(float)
    names=['condition_zero','behavior_zero','behavior_mean_eeg_zero',
           'behavior_diff_eeg','behavior_both_eeg']
    allpred={name: np.full((n,2),np.nan) for name in names}
    headpred={name: np.full(n,np.nan) for name in ('condition_zero_mean','behavior_zero_mean',
                   'mean_head_eeg','difference_head_eeg')}
    fold=np.zeros(n,int)
    chosen=[]
    for fi,(tr,te) in enumerate(GroupKFold(n_splits=outer).split(xb,ym,group),1):
        if max_outer_folds is not None and fi>max_outer_folds:
            break
        if set(group[tr]) & set(group[te]):
            raise AssertionError('Outer dyad leakage')
        bhyper=choose_behavior(xb[tr], ym[tr], c[tr], group[tr], inner=inner,
                               alphas=behavior_alphas,gammas=behavior_gammas)
        mh,dh=choose_heads(xmean[tr],xdiff[tr],xb[tr],ym[tr],yd[tr],c[tr],group[tr],bhyper,
                           inner=inner,mean_alphas=mean_alphas,diff_alphas=diff_alphas,
                           gammas=gammas)
        base=conditional_mean(ym[tr],c[tr],c[te])
        beh,mb,db=predict_heads(xmean[tr],xmean[te],xdiff[tr],xdiff[te],
                              xb[tr],xb[te],ym[tr],yd[tr],c[tr],c[te],bhyper,mh,dh)
        # Compute the following five models independently of TEST labels.
        stage={
            'condition_zero':reconstruct(base,np.zeros(len(te))),
            'behavior_zero':reconstruct(beh,np.zeros(len(te))),
            'behavior_mean_eeg_zero':reconstruct(mb,np.zeros(len(te))),
            'behavior_diff_eeg':reconstruct(beh,db),
            'behavior_both_eeg':reconstruct(mb,db),
        }
        for k,v in stage.items():
            allpred[k][te]=v
        for k,v in [('condition_zero_mean',base),('behavior_zero_mean',beh),
                    ('mean_head_eeg',mb),('difference_head_eeg',db)]:
            headpred[k][te]=v
        fold[te]=fi
        chosen.append(dict(fold=fi,train_pairs=len(set(group[tr])),test_pairs=len(set(group[te])),
                           behavior_alpha=float(bhyper[0]),behavior_gamma=float(bhyper[1]),
                           mean_eeg_alpha=float(mh[0]),mean_eeg_gamma=float(mh[1]),
                           difference_eeg_alpha=float(dh[0]),difference_eeg_gamma=float(dh[1])))
        print(f'Fold {fi}: train={len(set(group[tr]))}, test={len(set(group[te]))} pairs | '
              f'behavior(a={bhyper[0]:g},g={bhyper[1]:g}) '
              f'meanEEG(a={mh[0]:g},g={mh[1]:g}) '
              f'diffEEG(a={dh[0]:g},g={dh[1]:g})',flush=True)
    mask=fold>0
    if not mask.any():
        raise ValueError('No outer test examples')
    if max_outer_folds is None and (not mask.all() or len(np.unique(group[mask]))!=len(np.unique(group))):
        raise AssertionError('Full outer CV did not cover all dyads')
    oof=frame.loc[mask,['pair','trial','condition','rating_A','rating_B','rating_mean',
                         'mean_synchronization_performance']].copy().reset_index(drop=True)
    oof.insert(0,'fold',fold[mask])
    for k,v in headpred.items():
        oof[k]=v[mask]
    for name in names:
        pr=allpred[name][mask]
        if not np.isfinite(pr).all():
            raise AssertionError(f'Incomplete outer predictions: {name}')
        oof[f'{name}_A']=pr[:,0]
        oof[f'{name}_B']=pr[:,1]
        oof[f'{name}_mean']=pr.mean(1)
        oof[f'{name}_difference_A_minus_B']=pr[:,0]-pr[:,1]
    if verify_prior:
        if root is None:
            raise ValueError('Need root for frozen prior output check')
        compare_old_behavior(Path(root),oof,required=True)
    # Read-only retrospective benchmark from previous individually fitted model.
    if root is not None and max_outer_folds is None:
        oldfile=Path(root)/'outputs/modeling/individual_riemannian_v01/oof_individual_predictions.csv'
        if oldfile.is_file():
            old=pd.read_csv(oldfile)
            keys=list(map(tuple,oof[['pair','trial']].to_numpy(int)))
            oldkeys=list(map(tuple,old[['pair','trial']].to_numpy(int)))
            if len(keys)!=len(old) or set(keys)!=set(oldkeys):
                raise ValueError('Previous individual OOF keys mismatch')
            old=old.set_index(['pair','trial']).loc[keys].reset_index()
            if (not np.allclose(old.rating_A,oof.rating_A,atol=1e-9,rtol=0)
                or not np.allclose(old.rating_B,oof.rating_B,atol=1e-9,rtol=0)
                or not np.array_equal(old.fold.to_numpy(int),oof.fold.to_numpy(int))):
                raise ValueError('Previous individual OOF target/fold mismatch')
            if {'behavior_self_A','behavior_self_B'}.issubset(old):
                oof['previous_behavior_self_A']=old['behavior_self_A'].to_numpy(float)
                oof['previous_behavior_self_B']=old['behavior_self_B'].to_numpy(float)
                names.append('previous_behavior_self')
                print('Added frozen prior individual behavior_self benchmark (no refit).',flush=True)
    summ,comparisons=summarise(oof,names,draws=draws,out=out,
                               prior_root=root,smoke=max_outer_folds is not None)
    if out is not None:
        out=Path(out)
        pd.DataFrame(chosen).to_csv(out/'chosen_parameters.csv',index=False)
        (out/'run_info.json').write_text(json.dumps({
            'version':VERSION,'n_trials':len(oof),'n_pairs':int(oof.pair.nunique()),
            'n_individual_ratings':2*len(oof),'smoke_only':max_outer_folds is not None,
            'goal':'Predict individual ratings through invariant mean and oriented A-B difference',
            'mean_features':'logSPD own A+B arithmetic mean and own absolute logSPD difference',
            'difference_features':'signed logSPD A-B, no intercept, no centering',
            'mean_target':'(A+B)/2','difference_target':'A-B',
            'inner_selection':'pair-average mean MAE and signed-difference MAE separately',
            'metrics':'person-level, mean, and signed difference, pair-bootstrap',
            'behavior':'Same-trial synchronization (post-performance, not pre-trial)',
            'warning':'Exploratory model search on same 30 dyads; no independent external test set. '
                      'A lower individual MAE alone is NOT evidence of learned signed difference.'
        },indent=2))
        print(f'\nSaved: {out}',flush=True)
    return summ,comparisons,oof,pd.DataFrame(chosen)


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    mode=ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--smoke',action='store_true')
    mode.add_argument('--evaluate',action='store_true')
    ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    ap.add_argument('--bootstrap-draws',type=int,default=2000)
    args=ap.parse_args(argv)
    root=args.root.expanduser().resolve()
    frame,xmean,xdiff=load_real_data(root)
    out=root/OUTPUT/('smoke' if args.smoke else '')
    if args.smoke:
        evaluate(frame,xmean,xdiff,inner=2,mean_alphas=(1e5,),
                 diff_alphas=(1e5,),gammas=(0.,1.),
                 behavior_alphas=(1.,100.),behavior_gammas=(0.,1.),
                 max_outer_folds=1,draws=100,out=out)
    else:
        evaluate(frame,xmean,xdiff,out=out,root=root,verify_prior=True,
                 draws=args.bootstrap_draws)


if __name__=='__main__':
    main()
