#!/usr/bin/env python3
"""NeuroSync: incremental Riemannian value above same-trial behavioral synchronization.

Outer 5-fold dyad-held-out evaluation; inner dyad-CV for all hyperparameters.
Uses ONLY precomputed, separately QC-approved covariance and behavioral features.
No preprocessing changes, no test-label fitting, no source-file overwrites.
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

import behavior_erp_v01 as beh
import riemannian_v01 as riem
import riemannian_independent_v02 as indep

VERSION = '1.0.0'
OUT = 'outputs/modeling/behavior_riemannian_v01'
# Stronger regularization for high-dimensional SPD tangent-space features.
EEG_ALPHAS = (100., 1000., 10000., 100000., 1000000.)
EEG_GAMMAS = (0., .25, .5, 1.)
VIEWS = ('riem_intra_independent_oas', 'riem_full_joint_oas_v01')
MODEL_NAMES = (
    'condition_baseline',
    'condition_plus_behavior',
    'condition_plus_riem_intra_independent_oas',
    'condition_plus_riem_full_joint_oas_v01',
    'condition_plus_behavior_riem_intra_independent_oas',
    'condition_plus_behavior_riem_full_joint_oas_v01',
)


def make_key_tuples(df: pd.DataFrame):
    if not {'pair','trial'}.issubset(df):
        raise ValueError('Missing pair/trial identifier columns')
    if df[['pair','trial']].isna().any().any() or df[['pair','trial']].duplicated().any():
        raise ValueError('Null or duplicate pair/trial identifiers')
    return list(map(tuple, df[['pair','trial']].to_numpy(int)))


def align_behavior_to_riemannian(beh_frame: pd.DataFrame, riem_frame: pd.DataFrame) -> pd.DataFrame:
    """Exact one-to-one trial join. Never silently drop a trial or relabel it."""
    a = make_key_tuples(beh_frame)
    b = make_key_tuples(riem_frame)
    if set(a) != set(b):
        raise ValueError(f'Behavior/Riemannian trial mismatch: behavior_only={sorted(set(a)-set(b))[:8]}, '
                         f'riemann_only={sorted(set(b)-set(a))[:8]}')
    aligned = beh_frame.set_index(['pair','trial']).loc[b].reset_index()
    for name in ('rating_mean', 'condition'):
        if not np.allclose(aligned[name].to_numpy(float), riem_frame[name].to_numpy(float),
                           atol=1e-10, rtol=0):
            raise ValueError(f'Behavior/Riemannian disagreement in {name}')
    if len(aligned) != len(riem_frame):
        raise AssertionError('Unexpected row loss')
    return aligned


def load_behavior_for_canonical(root: Path, canonical: pd.DataFrame) -> pd.DataFrame:
    """Read-only join of saved behavior features onto QC-approved Riemannian trials."""
    feature_frames=[]
    for pair in riem.DEFAULT_PAIRS:
        path=root/'outputs/modeling/behavior_erp_v01'/f'sub-{pair:02d}'/'features.csv'
        if not path.is_file():
            raise FileNotFoundError(f'Run behavior_erp_v01.py --all first: {path}')
        f=pd.read_csv(path)
        if not {'pair','trial','mean_synchronization_performance'}.issubset(f):
            raise ValueError(f'Missing behavioral synchronization columns: {path}')
        if set(f.pair.astype(int))!={pair}:
            raise ValueError(f'Feature file assigned to wrong pair: {path}')
        feature_frames.append(f[['pair','trial','mean_synchronization_performance']])
    features=pd.concat(feature_frames,ignore_index=True)
    actual=set(make_key_tuples(features))
    expected=set(make_key_tuples(canonical))
    missing=expected-actual
    extra=actual-expected
    if missing:
        raise ValueError(f'Missing behavior feature for QC-approved trials: {sorted(missing)[:8]}')
    if extra - beh.KNOWN_CONNECTIVITY_QC_EXCLUSIONS:
        raise ValueError(f'Unexpected feature-only trials: '
                         f'{sorted(extra-beh.KNOWN_CONNECTIVITY_QC_EXCLUSIONS)[:8]}')
    if extra:
        print(f'Ignoring documented QC-excluded extra behavior trials: {sorted(extra)}',flush=True)
    ordered=canonical[['pair','trial','condition','rating_mean']].merge(
        features,on=['pair','trial'],how='left',validate='one_to_one',indicator=True)
    if not ordered._merge.eq('both').all() or len(ordered)!=len(canonical):
        raise AssertionError('Behavior-to-canonical trial join incomplete')
    ordered=ordered.drop(columns='_merge')
    if make_key_tuples(ordered)!=make_key_tuples(canonical):
        raise AssertionError('Behavior join changed canonical trial order')
    if np.isfinite(ordered.mean_synchronization_performance.to_numpy(float)).mean()<.95:
        raise ValueError('Unexpectedly sparse behavior feature')
    return ordered


def load_real_data(root: Path):
    """Read ONLY existing 1198-trial QC-approved covariance and behavioral files."""
    full_cov, canonical, channels=riem.load_all_covariances(root)
    ordered=load_behavior_for_canonical(root,canonical)
    independent_cov=indep.load_independent(root,canonical,channels)
    print('Encoding independent Intra A+B Log-Euclidean geometry...',flush=True)
    x_intra=indep.encode_independent(independent_cov)
    print('Encoding 54-channel Full Log-Euclidean geometry...',flush=True)
    x_full=riem.build_views(full_cov,channels,('channel_full',))[0]['channel_full']
    x_behavior=ordered[['mean_synchronization_performance']].to_numpy(float)
    designs=dict(zip(VIEWS,(x_intra,x_full)))
    if not np.isfinite(x_intra).all() or not np.isfinite(x_full).all():
        raise ValueError('Nonfinite SPD features')
    print(f'Loaded {len(ordered)} trials from {ordered.pair.nunique()} pairs; '
          f'features={{"behavior":1,"intra":{x_intra.shape[1]},"full":{x_full.shape[1]}}}',flush=True)
    return ordered,x_behavior,designs


def fit_behavior(xtr, ytr, ctr, xother, cother, alpha, gamma):
    """Identical training-only behavior residual model as behavior_erp_v01.py."""
    ctrain = beh.condition_pred(ytr, ctr, ctr)
    cother_pred = beh.condition_pred(ytr, ctr, cother)
    model = make_pipeline(SimpleImputer(strategy='median', add_indicator=False),
                          StandardScaler(), Ridge(alpha=float(alpha)))
    model.fit(xtr, ytr - ctrain)
    pred_tr = np.clip(ctrain + gamma*model.predict(xtr), 1., 7.)
    pred_other = np.clip(cother_pred + gamma*model.predict(xother), 1., 7.)
    return pred_tr, pred_other


def eeg_fit_predict(xtr, residual_ytr, xother, alpha):
    """Fit EEG correction with per-training-fold Log-Euclidean reference and scaling.

    The pointwise log-SPD vectors are precomputed without labels; the tangent
    reference is derived only from the designated training dyads, never test.
    """
    xtr = np.asarray(xtr, dtype=float)
    xother = np.asarray(xother, dtype=float)
    if xtr.ndim != 2 or xtr.shape[1] != xother.shape[1]:
        raise ValueError('EEG feature dimensions do not agree')
    if not np.isfinite(xtr).all() or not np.isfinite(xother).all():
        raise ValueError('Non-finite EEG design')
    ref = xtr.mean(axis=0)
    model = make_pipeline(StandardScaler(),
                          Ridge(alpha=float(alpha), solver='lsqr', tol=1e-6))
    model.fit(xtr-ref, residual_ytr)
    return model.predict(xother-ref)


def choose_eeg_increment(xb, xg, y, cond, pairs, behavior_hyper,
                         *, inner=4, alphas=EEG_ALPHAS, gammas=EEG_GAMMAS):
    """Select extra-EEG correction ONLY from outer-training dyads.

    Each validation fold's condition + behavior prediction is fitted afresh on
    that fold's training dyads; EEG targets are train-only behavior residuals.
    The outer-training-selected behavior hyperparameters are held fixed here.
    """
    if len(set(pairs)) < inner:
        raise ValueError('Not enough inner pairs')
    if 0. not in gammas:
        raise ValueError('Need gamma=0 safe no-EEG option')
    candidates = {(a,g): np.full(len(y), np.nan) for a in alphas for g in gammas}
    b_alpha, b_gamma = behavior_hyper
    for tr, val in GroupKFold(n_splits=inner).split(xb,y,pairs):
        if set(pairs[tr]) & set(pairs[val]):
            raise AssertionError('Inner group overlap')
        behavior_train, behavior_val = fit_behavior(
            xb[tr], y[tr], cond[tr], xb[val], cond[val], b_alpha, b_gamma)
        residual_target = y[tr] - behavior_train
        for a in alphas:
            adjustment = eeg_fit_predict(xg[tr], residual_target, xg[val], a)
            for gamma in gammas:
                candidates[a,gamma][val] = np.clip(behavior_val + gamma*adjustment, 1., 7.)
    unique = np.unique(pairs)
    def pair_mae(pred):
        if not np.isfinite(pred).all():
            raise AssertionError('Missing inner fold prediction')
        return float(np.mean([np.abs(y[pairs==pid] - pred[pairs==pid]).mean() for pid in unique]))
    # Prefer no EEG correction when predictive errors tie.
    return min(candidates, key=lambda k: (pair_mae(candidates[k]), k[1], -k[0]))


def increment_predict(xb_tr, xg_tr, ytr, ctr, xb_te, xg_te, cte,
                      behavior_hyper, eeg_hyper):
    btrain, btest = fit_behavior(xb_tr,ytr,ctr,xb_te,cte,*behavior_hyper)
    alpha, gamma = eeg_hyper
    if gamma == 0.:
        return btest.copy()
    correction = eeg_fit_predict(xg_tr, ytr-btrain, xg_te, alpha)
    return np.clip(btest + gamma*correction, 1., 7.)


def paired_bootstrap(y, p1, p2, pairs, *, draws=2000, seed=2026):
    """Pair-average MAE(model1) minus MAE(model2). Negative favors model1."""
    uniq = np.unique(pairs)
    diff = np.array([np.mean(np.abs(y[pairs==pid]-p1[pairs==pid])) -
                     np.mean(np.abs(y[pairs==pid]-p2[pairs==pid])) for pid in uniq])
    rng = np.random.default_rng(seed)
    sampled = diff[rng.integers(0,len(diff),size=(draws,len(diff)))].mean(axis=1)
    return (float(diff.mean()),float(np.quantile(sampled,.025)),
            float(np.quantile(sampled,.975)),int(np.sum(diff<0)))


def compare_previous(frame, oof, root: Path, *, atol=1e-5):
    """Detect accidental target/behavior changes using previously saved test predictions."""
    comparisons = [
        ('behavior_erp_v01', ('condition_baseline','condition_plus_behavior')),
        ('riemannian_independent_v02',
         ('condition_baseline','condition_plus_riem_intra_independent_oas',
          'condition_plus_riem_full_joint_oas_v01')),
    ]
    for folder, cols in comparisons:
        file = root / 'outputs/modeling' / folder / 'oof_predictions.csv'
        if not file.is_file():
            raise FileNotFoundError(f'Missing previous OOF predictions for reference: {file}')
        old = pd.read_csv(file)
        if set(make_key_tuples(old)) != set(make_key_tuples(oof)):
            raise ValueError(f'Previous {folder} used different trial cohort')
        aligned = old.set_index(['pair','trial']).loc[make_key_tuples(oof)].reset_index()
        if 'fold' in aligned and not np.array_equal(aligned.fold.to_numpy(int),oof.fold.to_numpy(int)):
            raise ValueError(f'Previous {folder} GroupKFold order differs')
        if not np.allclose(aligned.rating_mean, oof.rating_mean, atol=1e-8, rtol=0):
            raise ValueError(f'Previous {folder} labels changed')
        for col in cols:
            if col in ('condition_baseline','condition_plus_behavior'):
                # Recomputed from scratch, should be numerically identical.
                if not np.allclose(aligned[col], oof[col], atol=atol, rtol=0):
                    maximum = np.max(np.abs(aligned[col]-oof[col]))
                    raise ValueError(f'Reproduced {folder}/{col} does not match previous OOF '
                                     f'(max abs diff={maximum:.6g})')
            else:
                # Previous Riemannian model predictions: trained without access
                # to any outer test labels, reused only for paired comparison.
                oof[col] = aligned[col].to_numpy(float)
    print('PASS: canonical cohort, folds and behavior/condition OOF predictions '
          'match prior runs.', flush=True)
    return oof


def run_cv(frame: pd.DataFrame, behavior: np.ndarray, geom: dict,
           *, outer=5, inner=4, alphas_b=beh.ALPHAS, gammas_b=beh.GAMMAS,
           alphas_e=EEG_ALPHAS, gammas_e=EEG_GAMMAS, draws=2000,
           max_outer_folds=None, compare_root: Path | None=None,
           save_dir: Path | None=None):
    if set(geom) != set(VIEWS):
        raise ValueError(f'Expected EEG views {VIEWS}')
    keys = make_key_tuples(frame)
    if any(not np.isfinite(frame[c]).all() for c in ('rating_mean','condition')):
        raise ValueError('Target/condition has NaN')
    if (not frame.rating_mean.between(1,7).all() or not frame.condition.isin([0,1]).all()
            or len(keys)!=len(behavior)):
        raise ValueError('Invalid cohort or behavior feature length')
    y=frame.rating_mean.to_numpy(float)
    c=frame.condition.to_numpy(int)
    p=frame.pair.to_numpy(int)
    behavior=np.asarray(behavior, dtype=float)
    if behavior.shape!=(len(y),1) or np.isinf(behavior).any():
        raise ValueError('Expected one finite-or-missing behavior feature')
    for v,x in geom.items():
        if x.shape[0]!=len(y) or not np.isfinite(x).all():
            raise ValueError(f'EEG view {v}: invalid shape/values')
    if len(np.unique(p)) < max(outer,inner+1):
        raise ValueError('Not enough independent pairs')
    oof=frame[['pair','trial','condition','rating_mean']].copy()
    oof.insert(2,'fold',np.full(len(y),-1,dtype=int))
    for name in MODEL_NAMES:
        oof[name]=np.nan
    params=[]
    splits=list(GroupKFold(n_splits=outer).split(behavior,y,p))
    if max_outer_folds is not None:
        splits=splits[:max_outer_folds]
    for fi,(tr,te) in enumerate(splits,1):
        if set(p[tr]) & set(p[te]):
            raise AssertionError('OUTER TRAIN/TEST PAIR LEAKAGE')
        # Original behavior baseline selection function: same splits, loss and hyper grid.
        ab, gb=beh.choose_inner(behavior[tr],y[tr],c[tr],p[tr],inner,
                                alphas=alphas_b,gammas=gammas_b)
        _, behavior_test = fit_behavior(behavior[tr],y[tr],c[tr],behavior[te],c[te],ab,gb)
        cond_test=beh.condition_pred(y[tr],c[tr],c[te])
        oof.loc[te,'fold']=fi
        oof.loc[te,'condition_baseline']=cond_test
        oof.loc[te,'condition_plus_behavior']=behavior_test
        selected=[]
        for view,x in geom.items():
            a,g=choose_eeg_increment(behavior[tr],x[tr],y[tr],c[tr],p[tr],(ab,gb),
                                     inner=inner,alphas=alphas_e,gammas=gammas_e)
            combined=increment_predict(behavior[tr],x[tr],y[tr],c[tr],
                                       behavior[te],x[te],c[te],(ab,gb),(a,g))
            model='condition_plus_behavior_'+view
            oof.loc[te,model]=combined
            params.append({'fold':fi,'view':view,'behavior_alpha':ab,'behavior_gamma':gb,
                           'EEG_alpha':a,'EEG_gamma':g,'train_pairs':len(set(p[tr])),
                           'test_pairs':len(set(p[te]))})
            selected.append(f'{view}:EEG_alpha={a:g}, EEG_gamma={g:g}')
        print(f'Fold {fi}: train={len(set(p[tr]))}, test={len(set(p[te]))} pairs | '
              f'behavior:a={ab:g},g={gb:g} | '+ ' ; '.join(selected),flush=True)
    idx=oof.fold.to_numpy(int)>0
    if not idx.any() or oof.loc[idx,['condition_baseline','condition_plus_behavior']+
            ['condition_plus_behavior_'+v for v in VIEWS]].isna().any().any():
        raise AssertionError('Missing held-out predictions')
    # Reference Riemannian v0.2 outputs were already out-of-fold; explicit match
    # to same 1198 trial ids and GroupKFold assignment prevents mixing cohorts.
    if compare_root is not None and max_outer_folds is None:
        oof=compare_previous(frame,oof,compare_root)
    elif max_outer_folds is not None:
        oof=oof.loc[idx].reset_index(drop=True)
    else:
        raise ValueError('Full evaluation requires --root to compare previous OOF Riemannian baselines')
    if max_outer_folds is None and oof[list(MODEL_NAMES)].isna().any().any():
        raise AssertionError('Prior Riemannian predictions absent')
    names = MODEL_NAMES if max_outer_folds is None else (
        'condition_baseline','condition_plus_behavior',
        'condition_plus_behavior_riem_intra_independent_oas',
        'condition_plus_behavior_riem_full_joint_oas_v01')
    yy=oof.rating_mean.to_numpy(float)
    pp=oof.pair.to_numpy(int)
    metric_rows=[]
    for name in names:
        pred=oof[name].to_numpy(float)
        if not np.isfinite(pred).all():
            raise ValueError(f'Nonfinite predictions for {name}')
        delta,lo,hi,win=paired_bootstrap(yy,pred,oof.condition_baseline.to_numpy(float),pp,draws=draws)
        metric_rows.append({'model':name,'n_trials':len(yy),'n_pairs':len(set(pp)),
            'MAE':float(mean_absolute_error(yy,pred)),
            'RMSE':float(np.sqrt(mean_squared_error(yy,pred))),
            'R2':float(r2_score(yy,pred)),
            'accuracy_within_0_5_percent':float(100*np.mean(np.abs(yy-pred)<=.5)),
            'accuracy_within_1_0_percent':float(100*np.mean(np.abs(yy-pred)<=1.)),
            'pair_avg_delta_MAE_vs_condition':delta,'CI95_low':lo,'CI95_high':hi,
            'n_pairs_better':win})
    summary=pd.DataFrame(metric_rows).sort_values('MAE').reset_index(drop=True)
    paired=[]
    for name1,name2 in [
      ('condition_plus_behavior','condition_baseline'),
      ('condition_plus_behavior_riem_intra_independent_oas','condition_plus_behavior'),
      ('condition_plus_behavior_riem_full_joint_oas_v01','condition_plus_behavior'),
      ('condition_plus_behavior_riem_full_joint_oas_v01','condition_plus_behavior_riem_intra_independent_oas'),
    ]:
        a=oof[name1].to_numpy(float); b=oof[name2].to_numpy(float)
        d,lo,hi,better=paired_bootstrap(yy,a,b,pp,draws=draws)
        paired.append({'model_1':name1,'model_2':name2,
                       'pair_avg_MAE_1_minus_2':d,'CI95_low':lo,'CI95_high':hi,
                       'n_pairs_model1_better':better})
    paired=pd.DataFrame(paired)
    pair_rows=[]
    for pid,small in oof.groupby('pair'):
        row={'pair':int(pid),'fold':int(small.fold.iloc[0]),'n_trials':len(small)}
        for name in names:
            row[f'{name}_MAE']=float(np.abs(small[name].to_numpy()-small.rating_mean.to_numpy()).mean())
        pair_rows.append(row)
    pair_summary=pd.DataFrame(pair_rows)
    chosen=pd.DataFrame(params)
    if save_dir is not None:
        save_dir.mkdir(parents=True,exist_ok=True)
        oof.to_csv(save_dir/'oof_predictions.csv',index=False)
        summary.to_csv(save_dir/'summary.csv',index=False)
        paired.to_csv(save_dir/'paired_model_comparisons.csv',index=False)
        chosen.to_csv(save_dir/'chosen_parameters.csv',index=False)
        pair_summary.to_csv(save_dir/'pair_errors.csv',index=False)
        info={'version':VERSION,'n_trials':len(yy),'n_pairs':int(len(np.unique(pp))),
          'cohort':'Canonical QC-approved (30 pairs, 1198 trials on real data)',
          'out_of_fold':True,'smoke_only':max_outer_folds is not None,
          'outer_folds':outer,'inner_folds':inner,
          'condition':'Per-condition label average learned on training dyads ONLY',
          'behavior':'MeanSynchronizationPerformance from same behavioral trial; available post-task',
          'behavior_fit':'Same train-only impute/standardize/Ridge and hyper selection as Behavior+ERP v0.1.1',
          'EEG_features':{k:int(v.shape[1]) for k,v in geom.items()},
          'geometry':'Band-wise OAS SPD log-Euclidean; train-only reference before feature scaling',
          'incremental_model':'Behavior OOF-tuned Ridge baseline + EEG Ridge correction to its TRAIN residuals; gamma=0 includes unmodified behavior',
          'inner_selection':'Independent EEG alpha/gamma via train-dyad GroupKFold; no test labels ever used to fit or choose parameters',
          'previous_model_benchmarks':'riemannian_independent_v02 held-out predictions; validated matching pair/trial/fold/label before comparison',
          'warnings':[
             'Exploratory: same 30 dyads repeatedly studied; bootstrap CIs do not account for researcher model search.',
             'Full vs independent intra also differs in OAS shrinkage; its difference alone does not isolate inter-brain interaction.',
             'Behavior is recorded during the scored trial; not a pre-trial predictor.',
             'R2 and MAE are different criteria; gamma was chosen using pair-average MAE.',
          ]}
        (save_dir/'evaluation_info.json').write_text(json.dumps(info,indent=2))
    print('\nBEHAVIOR + RIEMANNIAN INCREMENTAL HELD-OUT TEST RESULTS:',flush=True)
    print(summary.round(5).to_string(index=False),flush=True)
    print('\nPAIRED INCREMENTAL COMPARISONS (negative = model 1 better):',flush=True)
    print(paired.round(5).to_string(index=False),flush=True)
    if save_dir is not None:
        print(f'\nSaved: {save_dir}',flush=True)
    if max_outer_folds is not None:
        print('SMOKE ONLY: one held-out fold; not a reportable evaluation.',flush=True)
    return summary,oof,paired,chosen


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    mutually=ap.add_mutually_exclusive_group(required=True)
    mutually.add_argument('--evaluate',action='store_true')
    mutually.add_argument('--smoke',action='store_true')
    ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    ap.add_argument('--bootstrap-draws',type=int,default=2000)
    args=ap.parse_args(argv)
    root=args.root.expanduser().resolve()
    df,xb,xg=load_real_data(root)
    out=(root/OUT/'smoke') if args.smoke else (root/OUT)
    if args.smoke:
        run_cv(df,xb,xg,outer=5,inner=2,alphas_b=(1.,100.),
               alphas_e=(1000.,100000.),gammas_e=(0.,1.),draws=100,
               max_outer_folds=1,save_dir=out)
    else:
        run_cv(df,xb,xg,draws=args.bootstrap_draws,compare_root=root,save_dir=out)


if __name__=='__main__':
    main()
