#!/usr/bin/env python3
"""NeuroSync v0.2: *direct* per-person rating prediction from frozen CBraMod.

A trial contributes TWO person-level rows: [EEG_A -> rating_A, EEG_B -> rating_B].
The same shared model sees both persons, with condition and observed behavior
repeated for the two persons. A/B are always in the same train or test dyad.

Uses EXISTING 200-D embeddings from cbramod_frozen_v01.py; never modifies them.
This is a Phase-2 individual-target experiment, NOT a mean/difference-head model.
"""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import cbramod_frozen_v01 as frozen
import individual_riemannian_v01 as individual

VERSION = '0.2.0'
OUTPUT_RELATIVE = Path('outputs/modeling/cbramod_individual_v02')
VIEWS = ('self', 'self_partner')
# Fixed analysis grid; alpha/gamma selected on inner training pairs only.
EEG_ALPHAS = (10., 100., 1000., 10000., 100000.)
GAMMAS = (0., 0.5, 1.)


def make_person_views(a: np.ndarray, b: np.ndarray, *, views=('self',)) -> dict[str, np.ndarray]:
    """Rows are [A_trial0, B_trial0, A_trial1, B_trial1, ...].

    Self is directly the person's own CBraMod embedding; no mean/diff pooling.
    Self+partner is an optional descriptive ablation, NOT part of primary test.
    The same coefficient vector is applied to A and B, enforcing person-swap
    equivariance (swapping A/B embeddings swaps outputs, not their values).
    """
    a, b = np.asarray(a), np.asarray(b)
    if a.ndim != 2 or a.shape[1] != 200 or b.shape != a.shape or len(a) < 1:
        raise ValueError(f'Expected aligned [N,200] embeddings for A and B; got {a.shape}, {b.shape}')
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('NaN/Inf in person embeddings')
    if not views or len(set(views)) != len(views) or any(v not in VIEWS for v in views):
        raise ValueError(f'Views must be unique and in {VIEWS}: {views}')
    own = np.stack([a,b],axis=1).reshape(-1,200)
    partner = np.stack([b,a],axis=1).reshape(-1,200)
    out = {}
    if 'self' in views:
        out['self'] = own.copy()
    if 'self_partner' in views:
        out['self_partner'] = np.concatenate([own,partner],axis=1)
    return out


def validate_canonical_frame(frame: pd.DataFrame, *, real_cohort=False):
    required = {'pair', 'trial', 'rating_A', 'rating_B', 'rating_mean',
                'condition', 'mean_synchronization_performance'}
    if not required.issubset(frame):
        raise ValueError(f'Missing canonical columns {required-set(frame)}')
    if frame[['pair','trial']].isna().any().any() or frame[['pair','trial']].duplicated().any():
        raise ValueError('Missing or duplicated pair/trial keys')
    if not frame.condition.isin((0,1)).all():
        raise ValueError('Invalid condition values')
    ratings = frame[['rating_A','rating_B','rating_mean']].to_numpy(float)
    if not np.isfinite(ratings).all() or not (np.all(ratings >= 1) and np.all(ratings <= 7)):
        raise ValueError('Invalid individual/mean ratings')
    if not np.allclose(ratings[:,2], ratings[:,:2].mean(axis=1),atol=1e-8,rtol=0):
        raise ValueError('Canonical rating_mean mismatch with A/B')
    if not np.isfinite(frame.mean_synchronization_performance.to_numpy(float)).all():
        raise ValueError('Non-finite behavioral synchronization feature')
    if real_cohort:
        if len(frame)!=1198 or set(frame.pair.astype(int))!=set(frozen.PAIRS):
            raise ValueError('Expected exactly 1198 canonical trials from 30 pairs')
        if not (frame.groupby('pair').size().isin((39,40))).all():
            raise ValueError('Unexpected number of QC trials in pair')
    return True


def align_prior(frame: pd.DataFrame, new_oof: pd.DataFrame, prior: pd.DataFrame):
    """Match *only for audit and comparison*; historic OOF never used in fitting.

    Fatal if cohort, labels, folds, condition-only or behavior-only predictions differ.
    """
    new_keys = list(map(tuple,new_oof[['pair','trial']].to_numpy(int)))
    old_keys = list(map(tuple,prior[['pair','trial']].to_numpy(int)))
    if len(old_keys)!=len(set(old_keys)) or set(new_keys)!=set(old_keys):
        raise ValueError('Historic Riemannian OOF pair/trial keys differ from CBraMod OOF')
    old = prior.set_index(['pair','trial']).loc[new_keys].reset_index()
    if not np.array_equal(new_oof.fold.to_numpy(int),old.fold.to_numpy(int)):
        raise ValueError('Historic Riemannian OOF fold IDs do not match')
    for key in ('rating_A','rating_B','rating_mean','condition'):
        if key not in old:
            raise ValueError(f'Historic file missing {key}')
        if not np.allclose(new_oof[key].to_numpy(float),old[key].to_numpy(float),atol=1e-8,rtol=0):
            raise ValueError(f'Historic OOF target/condition differs: {key}')
    for target in ('A','B'):
        for name in ('condition_only','condition_behavior'):
            column=f'{name}_{target}'
            if column not in old or column not in new_oof:
                raise ValueError(f'Historic baseline missing {column}')
            error = np.max(np.abs(new_oof[column].to_numpy(float) - old[column].to_numpy(float)))
            if error > 2e-6:
                raise ValueError(f'Historic individual {column} baseline does not match; max err={error:.3g}')
        if f'behavior_self_{target}' not in old:
            raise ValueError(f'Historic Riemannian OOF lacks behavior_self_{target}')
        values=old[f'behavior_self_{target}'].to_numpy(float)
        if not np.isfinite(values).all() or (values<1-1e-8).any() or (values>7+1e-8).any():
            raise ValueError('Historic Riemannian predictions invalid')
    return old


def _metrics(y: np.ndarray, predictions: np.ndarray) -> dict:
    return individual.metrics(np.asarray(y,dtype=float),np.asarray(predictions,dtype=float))


def _rows_for_model(oof: pd.DataFrame, name: str) -> list[dict]:
    a=oof.rating_A.to_numpy(float)
    b=oof.rating_B.to_numpy(float)
    pa=oof[name+'_A'].to_numpy(float)
    pb=oof[name+'_B'].to_numpy(float)
    subjects={'A':(a,pa),'B':(b,pb),
              'pooled':(np.stack((a,b),axis=1).reshape(-1),np.stack((pa,pb),axis=1).reshape(-1)),
              'mean':((a+b)/2,(pa+pb)/2),
              'difference_A_minus_B':(a-b,pa-pb)}
    return [dict(model=name,target=target,n_trials=len(oof),n_pairs=int(oof.pair.nunique()),
                 n_predictions=len(y),**_metrics(y,p)) for target,(y,p) in subjects.items()]


def _pair_compare(oof: pd.DataFrame, name1: str, name2: str, *, target='pooled', draws=2000):
    a=oof.rating_A.to_numpy(float)
    b=oof.rating_B.to_numpy(float)
    if target=='pooled':
        y=np.stack([a,b],axis=1).reshape(-1)
        p1=oof[[name1+'_A',name1+'_B']].to_numpy(float).reshape(-1)
        p2=oof[[name2+'_A',name2+'_B']].to_numpy(float).reshape(-1)
        groups=np.repeat(oof.pair.to_numpy(int),2)
    elif target in ('A','B'):
        y=oof['rating_'+target].to_numpy(float)
        p1=oof[name1+'_'+target].to_numpy(float)
        p2=oof[name2+'_'+target].to_numpy(float)
        groups=oof.pair.to_numpy(int)
    elif target=='difference_A_minus_B':
        y=a-b
        p1=(oof[name1+'_A']-oof[name1+'_B']).to_numpy(float)
        p2=(oof[name2+'_A']-oof[name2+'_B']).to_numpy(float)
        groups=oof.pair.to_numpy(int)
    else: raise ValueError(f'Unexpected comparison target: {target}')
    delta,lo,hi,win=individual.bootstrap_comparison(y,p1,p2,groups,draws=draws)
    return dict(model_1=name1,model_2=name2,target=target,
                pair_avg_MAE_1_minus_2=delta,CI95_low=lo,CI95_high=hi,
                n_pairs_model1_better=win,n_pairs=len(set(groups)))


def evaluate(frame: pd.DataFrame, a: np.ndarray, b: np.ndarray, *, views=('self',),
             outer=5, inner=4, smoke=False, save_dir=None,
             prior_path=None, require_prior=True,
             alphas_e=EEG_ALPHAS, gammas=GAMMAS, alphas_b=individual.BEHAVIOR_ALPHAS,
             draws=2000):
    """Run direct per-person Ridge using established nested person-level pipeline.

    Predictions are generated without reading any historical labels/predictions.
    Prior OOF is loaded only afterward to assert exact baselines and compare.
    """
    validate_canonical_frame(frame)
    designs=make_person_views(a,b,views=views)
    if len(frame)!=len(a):
        raise ValueError('Mismatched person embeddings / trial rows')
    # Original individual Riemannian v01 does all scaling/training hyperselection
    # ONLY in train/inner group folds and yields OOF predictions for A and B.
    # Run in a temporary output folder so hyperparameters remain auditable;
    # only publish results after historical OOF validation has passed.
    with tempfile.TemporaryDirectory(prefix='neurosync_cbramod_person_') as temp:
        summ,oof,paired=individual.run_cv(frame,designs,outer=outer,inner=inner,
                      alphas_b=alphas_b,alphas_e=alphas_e,gammas=gammas,
                      draws=draws,max_outer_folds=1 if smoke else None,
                      save_dir=Path(temp))
        chosen=pd.read_csv(Path(temp)/'chosen_parameters.csv')
    if not (oof.groupby('pair').fold.nunique()==1).all():
        raise AssertionError('Person-level outer-fold pair separation failed')
    old=None
    if not smoke and require_prior:
        if prior_path is None or not Path(prior_path).is_file():
            raise FileNotFoundError(f'Missing historic individual OOF: {prior_path}')
        old=align_prior(frame,oof,pd.read_csv(prior_path))
        for target in ('A','B'):
            oof[f'prior_riemannian_behavior_self_{target}']=old[f'behavior_self_{target}'].to_numpy(float)
        oof['prior_riemannian_behavior_self_mean']=(oof.prior_riemannian_behavior_self_A+
                                                       oof.prior_riemannian_behavior_self_B)/2
        oof['prior_riemannian_behavior_self_difference_A_minus_B']=(
            oof.prior_riemannian_behavior_self_A-oof.prior_riemannian_behavior_self_B)
        summ=pd.concat([summ,pd.DataFrame(_rows_for_model(oof,'prior_riemannian_behavior_self'))],ignore_index=True)
        print('PASS: historical person-level OOF labels, folds and baselines match.',flush=True)
    additional=[]
    if 'self' in views:
        for first,second in [('behavior_self','condition_behavior'),
                             ('condition_self','condition_only')]:
            for target in ('pooled','A','B','difference_A_minus_B'):
                additional.append(_pair_compare(oof,first,second,target=target,draws=draws))
    if old is not None:
        for view in views:
            for target in ('pooled','A','B','difference_A_minus_B'):
                additional.append(_pair_compare(oof,'behavior_'+view,
                    'prior_riemannian_behavior_self',target=target,draws=draws))
    if additional:
        paired=pd.concat([paired,pd.DataFrame(additional)],ignore_index=True)
        # Deduplicate contrasts already returned by shared pipeline.
        paired=paired.drop_duplicates(['model_1','model_2','target'],keep='last').reset_index(drop=True)
    if save_dir is not None:
        output=Path(save_dir)
        output.mkdir(parents=True,exist_ok=True)
        oof.to_csv(output/'oof_individual_predictions.csv',index=False)
        summ.to_csv(output/'summary.csv',index=False)
        paired.to_csv(output/'paired_model_comparisons.csv',index=False)
        chosen.to_csv(output/'chosen_parameters.csv',index=False)
        (output/'run_info.json').write_text(json.dumps({
            'version':VERSION,'n_pairs':int(oof.pair.nunique()),'n_trials':len(oof),
            'n_individual_targets':2*len(oof),'views':list(views),'outer_folds':outer,
            'inner_folds':inner,'smoke_only':bool(smoke),
            'encoder':'frozen, strict-checkpoint CBraMod; existing validated 200D person embeddings',
            'primary_model':'shared direct per-person self embedding -> corresponding personal rating',
            'behavior':'same-trial synchronization; not forward prediction',
            'validation':'outer and inner GroupKFold by DYAD; scaler/fit train only',
            'historical_audit':bool(old is not None),
            'interpretation':'Exploratory repeated analyses on same 30 dyads; not independent validation.',
        },indent=2))
    print('\nCBRAMOD DIRECT INDIVIDUAL RATINGS — HELD-OUT RESULTS (lower MAE better)',flush=True)
    print(summ.loc[summ.target.isin(('A','B','pooled')),
        ['model','target','MAE','RMSE','R2','accuracy_within_1_0_percent']].round(4).to_string(index=False),flush=True)
    if 'self' in views:
        print('\nPRIMARY DIRECT INCREMENTAL CONTRASTS (negative = model 1 better)',flush=True)
        mask=paired.model_1.eq('behavior_self') & paired.model_2.isin(('condition_behavior','prior_riemannian_behavior_self'))
        print(paired.loc[mask, ['model_1','model_2','target','pair_avg_MAE_1_minus_2',
                                'CI95_low','CI95_high','n_pairs_model1_better']].round(4).to_string(index=False),flush=True)
    if save_dir: print('\nSaved:',save_dir,flush=True)
    if smoke: print('SMOKE ONLY: one held-out fold, NOT the full evaluation.',flush=True)
    return summ,paired,oof


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    flag=parser.add_mutually_exclusive_group(required=True)
    flag.add_argument('--smoke',action='store_true')
    flag.add_argument('--evaluate',action='store_true')
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--views',nargs='+',choices=VIEWS,default=['self'])
    parser.add_argument('--bootstrap-draws',type=int,default=2000)
    args=parser.parse_args(argv)
    root=args.root.expanduser().resolve()
    frame,ea,eb,digest=frozen.align_to_canonical(root)
    validate_canonical_frame(frame,real_cohort=True)
    print(f'Loaded {len(frame)} canonical trials and {frame.pair.nunique()} dyads; '
          f'person embeddings={ea.shape},{eb.shape}; checkpoint={digest[:16]}...',flush=True)
    out=root/OUTPUT_RELATIVE/('smoke' if args.smoke else '')
    evaluate(frame,ea,eb,views=tuple(args.views),smoke=args.smoke,
             save_dir=out,prior_path=root/'outputs/modeling/individual_riemannian_v01/oof_individual_predictions.csv',
             draws=100 if args.smoke else args.bootstrap_draws,
             inner=2 if args.smoke else 4,
             alphas_e=(100.,10000.) if args.smoke else EEG_ALPHAS,
             alphas_b=(1.,100.) if args.smoke else individual.BEHAVIOR_ALPHAS,
             gammas=(0.,1.) if args.smoke else GAMMAS)


if __name__=='__main__':
    main()
