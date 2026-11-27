#!/usr/bin/env python3
"""Post-hoc held-out analysis: whether Phase-2 models predict A-B disagreement.

READ-ONLY inputs: individual_riemannian_v01/oof_individual_predictions.csv.
No refitting, resplitting, or looking at test labels to choose a model.
Plots/metrics are descriptive and exploratory, not independent validation.
"""
from __future__ import annotations
import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

VERSION = '1.0.0'
INPUT = 'outputs/modeling/individual_riemannian_v01/oof_individual_predictions.csv'
OUT = 'outputs/modeling/individual_disagreement_v01'
PREFERRED = ('condition_only', 'condition_behavior', 'condition_self',
             'condition_self_partner', 'condition_self_partner_inter',
             'behavior_self', 'behavior_self_partner', 'behavior_self_partner_inter')


def finite_corr(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if len(a) < 3 or np.std(a) < 1e-10 or np.std(b) < 1e-10:
        return float('nan')
    return float(np.corrcoef(a, b)[0, 1])


def icc_absolute_agreement(scores):
    """Two-way, absolute-agreement, single-measure ICC(A,1); descriptive only."""
    x = np.asarray(scores, dtype=float)
    n, k = x.shape
    if n < 3 or k != 2 or not np.isfinite(x).all():
        return float('nan')
    grand = x.mean()
    row = x.mean(axis=1, keepdims=True)
    col = x.mean(axis=0, keepdims=True)
    ms_row = float(k * np.sum((row - grand)**2) / (n-1))
    ms_col = float(n * np.sum((col - grand)**2) / (k-1))
    ms_err = float(np.sum((x - row - col + grand)**2) / ((n-1)*(k-1)))
    denom = ms_row + (k-1)*ms_err + k*(ms_col-ms_err)/n
    if abs(denom) < 1e-12:
        return float('nan')
    return float((ms_row-ms_err)/denom)


def discover_models(df):
    names = []
    for col in df.columns:
        if col.endswith('_A') and col != 'rating_A':
            name = col[:-2]
            if f'{name}_B' in df:
                names.append(name)
    if not names:
        raise ValueError('No paired model predictions *_A / *_B found.')
    return [m for m in PREFERRED if m in names] + sorted(set(names) - set(PREFERRED))


def validate(df, *, canonical=True):
    needed = {'pair', 'trial', 'fold', 'rating_A', 'rating_B', 'rating_mean'}
    if not needed.issubset(df):
        raise ValueError(f'Missing required columns: {sorted(needed - set(df))}')
    if df.empty:
        raise ValueError('Empty held-out prediction table')
    for col in ('pair', 'trial', 'fold'):
        v = pd.to_numeric(df[col], errors='coerce')
        if not v.notna().all() or not np.all(v.to_numpy() == np.floor(v.to_numpy())):
            raise ValueError(f'{col} must contain finite integer identifiers')
        df[col] = v.astype(int)
    if df.duplicated(['pair', 'trial']).any():
        raise ValueError('Duplicate pair/trial keys in OOF file')
    if (df.groupby('pair').fold.nunique() != 1).any():
        raise ValueError('A pair appears in more than one outer test fold')
    if (df.groupby('fold').pair.nunique() < 1).any() or (df.fold <= 0).any():
        raise ValueError('Invalid outer-fold identifier')
    for col in ('rating_A', 'rating_B', 'rating_mean'):
        df[col] = pd.to_numeric(df[col], errors='coerce')
        if not np.isfinite(df[col].to_numpy()).all():
            raise ValueError(f'Invalid target: {col}')
    if not df[['rating_A','rating_B']].stack().between(1,7).all():
        raise ValueError('Ratings must be in [1,7]')
    if not np.allclose((df.rating_A+df.rating_B)/2, df.rating_mean, rtol=0, atol=1e-6):
        raise ValueError('Joint mean does not match individual rating average')
    models = discover_models(df)
    for model in models:
        for suffix in ('A','B'):
            col=f'{model}_{suffix}'
            pred=pd.to_numeric(df[col], errors='coerce').to_numpy(dtype=float)
            if not np.isfinite(pred).all() or np.any((pred < 1-1e-5)|(pred > 7+1e-5)):
                raise ValueError(f'Non-finite or out-of-range OOF predictions: {col}')
        if f'{model}_difference_A_minus_B' in df:
            stored=df[f'{model}_difference_A_minus_B'].to_numpy(float)
            actual=(df[f'{model}_A']-df[f'{model}_B']).to_numpy(float)
            if not np.allclose(stored,actual,atol=1e-6,rtol=0):
                raise ValueError(f'Prediction orientation mismatch in {model}')
        if f'{model}_mean' in df:
            stored=df[f'{model}_mean'].to_numpy(float)
            actual=((df[f'{model}_A']+df[f'{model}_B'])/2).to_numpy(float)
            if not np.allclose(stored,actual,atol=1e-6,rtol=0):
                raise ValueError(f'Prediction mean mismatch in {model}')
    if 'condition_only' not in models or 'behavior_self' not in models:
        raise ValueError('Expected condition_only and behavior_self OOF predictions')
    if canonical:
        expect_pairs=set(range(1,33))-{2,5}
        if set(df.pair) != expect_pairs or len(df)!=1198 or df.fold.nunique()!=5:
            raise ValueError('Not the canonical 30-pair, 1198-trial, 5-fold test cohort; '
                             'use --allow-noncanonical ONLY for synthetic/incomplete data')
        counts = df.groupby('pair').size().to_dict()
        if any(counts[p] != (39 if p in (8,17) else 40) for p in expect_pairs):
            raise ValueError('Canonical number of held-out trials per pair is wrong')
        for p in expect_pairs:
            expected_trials = set(range(1,41)) - ({11} if p == 8 else {31} if p == 17 else set())
            observed_trials = set(df.loc[df.pair.eq(p),'trial'])
            if observed_trials != expected_trials:
                raise ValueError(f'Canonical trial IDs mismatch in pair {p}')
        if any(n!=6 for n in df.groupby('fold').pair.nunique()):
            raise ValueError('Canonical outer folds must each contain six held-out pairs')
    return models


def pair_bootstrap(d_by_pair, draws=5000, seed=2026):
    """Equal-pair-weight delta; CI from resampling independent dyads, not trials."""
    x = np.asarray(d_by_pair, dtype=float)
    if not len(x):
        return float('nan'), float('nan'), float('nan'), 0
    if draws < 100:
        raise ValueError('Use >=100 bootstrap draws')
    rng = np.random.default_rng(seed)
    boot = np.empty(draws,dtype=float)
    # Low-memory: no (draws,n_pairs) random allocation required.
    for i in range(draws):
        boot[i]=x[rng.integers(0,len(x),len(x))].mean()
    return (float(x.mean()),float(np.quantile(boot,.025)),
            float(np.quantile(boot,.975)),int(np.sum(x < -1e-12)))


def metrics(y, yhat):
    y=np.asarray(y,dtype=float); yhat=np.asarray(yhat,dtype=float)
    err=yhat-y
    ss=float(np.sum((y-y.mean())**2))
    return dict(MAE=float(np.mean(np.abs(err))), RMSE=float(np.sqrt(np.mean(err*err))),
                R2=float(1-np.sum(err*err)/ss) if ss>1e-12 else float('nan'),
                pearson_r=finite_corr(y,yhat),
                mean_true=float(np.mean(y)),mean_pred=float(np.mean(yhat)),
                sd_true=float(np.std(y)),sd_pred=float(np.std(yhat)),
                pred_sd_over_true_sd=(float(np.std(yhat)/np.std(y))
                                      if np.std(y)>1e-10 else float('nan')),
                predicted_abs_diff_le_0_5_pct=float(100*np.mean(np.abs(yhat)<=.5)),
                abs_error_le_0_5_pct=float(100*np.mean(np.abs(err)<=.5)),
                abs_error_le_1_pct=float(100*np.mean(np.abs(err)<=1)))


def evaluate(df, *, draws=5000, seed=2026):
    models = validate(df, canonical=False)
    df = df.sort_values(['pair','trial']).reset_index(drop=True).copy()
    true_a = df.rating_A.to_numpy(float)
    true_b = df.rating_B.to_numpy(float)
    y=true_a-true_b
    mean=(true_a+true_b)*.5
    pair=df.pair.to_numpy(int)
    unique_pairs=np.unique(pair)
    baseline=np.zeros(len(df),dtype=float)

    trial = df[['pair','trial','fold','rating_A','rating_B','rating_mean']].copy()
    trial['actual_difference_A_minus_B']=y
    trial['actual_abs_difference']=np.abs(y)
    trial['actual_agree_exact']=(y==0)
    trial['actual_disagree_ge_2']=(np.abs(y)>=2)
    trial['zero_difference_baseline']=baseline

    overall = dict(n_pairs=len(unique_pairs),n_trials=len(df),n_individual_ratings=2*len(df),
                   exact_agreement_pct=float(100*np.mean(y==0)),
                   within_1_pct=float(100*np.mean(np.abs(y)<=1)),
                   disagreement_ge_2_pct=float(100*np.mean(np.abs(y)>=2)),
                   avg_abs_difference=float(np.mean(np.abs(y))),
                   median_abs_difference=float(np.median(np.abs(y))),
                   mean_signed_difference_A_minus_B=float(y.mean()),
                   corr_ratings_pooled=finite_corr(true_a,true_b),
                   )
    within_a = true_a - df.groupby('pair').rating_A.transform('mean').to_numpy()
    within_b = true_b - df.groupby('pair').rating_B.transform('mean').to_numpy()
    overall['corr_ratings_within_pair_centered']=finite_corr(within_a,within_b)

    summary=[]; bypair=[]; fold_rows=[]; comparisons=[]
    predmap={'zero_difference_baseline':baseline}
    for model in models:
        a=df[f'{model}_A'].to_numpy(float)
        b=df[f'{model}_B'].to_numpy(float)
        d=a-b
        predmap[model]=d
        trial[f'{model}_predicted_difference']=d
        trial[f'{model}_difference_error']=d-y
        trial[f'{model}_predicted_mean']=(a+b)/2

    for model, d in predmap.items():
        stat=metrics(y,d)
        dcenter=d-pd.Series(d).groupby(df.pair).transform('mean').to_numpy()
        ycenter=y-pd.Series(y).groupby(df.pair).transform('mean').to_numpy()
        stat['within_pair_centered_r']=finite_corr(ycenter,dcenter)
        # These require observing the true difference: post-hoc diagnostics, not deployment metrics.
        mask=np.abs(y)>=2
        stat['mae_on_real_disagreement_ge_2']=float(np.mean(np.abs(d[mask]-y[mask]))) if mask.any() else float('nan')
        mask1=np.abs(y)>=1
        called=mask1&(np.abs(d)>=.5)
        stat['direction_coverage_on_true_abs_ge_1_pct']=float(100*np.sum(called)/np.sum(mask1)) if mask1.any() else float('nan')
        stat['direction_accuracy_among_called_pct']=(float(100*np.mean(np.sign(y[called])==np.sign(d[called])))
                                                     if called.any() else float('nan'))
        per_pair_delta=np.array([np.mean(np.abs(d[pair==p]-y[pair==p]))-
                                 np.mean(np.abs(y[pair==p])) for p in unique_pairs])
        delta,lo,hi,better=pair_bootstrap(per_pair_delta,draws=draws,seed=seed)
        summary.append(dict(model=model,**stat,delta_pair_avg_MAE_vs_zero=delta,
                            delta_pair_CI95_low=lo,delta_pair_CI95_high=hi,
                            n_pairs_better_than_zero=better,n_pairs=len(unique_pairs),n_trials=len(df)))
        for p in unique_pairs:
            sub=pair==p
            bypair.append(dict(pair=int(p),fold=int(df.loc[sub,'fold'].iloc[0]),
                               n_trials=int(sub.sum()),model=model,
                               MAE_difference=float(np.mean(np.abs(y[sub]-d[sub]))),
                               delta_MAE_vs_zero=float(np.mean(np.abs(y[sub]-d[sub]))-
                                                       np.mean(np.abs(y[sub]))),
                               actual_diff_mean=float(np.mean(y[sub])),
                               pred_diff_mean=float(np.mean(d[sub])),
                               actual_diff_sd=float(np.std(y[sub])),
                               pred_diff_sd=float(np.std(d[sub])),
                               within_pair_r=finite_corr(y[sub],d[sub])))
        for f in sorted(df.fold.unique()):
            sel=(df.fold.to_numpy()==f)
            fold_rows.append(dict(fold=int(f),model=model,n_pairs=int(df.loc[sel,'pair'].nunique()),
                                  n_trials=int(sel.sum()),MAE_difference=float(np.mean(np.abs(y[sel]-d[sel]))),
                                  MAE_zero=float(np.mean(np.abs(y[sel]))),
                                  delta_MAE_vs_zero=float(np.mean(np.abs(y[sel]-d[sel]))-
                                                          np.mean(np.abs(y[sel]))),
                                  true_sd=float(np.std(y[sel])),pred_sd=float(np.std(d[sel])),
                                  pearson_r=finite_corr(y[sel],d[sel])))

    # Distinguish improving individual ratings/mean rating from genuinely decoding A-B differences.
    decomposition=[]
    for model in models:
        pa=df[f'{model}_A'].to_numpy(float); pb=df[f'{model}_B'].to_numpy(float)
        ep_a=pa-true_a; ep_b=pb-true_b
        me=(pa+pb)/2-mean
        de=(pa-pb)-y
        pooled_mse=float((np.mean(ep_a**2)+np.mean(ep_b**2))*.5)
        mean_component=float(np.mean(me**2))
        diff_component=float(.25*np.mean(de**2))
        if not np.allclose(pooled_mse,mean_component+diff_component,rtol=1e-10,atol=1e-10):
            raise AssertionError('Per-person MSE decomposition identity failed')
        decomposition.append(dict(model=model,person_pooled_MSE=pooled_mse,
                                  mean_component_MSE=mean_component,
                                  disagreement_component_MSE=diff_component,
                                  proportion_person_MSE_from_difference=(diff_component/pooled_mse
                                                                          if pooled_mse>0 else float('nan')),
                                  MAE_individual_pooled=float((np.mean(np.abs(ep_a))+np.mean(np.abs(ep_b)))*.5),
                                  MAE_predicted_mean=float(np.mean(np.abs(me))),
                                  MAE_predicted_difference=float(np.mean(np.abs(de)))))

    # Paired, by-dyad uncertainty intervals. No hyperparameters are selected here.
    comps=[]
    if 'behavior_self' in predmap:
        comps.append(('behavior_self','zero_difference_baseline'))
    if 'condition_self' in predmap:
        comps.append(('condition_self','zero_difference_baseline'))
    for m1,m2 in [('behavior_self','condition_behavior'),
                  ('condition_self_partner','condition_self'),
                  ('behavior_self_partner','behavior_self'),
                  ('condition_self_partner_inter','condition_self_partner'),
                  ('behavior_self_partner_inter','behavior_self_partner'),
                  ('behavior_self_partner_inter','behavior_self')]:
        if m1 in predmap and m2 in predmap:
            comps.append((m1,m2))
    for i,(m1,m2) in enumerate(comps):
        x=predmap[m1]; z=predmap[m2]
        v=[float(np.mean(np.abs(y[pair==p]-x[pair==p]))-
                 np.mean(np.abs(y[pair==p]-z[pair==p]))) for p in unique_pairs]
        delta,lo,hi,better=pair_bootstrap(v,draws=draws,seed=seed+i)
        comparisons.append(dict(model_1=m1,model_2=m2,
                                pair_avg_delta_difference_MAE=delta,
                                CI95_low=lo,CI95_high=hi,
                                n_pairs_model1_better=better,n_pairs=len(unique_pairs)))

    # Ratings agreement per dyad, independent of the trained models.
    agreement=[]
    for p,sub in df.groupby('pair',sort=True):
        a=sub.rating_A.to_numpy(float); b=sub.rating_B.to_numpy(float)
        delta=a-b
        agreement.append(dict(pair=int(p),fold=int(sub.fold.iloc[0]),n_trials=len(sub),
                              mean_rating_A=float(a.mean()),mean_rating_B=float(b.mean()),
                              mean_signed_difference=float(delta.mean()),
                              mean_absolute_difference=float(np.abs(delta).mean()),
                              pct_exact_agreement=float(100*np.mean(delta==0)),
                              pct_within_1=float(100*np.mean(np.abs(delta)<=1)),
                              pct_difference_ge_2=float(100*np.mean(np.abs(delta)>=2)),
                              pearson_r=finite_corr(a,b),
                              icc_A1_absolute_agreement=icc_absolute_agreement(np.column_stack([a,b]))))
    return dict(agreement_overall=overall,agreement_by_pair=pd.DataFrame(agreement),
                difference_summary=pd.DataFrame(summary).sort_values('MAE').reset_index(drop=True),
                paired_difference_comparisons=pd.DataFrame(comparisons),
                difference_by_pair=pd.DataFrame(bypair),difference_by_fold=pd.DataFrame(fold_rows),
                individual_error_decomposition=pd.DataFrame(decomposition),
                trial_differences=trial)


def plot_results(results,out):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('matplotlib unavailable; skipping plots',flush=True)
        return
    trial=results['trial_differences']
    y=trial.actual_difference_A_minus_B.to_numpy(float)
    selected=[m for m in ('condition_behavior','behavior_self','behavior_self_partner',
                           'behavior_self_partner_inter')
              if f'{m}_predicted_difference' in trial]
    if selected:
        fig,axes=plt.subplots(1,len(selected),figsize=(4.3*len(selected),4.2),sharex=True,sharey=True)
        axes=np.atleast_1d(axes)
        for ax,model in zip(axes,selected):
            p=trial[f'{model}_predicted_difference'].to_numpy(float)
            ax.scatter(y,p,s=8,alpha=.22,rasterized=True)
            ax.plot([-6,6],[-6,6],linestyle='--',color='black',linewidth=1)
            ax.axhline(0, color='gray',alpha=.45)
            ax.set_title(model.replace('_','\n'),fontsize=9)
            ax.set_xlim(-6.3,6.3);ax.set_ylim(-6.3,6.3)
            ax.set_xlabel('Actual A-B')
        axes[0].set_ylabel('Predicted A-B')
        fig.suptitle('Out-of-fold individual disagreement (same trial)',fontsize=12)
        fig.tight_layout()
        fig.savefig(out/'difference_scatter.png',dpi=160)
        plt.close(fig)
    vals=np.abs(y)
    fig,ax=plt.subplots(figsize=(6,4))
    levels=np.arange(0,7)
    counts=[np.sum(np.isclose(vals,k)) for k in levels]
    ax.bar(levels,counts)
    ax.set_xticks(levels)
    ax.set_xlabel('Absolute observed difference |A-B| (Likert points)')
    ax.set_ylabel('Trial count')
    ax.set_title('How often do the two people disagree?')
    fig.tight_layout()
    fig.savefig(out/'actual_disagreement_distribution.png',dpi=160)
    plt.close(fig)
    data=results['difference_by_fold']
    focus=[m for m in ('zero_difference_baseline','behavior_self','behavior_self_partner_inter')
           if m in set(data.model)]
    if len(focus)>1:
        fig,ax=plt.subplots(figsize=(7,4.3))
        for m in focus:
            g=data[data.model.eq(m)].sort_values('fold')
            ax.plot(g.fold,g.MAE_difference,marker='o',label=m)
        ax.set_xlabel('Held-out outer fold')
        ax.set_ylabel('MAE of signed difference (A-B)')
        ax.set_xticks(sorted(data.fold.unique()))
        ax.legend(fontsize=8)
        ax.set_title('Can models outperform predicting A-B = 0?')
        fig.tight_layout()
        fig.savefig(out/'difference_mae_by_fold.png',dpi=160)
        plt.close(fig)


def save_results(results,out,input_file,models,*,draws=5000,smoke_only=False):
    out.mkdir(parents=True,exist_ok=True)
    for key,value in results.items():
        if isinstance(value,pd.DataFrame):
            value.to_csv(out/f'{key}.csv',index=False)
    plot_results(results,out)
    overall=results['agreement_overall']
    (out/'agreement_overall.json').write_text(json.dumps(overall,indent=2,allow_nan=True),encoding='utf-8')
    (out/'run_info.json').write_text(json.dumps(dict(version=VERSION,input=str(input_file),
        models=models,n_pairs=overall['n_pairs'],n_trials=overall['n_trials'],
        bootstrap_draws=int(draws),smoke_or_noncanonical=bool(smoke_only),
        trained_new_model=False, targets='A-B signed difference from Phase-2 held-out A/B predictions',
        warnings=[
         'Post-hoc descriptive examination of already generated out-of-fold predictions.',
         'No model was trained, tuned, or selected by this program.',
         'The Phase-2 models were tuned for individual MAE, NOT disagreement MAE.',
         'The pooled Pearson r is descriptive, not an independent-sample test; use per-pair ICC descriptively.',
         'The bootstrap resamples independent pairs (not trial rows) but does not correct repeated model search.',
         'Within-pair centering of held-out labels is retrospective and not available for deployment.',
         'Sign accuracy is evaluated only when |true A-B| >= 1 and |predicted A-B| >= 0.5; coverage is essential.',
         'This is not evidence of true inter-brain neural synchronization or causal effects.'
        ]),indent=2),encoding='utf-8')
    summ=results['difference_summary']
    interesting=summ[summ.model.isin(['zero_difference_baseline','condition_behavior',
                                      'condition_self','behavior_self','behavior_self_partner',
                                      'behavior_self_partner_inter'])]
    report=[
        '# NeuroSync — Individual agreement/disagreement analysis', '',
        '**Exploratory, held-out (out-of-fold) analysis. No additional training.**','',
        f"- Independent pairs: {overall['n_pairs']}; trials: {overall['n_trials']}",
        f"- Exact ratings agreement: {overall['exact_agreement_pct']:.2f}%",
        f"- Ratings within one point: {overall['within_1_pct']:.2f}%",
        f"- Ratings differing by at least two points: {overall['disagreement_ge_2_pct']:.2f}%",
        f"- Observed mean |A-B|: {overall['avg_abs_difference']:.4f}",
        f"- Pooled A/B Pearson r (descriptive): {overall['corr_ratings_pooled']:.4f}",
        f"- Within-pair centered Pearson r (descriptive): {overall['corr_ratings_within_pair_centered']:.4f}",
        '', '## Difference prediction (A minus B)', '',
        'Negative delta MAE versus zero is an improvement. Confidence intervals resample pairs.', '',
        '```',interesting[['model','MAE','R2','pearson_r','sd_true','sd_pred',
                           'delta_pair_avg_MAE_vs_zero','delta_pair_CI95_low',
                           'delta_pair_CI95_high','n_pairs_better_than_zero']].round(4).to_string(index=False),
        '```','',
        '## Interpretation notes','',
        '- Zero difference is a strong and meaningful baseline, not an empty comparison.',
        '- A low predicted-difference SD or very high percentage of |prediction| <= 0.5 can indicate collapse toward equal scores.',
        '- Individual MAE improvement alone does not establish better person-to-person disagreement decoding.',
        '- The decomposition CSV separates mean-rating MSE from disagreement MSE/4 by exact algebra.',
        '- Real high-disagreement subgroup metrics are post-hoc diagnostics, not deployable screening.',
        '- These are the existing outer-fold held-out predictions; no extra independent test set was acquired.',
        '- Since models were repeatedly explored on the same 30 pairs, no confirmatory claim is justified.',
    ]
    (out/'REPORT.md').write_text('\n'.join(report)+'\n',encoding='utf-8')


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1],
                    help='NeuroSync repository root; default auto-detected')
    ap.add_argument('--input',type=Path,default=None,help='Override existing Phase-2 OOF CSV')
    ap.add_argument('--out',type=Path,default=None,help='New output folder')
    ap.add_argument('--bootstrap-draws',type=int,default=5000)
    ap.add_argument('--allow-noncanonical',action='store_true',
                    help='For synthetic/incomplete analysis ONLY; do not use for official NeuroSync results')
    args=ap.parse_args(argv)
    root=args.root.expanduser().resolve()
    inp=(args.input if args.input is not None else root/INPUT).expanduser().resolve()
    out=(args.out if args.out is not None else root/OUT).expanduser().resolve()
    if inp==out or out==inp.parent:
        raise ValueError('Output must not overwrite the original OOF CSV directory')
    if not inp.exists():
        raise SystemExit(f'Missing Phase-2 predictions: {inp}\nRun individual_riemannian_v01.py --evaluate first.')
    df=pd.read_csv(inp)
    models=validate(df,canonical=not args.allow_noncanonical)
    result=evaluate(df,draws=args.bootstrap_draws)
    save_results(result,out,inp,models,draws=args.bootstrap_draws,
                 smoke_only=args.allow_noncanonical)
    print('\nINDIVIDUAL RATINGS: OBSERVED AGREEMENT',flush=True)
    print(json.dumps(result['agreement_overall'],indent=2),flush=True)
    print('\nPREDICTING THE SIGNED RATING DIFFERENCE (A-B; lower MAE better)',flush=True)
    wanted=['model','MAE','RMSE','R2','pearson_r','within_pair_centered_r',
            'sd_true','sd_pred','delta_pair_avg_MAE_vs_zero',
            'delta_pair_CI95_low','delta_pair_CI95_high','n_pairs_better_than_zero']
    print(result['difference_summary'][wanted].round(4).to_string(index=False),flush=True)
    print('\nPAIRED DIFFERENCE MAE COMPARISONS (negative = model_1 better)',flush=True)
    print(result['paired_difference_comparisons'].round(4).to_string(index=False),flush=True)
    print('\nINDIVIDUAL-MEAN / DIFFERENCE ERROR DECOMPOSITION',flush=True)
    print(result['individual_error_decomposition'].round(4).to_string(index=False),flush=True)
    print(f'\nSaved (read-only source preserved): {out}',flush=True)


if __name__=='__main__':
    main()
