#!/usr/bin/env python3
"""Read-only NeuroSync PSD/temporal-PLV feature validation, nested pair-held-out CV.

Operates on v0.1 connectivity and v0.5 preprocessing outputs. No test ratings
are used to fit features, condition means, scalers, hyperparameters or models.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import welch
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BANDS = {'delta': (1.,4.),'theta': (4.,8.),'alpha': (8.,13.),
         'beta': (13.,30.),'low_gamma': (30.,40.)}
DEFAULT_PAIRS = tuple(p for p in range(1,33) if p not in (2,5))
ALPHAS = (10.,100.,1000.,10000.,100000.,1000000.)
METRICS = ('inter_AB_mean','intra_A_mean','intra_B_mean')


def region(channel: str):
    c=channel.upper().removeprefix('A_').removeprefix('B_')
    if c.startswith(('FP','AF','F')): return 'frontal'
    if c.startswith(('P','PO','CP')): return 'parietal'
    if c.startswith('O'): return 'occipital'
    return 'other'


def bandpowers_window(eeg: np.ndarray, fs: float, channel_names: list[str], bands=BANDS):
    """PSD features per retained window (no labels): input [N,2,27,T] volts.

    Hann-window whole 4s Welch segment; band powers via sum*df of bins in
    left-closed/right-open bands. Absolute powers log10(V²); relative powers
    log10(band/total 1-40Hz). Output vectors [N,n_features].
    """
    x=np.asarray(eeg, dtype=np.float32)
    if x.ndim!=4 or x.shape[1:3]!=(2,27) or x.shape[-1]<100 or not np.isfinite(x).all():
        raise ValueError(f'Expected finite EEG [N,2,27,T]; got {x.shape}')
    if len(channel_names)!=27 or fs<=80:
        raise ValueError('Invalid channels or sampling frequency')
    freqs, psd=welch(x,fs=fs,nperseg=x.shape[-1],noverlap=0,axis=-1,window='hann',detrend='constant')
    df=fs/x.shape[-1]
    valid=(freqs>=1.)&(freqs<40.)
    total=np.maximum(psd[...,valid].sum(axis=-1)*df, 1e-30)
    prefixes=[]
    arrays=[]
    regions={'all': np.arange(27),
             'frontal':np.array([i for i,c in enumerate(channel_names) if region(c)=='frontal']),
             'parietal':np.array([i for i,c in enumerate(channel_names) if region(c)=='parietal']),
             'occipital':np.array([i for i,c in enumerate(channel_names) if region(c)=='occipital'])}
    if any(len(v)==0 for v in regions.values()):
        raise ValueError('EEG missing expected frontal/parietal/occipital channels')
    for band,(lo,hi) in bands.items():
        sel=(freqs>=lo)&(freqs<hi)
        if not np.any(sel): raise ValueError(f'Not enough frequencies for {band}')
        power=np.maximum(psd[...,sel].sum(axis=-1)*df,1e-30)
        views={'log_abs':np.log10(power),'log_rel':np.log10(np.maximum(power/total,1e-30))}
        for measure,mat in views.items():
            for area,ids in regions.items():
                for person_idx,p in enumerate(('A','B')):
                    name=f'psd_{band}_{measure}_{area}_{p}'
                    prefixes.append(name)
                    arrays.append(mat[:,person_idx,ids].mean(axis=-1))
                prefixes.append(f'psd_{band}_{measure}_{area}_ABmean')
                arrays.append((mat[:,0,ids].mean(axis=-1)+mat[:,1,ids].mean(axis=-1))*0.5)
    return pd.DataFrame(np.column_stack(arrays),columns=prefixes)


def summarize_dynamic(windows: pd.DataFrame) -> pd.DataFrame:
    """Window PLV chronology -> trial fluctuations, no behavioral information."""
    needed={'pair','trial','start_s'}|{f'{b}_{m}' for b in BANDS for m in METRICS}
    if not needed.issubset(windows.columns):
        raise ValueError(f'Missing window-feature columns: {needed-set(windows.columns)}')
    results=[]
    for (p,t), frame in windows.groupby(['pair','trial'],sort=True):
        frame=frame.sort_values('start_s')
        row={'pair':int(p),'trial':int(t),'n_windows_qc':len(frame)}
        for b in BANDS:
            for met in METRICS:
                key=f'{b}_{met}'
                x=frame[key].to_numpy(float)
                row[f'dyn_{key}_std']=float(np.std(x)) if len(x)>1 else np.nan
                # Two segments, original ordered retained windows; missing if only 1.
                row[f'dyn_{key}_late_minus_early']=(float(x[len(x)//2:].mean()-x[:len(x)//2].mean())
                                                   if len(x)>1 else np.nan)
        results.append(row)
    return pd.DataFrame(results)


def extract_pair(root:Path, pair:int) -> tuple[pd.DataFrame,pd.DataFrame]:
    pre=root/f'outputs/preprocessing/sub-{pair:02d}'
    conn=root/f'outputs/connectivity/sub-{pair:02d}'
    with np.load(pre/'aligned_windows.npz',allow_pickle=False) as z:
        eeg=z['eeg']; fs=float(np.asarray(z['sampling_rate_hz']).ravel()[0]);
        names=z['scalp_channel_names'].astype(str).tolist()
    with np.load(conn/'window_plv.npz',allow_pickle=False) as z:
        expected_ix=z['data_index'].astype(int); expected_trial=z['trial'].astype(int)
    w=pd.read_csv(pre/'window_metadata.csv')
    kept=w.loc[w.kept.astype(str).str.lower().isin(('true','1'))].sort_values('data_index').reset_index(drop=True)
    if len(eeg)!=len(kept) or not np.array_equal(kept.data_index.to_numpy(int),expected_ix) or not np.array_equal(kept.trial.to_numpy(int),expected_trial):
        raise ValueError(f'Pair {pair}: EEG/PLV/metadata mapping mismatch')
    frame=bandpowers_window(eeg,fs,names)
    frame.insert(0,'trial',kept.trial.to_numpy(int))
    frame.insert(0,'pair',pair)
    psd=frame.groupby(['pair','trial'],sort=True).mean().reset_index()
    win=pd.read_csv(conn/'window_features.csv')
    if not np.array_equal(win['data_index'].to_numpy(int),expected_ix) or not np.array_equal(win['trial'].to_numpy(int),expected_trial):
        raise ValueError(f'Pair {pair}: window PLV feature order disagrees')
    dyn=summarize_dynamic(win)
    return psd,dyn


def _source_fingerprint(root:Path,pairs):
    """Cache guard: do not silently reuse PSD/dynamics after EEG/graph updates."""
    entries=[]
    for pair in pairs:
        for p in [root/f'outputs/preprocessing/sub-{pair:02d}/aligned_windows.npz',
                  root/f'outputs/preprocessing/sub-{pair:02d}/window_metadata.csv',
                  root/f'outputs/connectivity/sub-{pair:02d}/window_plv.npz',
                  root/f'outputs/connectivity/sub-{pair:02d}/window_features.csv']:
            st=p.stat()
            entries.append((str(p),st.st_size,st.st_mtime_ns))
    return hashlib.sha256(json.dumps(entries).encode()).hexdigest()


def load_all(root:Path,pairs=DEFAULT_PAIRS, *, reuse=True) -> tuple[pd.DataFrame,dict[str,list[str]],pd.DataFrame]:
    out=root/'outputs/modeling/feature_validation_v01'
    pfile=out/'trial_psd_features.csv'; dfile=out/'trial_dynamic_plv_features.csv'
    fingerprint=_source_fingerprint(root,pairs)
    cache=out/'feature_sources_signature.json'
    valid_cache=(reuse and pfile.exists() and dfile.exists() and cache.exists() and
                 json.loads(cache.read_text()).get('fingerprint')==fingerprint)
    if valid_cache:
        psd=pd.read_csv(pfile); dyn=pd.read_csv(dfile)
        print('Using cached PSD/dynamic feature tables; pass --rebuild-features if preprocessing changed.')
    else:
        pframes=[]; dframes=[]
        for p in pairs:
            print(f'Extracting PSD and dynamic PLV: pair {p:02d}',flush=True)
            a,b=extract_pair(root,p); pframes.append(a); dframes.append(b)
        psd=pd.concat(pframes,ignore_index=True)
        dyn=pd.concat(dframes,ignore_index=True)
        out.mkdir(parents=True,exist_ok=True)
        psd.to_csv(pfile,index=False)
        dyn.to_csv(dfile,index=False)
        cache.write_text(json.dumps({'fingerprint':fingerprint,'pairs':list(pairs)},indent=2))
    phase_path=out/'trial_phase_plv_features_all.csv'
    if not phase_path.is_file():
        raise FileNotFoundError(f'{phase_path} missing: first run python modeling/trial_phase_plv_v01.py --all')
    phase=pd.read_csv(phase_path)
    t=pd.read_csv(root/'outputs/connectivity/trial_targets_all.csv')
    pfeat=pd.read_csv(root/'outputs/connectivity/trial_features_all.csv')
    keep_pairs=set(int(p) for p in pairs)
    psd=psd.loc[psd.pair.isin(keep_pairs)]
    dyn=dyn.loc[dyn.pair.isin(keep_pairs)]
    pfeat=pfeat.loc[pfeat.pair.isin(keep_pairs)]
    phase=phase.loc[phase.pair.isin(keep_pairs)]
    t=t.loc[t.pair.isin(keep_pairs)]
    for label,part in [('PSD',psd),('dynamic',dyn),('PLV',pfeat),('phase pooled PLV',phase),('targets',t)]:
        if part[['pair','trial']].duplicated().any():
            raise ValueError(f'Duplicate pair/trial keys in {label}')
    ycols=['pair','trial','rating_mean','condition']
    if not set(ycols).issubset(t.columns):
        raise ValueError('Targets lack rating/condition')
    # Exact key equality BEFORE joins: no silently missing ratings or EEG trials.
    keys=set(map(tuple,t[['pair','trial']].to_numpy(int)))
    for label,part in [('PSD',psd),('dynamic',dyn),('PLV',pfeat),('phase pooled PLV',phase)]:
        if set(map(tuple,part[['pair','trial']].to_numpy(int))) != keys:
            raise ValueError(f'{label} feature keys do not match targets')
    merged=(t[ycols].merge(pfeat,on=['pair','trial'],validate='one_to_one')
            .merge(psd,on=['pair','trial'],validate='one_to_one')
            .merge(dyn,on=['pair','trial'],validate='one_to_one')
            .merge(phase,on=['pair','trial'],validate='one_to_one')
            .sort_values(['pair','trial']).reset_index(drop=True))
    if not merged.rating_mean.between(1,7).all() or not merged.condition.isin([0,1]).all():
        raise ValueError('Invalid behavioral data')
    plv_inter=[f'{b}_inter_AB_mean' for b in BANDS]
    plv_compact=[f'{b}_{m}' for b in BANDS for m in METRICS]
    psd_cols=[c for c in psd if c.startswith('psd_')]
    dyn_cols=[c for c in dyn if c.startswith('dyn_')]
    phase_cols=[c for c in phase if c.startswith('trialphase_')]
    sets={'inter_plv5':plv_inter,'compact_plv15':plv_compact,
          'psd':psd_cols,'dynamic_plv':dyn_cols,
          'plv_plus_psd':plv_compact+psd_cols,
          'plv_psd_dynamic':plv_compact+psd_cols+dyn_cols,
          'trialphase_plv':phase_cols,
          'psd_plus_trialphase':psd_cols+phase_cols}
    for label,cols in sets.items():
        if not cols or not set(cols).issubset(merged.columns):
            raise ValueError(f'Missing features in {label}: {set(cols)-set(merged.columns)}')
        # Dynamic features may be missing for single-window trials, only these are allowed missing.
        if not np.isfinite(merged[cols].to_numpy(float)[~np.isnan(merged[cols].to_numpy(float))]).all():
            raise ValueError(f'Invalid feature numbers in {label}')
        if any(merged[cols].isna().all(axis=0)):
            raise ValueError(f'All-missing feature column in {label}')
    return merged,sets,dyn


def condition_predict(ytrain,ctrain,ctest):
    if len(ytrain)==0: raise ValueError('Empty training labels')
    global_mean=float(np.mean(ytrain))
    means={c:float(ytrain[ctrain==c].mean()) if np.any(ctrain==c) else global_mean for c in [0,1]}
    return np.array([means[int(c)] for c in ctest],float)


def pipe(alpha):
    return make_pipeline(SimpleImputer(strategy='median',add_indicator=False),
                         StandardScaler(),Ridge(alpha=float(alpha)))


def fit_residual_predict(Xtrain,ytrain,ctrain,Xtest,ctest,alpha):
    btrain=condition_predict(ytrain,ctrain,ctrain)
    btest=condition_predict(ytrain,ctrain,ctest)
    model=pipe(alpha).fit(Xtrain,ytrain-btrain)
    return np.clip(btest+model.predict(Xtest),1,7)


def select_alpha(X,y,c,g,inner_folds=4,alphas=ALPHAS):
    if len(np.unique(g))<inner_folds: raise ValueError('Not enough training pairs for inner CV')
    predictions={float(a):np.full(len(y),np.nan) for a in alphas}
    for tr,va in GroupKFold(n_splits=inner_folds).split(X,y,g):
        assert not set(g[tr])&set(g[va])
        for a in alphas:
            predictions[float(a)][va]=fit_residual_predict(X[tr],y[tr],c[tr],X[va],c[va],a)
    scores={a:float(np.abs(y-v).mean()) for a,v in predictions.items()}
    return min(scores,key=lambda a:(scores[a],-a))


def pair_bootstrap(y,base,other,groups,draws=2000,seed=42):
    pairs=np.unique(groups)
    d=np.array([float(np.abs(y[groups==p]-other[groups==p]).mean()-
                      np.abs(y[groups==p]-base[groups==p]).mean()) for p in pairs])
    rng=np.random.default_rng(seed)
    boot=d[rng.integers(0,len(d),size=(draws,len(d)))].mean(axis=1)
    return float(d.mean()),float(np.quantile(boot,.025)),float(np.quantile(boot,.975)),int((d<0).sum())


def nested_pair_cv(df:pd.DataFrame,sets:dict,outer_folds=5,inner_folds=4,alphas=ALPHAS,bootstrap_draws=2000):
    y=df.rating_mean.to_numpy(float); c=df.condition.to_numpy(int); g=df.pair.to_numpy(int)
    if len(np.unique(g))<outer_folds or len(np.unique(g))-int(np.ceil(len(np.unique(g))/outer_folds))<inner_folds:
        raise ValueError('Insufficient distinct pairs')
    model_names=('condition_baseline',)+tuple('condition_plus_'+key for key in sets)
    lookup={'condition_plus_'+key:cols for key,cols in sets.items()}
    preds={k:np.full(len(df),np.nan) for k in model_names}
    foldids=np.zeros(len(df),dtype=int)
    hyper=[]
    for fold,(tr,te) in enumerate(GroupKFold(n_splits=outer_folds).split(df,y,g),start=1):
        if set(g[tr])&set(g[te]): raise AssertionError('Pair leakage')
        preds['condition_baseline'][te]=condition_predict(y[tr],c[tr],c[te])
        foldids[te]=fold
        chosen=[]
        for model,subset in lookup.items():
            cols=subset
            # Do not use outputs from CV or targets as features.
            X=df[cols].to_numpy(float)
            alpha=select_alpha(X[tr],y[tr],c[tr],g[tr],inner_folds,alphas)
            preds[model][te]=fit_residual_predict(X[tr],y[tr],c[tr],X[te],c[te],alpha)
            hyper.append(dict(fold=fold,model=model,alpha=alpha,n_train_pairs=len(set(g[tr])),n_test_pairs=len(set(g[te]))))
            chosen.append(f'{model.replace("condition_plus_","")}={alpha:g}')
        print(f'Fold {fold}: train pairs={len(set(g[tr]))}, test pairs={len(set(g[te]))} | '+', '.join(chosen),flush=True)
    if not all(np.isfinite(v).all() for v in preds.values()):raise AssertionError('Missing predictions')
    pred_df=df[['pair','trial','condition','rating_mean']].copy()
    pred_df.insert(2,'fold',foldids)
    for k,v in preds.items():pred_df[k]=v
    base=preds['condition_baseline']
    scores=[]
    for k,v in preds.items():
        b,l,h,n=pair_bootstrap(y,base,v,g,draws=bootstrap_draws)
        scores.append(dict(model=k,MAE=mean_absolute_error(y,v),R2=r2_score(y,v),
                           pair_averaged_MAE=float(np.mean([np.abs(y[g==p]-v[g==p]).mean() for p in np.unique(g)])),
                           delta_MAE_vs_condition_pair_avg=b,CI95_low=l,CI95_high=h,n_pairs_better=n))
    return pred_df,pd.DataFrame(scores).sort_values('MAE'),pd.DataFrame(hyper)


def descriptive_within_pair_condition(df,cols):
    """Uses FULL test ratings; descriptive ONLY, not held-out model performance."""
    rows=[]
    for (p,c),sub in df.groupby(['pair','condition']):
        yr=sub.rating_mean.to_numpy(float)
        for f in cols:
            xr=sub[f].to_numpy(float)
            keep=np.isfinite(xr)
            r=np.nan
            if keep.sum()>=4 and np.std(xr[keep])>1e-12 and np.std(yr[keep])>1e-12:
                r=float(np.corrcoef(xr[keep],yr[keep])[0,1])
            rows.append(dict(pair=int(p),condition=int(c),feature=f,n_trials=int(keep.sum()),pearson=r))
    return pd.DataFrame(rows)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--rebuild-features',action='store_true')
    p.add_argument('--outer-folds',type=int,default=5)
    p.add_argument('--inner-folds',type=int,default=4)
    p.add_argument('--bootstrap-draws',type=int,default=2000)
    args=p.parse_args(argv)
    root=args.root.resolve();out=root/'outputs/modeling/feature_validation_v01';out.mkdir(parents=True,exist_ok=True)
    data,sets,dyn=load_all(root,reuse=not args.rebuild_features)
    print(f'Common trials: {len(data)}, pairs: {data.pair.nunique()}')
    print('Feature counts:',{k:len(v) for k,v in sets.items()})
    oof,summary,params=nested_pair_cv(data,sets,outer_folds=args.outer_folds,
                                      inner_folds=args.inner_folds,bootstrap_draws=args.bootstrap_draws)
    oof.to_csv(out/'oof_predictions.csv',index=False)
    summary.to_csv(out/'summary.csv',index=False)
    params.to_csv(out/'selected_alphas.csv',index=False)
    cols=sets['inter_plv5']+[c for c in sets['psd'] if c.startswith(('psd_alpha_log_abs_all_', 'psd_theta_log_abs_all_')) and c.endswith(('A','B'))]
    desc=descriptive_within_pair_condition(data,cols)
    desc.to_csv(out/'within_pair_condition_correlations_DESCRIPTIVE.csv',index=False)
    (out/'run_info.json').write_text(json.dumps(dict(pairs=sorted(map(int,data.pair.unique())),trials=len(data),
        feature_sets=sets,method='Nested pair-held-out 5x4 GroupKFold, train-only condition residual Ridge',
        notes=['No pair IDs, conditions, trial IDs or ratings enter EEG feature columns.',
               'Condition-only baseline estimated on outer-train ratings only.',
               'PSD uses 4s Hann Welch, log absolute V^2 and log relative band power.',
               'Late-minus-early is retained-window order and may reflect unequal artifact rejection.',
               'Trialphase PLV sums complex phase differences across NON-overlapping windows before magnitude; it is not mean window PLV.',
               'Within-pair correlations use test labels retrospectively and are NOT predictive evaluation.',
               'Repeated model selection on same pairs is exploratory.']),indent=2))
    print('\nCONDITION + EEG NESTED GROUP-CV (lower MAE better):')
    print(summary.round(4).to_string(index=False))
    print('\nSaved to:',out,'\nNo preprocessed EEG or connectivity files modified.')
    return 0

if __name__=='__main__': raise SystemExit(main())
