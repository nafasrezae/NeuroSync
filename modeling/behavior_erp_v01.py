#!/usr/bin/env python3
"""NeuroSync auditory ERP and behavioural synchronization features + pair-held-out CV.

Exploratory extension of ds007471: NOT an exact reproduction of Zhou et al.
Auditory scalp electrode proxies (Fz/FCz), not CORRMAP-selected auditory ICs.
All preprocessing and model inputs are read-only. Pair 02 QC and 05 missing excluded.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

VERSION = '1.0.1'
PAIRS = tuple(i for i in range(1, 33) if i not in (2, 5))
ERP_CHANNELS = ('Fz', 'FCz')
N1 = (0.075, 0.115)
P2 = (0.125, 0.185)
BASELINE = (-0.100, 0.0)
EPOCH_END_S = 0.200
PEAK_ABS_UV = 120.0
PEAK_TO_PEAK_UV = 200.0
MIN_GOOD_BEATS = 6
ALPHAS = (1., 10., 100., 1000., 10000., 100000.)
GAMMAS = (0., 0.25, 0.5, 1.)
OUT = 'outputs/modeling/behavior_erp_v01'
FEATURE_GROUPS = ('behavior', 'erp', 'behavior_erp')
# These behavioral trials have valid ERP features but were excluded from the
# canonical connectivity/modeling cohort due to unusable EEG windows.
KNOWN_CONNECTIVITY_QC_EXCLUSIONS = {(8, 11), (17, 31)}


def event_code(v):
    txt = str(v).strip().upper()
    m = re.search(r'\bS\s*0*(\d+)\b', txt)
    return f'S{int(m.group(1))}' if m else txt


def read_events(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f'Missing BIDS events.tsv: {path}')
    frame = pd.read_csv(path, sep='\t')
    if not {'onset', 'trial_type'}.issubset(frame):
        raise ValueError(f'{path}: require onset and trial_type')
    frame = frame[['onset', 'trial_type']].copy()
    frame['onset'] = pd.to_numeric(frame.onset, errors='coerce')
    frame['code'] = frame.trial_type.map(event_code)
    frame = frame.loc[np.isfinite(frame.onset) & (frame.onset >= 0)]
    return frame[['onset', 'code']].sort_values('onset', kind='stable').reset_index(drop=True)


def pick_salient_notes(trial, events, next_trial_start: float):
    """Follow paper: higher-pitch/melody performer, NOT always left S128.

    S128 has five metronome clicks then left performer; S4 is right performer.
    Limits are validated trial S105/performance markers; never deduce label mapping
    from raw unfiltered trial-start event order.
    """
    if int(trial.part_A) not in (0, 1) or int(trial.part_B) not in (0, 1) \
            or int(trial.part_A) + int(trial.part_B) != 1:
        raise ValueError(f'Trial {int(trial.trial)}: expected exactly one high/melody performer')
    t0, t1, t2 = float(trial.event_S105_s), float(trial.performance_start_s), float(trial.performance_end_s)
    if not (np.isfinite(t0) and np.isfinite(t1) and np.isfinite(t2) and t0 < t1 < t2 <= next_trial_start):
        raise ValueError(f'Trial {int(trial.trial)}: invalid validated onset/boundaries')
    block = events.loc[(events.onset > t0) & (events.onset < min(next_trial_start, t2 + 2))]
    left = block.loc[block.code.eq('S128'), 'onset'].to_numpy(float)
    right = block.loc[block.code.eq('S4'), 'onset'].to_numpy(float)
    if len(left) < 5:
        raise ValueError(f'Trial {int(trial.trial)}: missing five S128 metronome markers')
    if not np.isclose(left[4], t1, atol=0.012):
        raise ValueError(f'Trial {int(trial.trial)}: fifth S128 != validated performance start')
    if int(trial.part_A) == 0:  # left participant plays melody/high-pitch
        candidates = left[5:]
    else:
        candidates = right
    # Do not assign events from a following trial or after participant ended.
    selected = candidates[(candidates > t1 - 1.e-5) & (candidates < t2)]
    if len(selected) < MIN_GOOD_BEATS or len(selected) > 20:
        raise ValueError(f'Trial {int(trial.trial)}: suspicious salient note count: {len(selected)}')
    return selected


def make_erp_features(note_epochs_uv: np.ndarray, fs: float):
    """Two people x Fz/FCz; output 12 features, all electrodes in microvolts.

    epoch shape [beats, 2, 2, samples], starts -100ms and ends +200ms.
    Baseline subtraction individually for every beat/electrode. Reject whole beats
    when either participant/electrode fails artifact criteria.
    """
    x = np.asarray(note_epochs_uv, dtype=np.float64)
    npre = int(round(-BASELINE[0]*fs))
    npost = int(round(EPOCH_END_S*fs))
    if x.ndim != 4 or x.shape[1:3] != (2, 2) or x.shape[-1] != npre+npost:
        raise ValueError(f'Expected [beats,2,2,{npre+npost}], got {x.shape}')
    # Absolute/peak-to-peak QC applied to original un-baselined signal.
    good = (np.isfinite(x).all(axis=(1, 2, 3)) &
            (np.nanmax(np.abs(x), axis=(1, 2, 3)) <= PEAK_ABS_UV) &
            ((np.nanmax(x, axis=3)-np.nanmin(x, axis=3)).max(axis=(1, 2)) <= PEAK_TO_PEAK_UV))
    x = x[good]
    if len(x) < MIN_GOOD_BEATS:
        # Keep trial row and paired label aligned; ERP features are missing,
        # never silently omit difficult trials from group CV.
        missing = {f'erp_{side}_{channel}_{suffix}':np.nan
                   for side in ('A','B') for channel in ERP_CHANNELS
                   for suffix in ('N1_uv','P2_uv','P2minusN1_uv')}
        return missing,int(len(x)),int(len(good))
    x = x - x[..., :npre].mean(axis=-1, keepdims=True)
    def mean_window(bounds):
        lo = npre + int(round(bounds[0]*fs))
        hi = npre + int(round(bounds[1]*fs))
        if not (0 <= lo < hi <= x.shape[-1]):
            raise ValueError('ERP analysis window outside epoch')
        return x[..., lo:hi].mean(axis=(0, -1))  # [2,2]
    n1 = mean_window(N1)
    p2 = mean_window(P2)
    row = {}
    for idx, side in enumerate(('A','B')):
        for channel, ci in (('Fz',0), ('FCz',1)):
            row[f'erp_{side}_{channel}_N1_uv'] = float(n1[idx,ci])
            row[f'erp_{side}_{channel}_P2_uv'] = float(p2[idx,ci])
            row[f'erp_{side}_{channel}_P2minusN1_uv'] = float(p2[idx,ci]-n1[idx,ci])
    return row, int(len(x)), int(len(good))


def extract_erp_from_raw(raw_a, raw_b, trial, notes):
    fs = float(raw_a.info['sfreq'])
    if not np.isclose(fs, raw_b.info['sfreq']) or raw_a.n_times != raw_b.n_times:
        raise ValueError('Clean A/B FIF streams are not synchronized')
    first = int(round(BASELINE[0]*fs))
    total = int(round((EPOCH_END_S - BASELINE[0])*fs))
    if fs < 200 or total < 50:
        raise ValueError(f'Sampling rate {fs} too low for requested ERP windows')
    matrices = []
    for side, raw in (('A',raw_a),('B',raw_b)):
        names = [f'{side}_{c}' for c in ERP_CHANNELS]
        if not set(names).issubset(raw.ch_names):
            raise ValueError(f'Clean {side} EEG missing {names}')
        matrices.append(raw.get_data(picks=names)*1e6)
    epochs=[]
    for onset in notes:
        st = int(round(onset*fs)) + first
        if st < 0 or st+total > raw_a.n_times:
            continue
        epochs.append(np.stack([x[:,st:st+total] for x in matrices]))
    if not epochs:
        raise ValueError(f'Trial {int(trial.trial)}: no epochs within cleaned EEG')
    return make_erp_features(np.stack(epochs), fs)


def extract_behavior_pair(root:Path, pair:int, meta:pd.DataFrame):
    """Prefer already-validated trial metadata, else re-read raw BIDS behavioral TSV.

    No ratings are ever added to EEG feature file; optionally cross-check observed
    behavior against metadata before use. This variable is post-performance.
    """
    k = 'MeanSynchronizationPerformance'
    if k in meta and pd.to_numeric(meta[k], errors='coerce').notna().any():
        vals = pd.to_numeric(meta[k], errors='coerce').to_numpy(float)
        if (np.isfinite(vals) & (vals < 0)).any():
            raise ValueError(f'Pair {pair}: negative synchronization value')
        return vals
    path = root/f'dataset/sub-{pair:02d}/beh/sub-{pair:02d}_task-jointaction_beh.tsv'
    if not path.is_file():
        raise FileNotFoundError(f'Missing synchronization column in trial_metadata and BIDS TSV: {path}')
    beh = pd.read_csv(path, sep=r'\s+', engine='python')
    required = {'ParticipantNumber','TrialNumber','JointAgencyRatings', k}
    if not required.issubset(beh):
        raise ValueError(f'{path} missing {required-set(beh)}')
    beh = beh.copy()
    beh['person'] = pd.to_numeric(beh.ParticipantNumber).astype(int) % 10
    beh['trial'] = pd.to_numeric(beh.TrialNumber).astype(int)
    if beh.duplicated(['trial','person']).any():
        raise ValueError(f'Pair {pair}: duplicated behavior trial/person')
    if set(beh.person) != {1,2}:
        raise ValueError(f'Pair {pair}: missing participant in behavioral data')
    a = beh.loc[beh.person.eq(1)].set_index('trial')
    b = beh.loc[beh.person.eq(2)].set_index('trial')
    if not set(meta.trial).issubset(set(a.index)&set(b.index)):
        raise ValueError(f'Pair {pair}: metadata trials absent from behavior TSV')
    ids = meta.trial.to_numpy(int)
    for person, lookup, col in [('A',a,'rating_A'), ('B',b,'rating_B')]:
        raw_rating = lookup.loc[ids,'JointAgencyRatings'].to_numpy(float)
        if not np.allclose(raw_rating,meta[col].to_numpy(float),atol=1e-6,rtol=0):
            raise ValueError(f'Pair {pair}: {person} behavioral labels disagree; refuse alignment')
    va = pd.to_numeric(a.loc[ids,k], errors='coerce').to_numpy(float)
    vb = pd.to_numeric(b.loc[ids,k], errors='coerce').to_numpy(float)
    overlap = np.isfinite(va) & np.isfinite(vb)
    if not np.allclose(va[overlap],vb[overlap],atol=1e-6,rtol=0):
        raise ValueError(f'Pair {pair}: participants disagree on mean synchronization')
    vals = np.where(np.isfinite(va),va,vb)
    if (np.isfinite(vals)&(vals<0)).any():
        raise ValueError(f'Pair {pair}: negative synchronization value')
    return vals


def source_signature(paths):
    items=[]
    for p in paths:
        if p.is_file():
            s=p.stat()
            items.append((str(p),s.st_size,s.st_mtime_ns))
        else:
            items.append((str(p),None,None))
    return hashlib.sha256(json.dumps([VERSION,items]).encode()).hexdigest()


def feature_source_paths(root, pair):
    pre=root/f'outputs/preprocessing/sub-{pair:02d}'
    raw=root/f'dataset/sub-{pair:02d}'
    return [pre/'trial_metadata.csv',pre/'A_clean_raw.fif',pre/'B_clean_raw.fif',
            raw/'eeg'/f'sub-{pair:02d}_task-jointaction_events.tsv',
            raw/'beh'/f'sub-{pair:02d}_task-jointaction_beh.tsv',Path(__file__)]


def extract_pair(root:Path,pair:int,force=False):
    if pair not in PAIRS:
        raise ValueError('Only QC-approved 30 pairs: pair 02 excluded; pair 05 no EEG')
    pre=root/f'outputs/preprocessing/sub-{pair:02d}'
    files=feature_source_paths(root,pair)
    for p in files[:4]:
        if not p.is_file():
            raise FileNotFoundError(p)
    sig=source_signature(files)
    out=root/OUT/f'sub-{pair:02d}'
    dest=out/'features.csv'
    done=out/'complete.json'
    if dest.is_file() and done.is_file() and not force:
        if json.loads(done.read_text()).get('source_signature')==sig:
            print(f'Pair {pair:02d}: feature cache current, skipping',flush=True)
            return
    trials=pd.read_csv(files[0]).sort_values('trial').reset_index(drop=True)
    needed={'trial','event_S105_s','performance_start_s','performance_end_s',
            'part_A','part_B','rating_A','rating_B','condition'}
    if not needed.issubset(trials):
        raise ValueError(f'Pair {pair}: missing trial_metadata fields {needed-set(trials)}')
    if len(trials)!=40 or trials.trial.astype(int).tolist()!=list(range(1,41)):
        raise ValueError(f'Pair {pair}: expected exactly 40 validated trial metadata rows')
    sync=extract_behavior_pair(root,pair,trials)
    events=read_events(files[3])
    clean_a=mne.io.read_raw_fif(files[1],preload=False,verbose='ERROR')
    clean_b=mne.io.read_raw_fif(files[2],preload=False,verbose='ERROR')
    try:
        if not np.isclose(clean_a.info['sfreq'],clean_b.info['sfreq']):
            raise ValueError(f'Pair {pair}: A/B sampling mismatch')
        rows=[]
        for i, tr in trials.iterrows():
            next_start=(float(trials.iloc[i+1].event_S105_s) if i+1<len(trials)
                        else float('inf'))
            onsets=pick_salient_notes(tr,events,next_start)
            feats, n_kept,n_total=extract_erp_from_raw(clean_a,clean_b,tr,onsets)
            row={'pair':int(pair),'trial':int(tr.trial),
                 'mean_synchronization_performance':float(sync[i]),
                 'n_salient_notes':int(len(onsets)),
                 'n_erp_epochs_good':n_kept,'n_erp_epochs_attempted':n_total}
            row.update(feats)
            rows.append(row)
    finally:
        clean_a.close();clean_b.close()
    df=pd.DataFrame(rows).sort_values('trial')
    if df[['pair','trial']].duplicated().any() or len(df)!=40:
        raise ValueError(f'Pair {pair}: feature keys invalid')
    out.mkdir(parents=True,exist_ok=True)
    df.to_csv(dest,index=False)
    done.write_text(json.dumps({'pair':pair,'version':VERSION,'source_signature':sig,
             'erp':{'baseline_s':BASELINE,'n1_s':N1,'p2_s':P2,
                    'channels':ERP_CHANNELS,'min_good_events':MIN_GOOD_BEATS,
                    'artifact_abs_uv':PEAK_ABS_UV,'artifact_ptp_uv':PEAK_TO_PEAK_UV,
                    'is_auditory_IC_replication':False},
             'behavior':'observed same-trial synchronization after performance',
             'n_trials':len(df),'n_erp_events_kept':int(df.n_erp_epochs_good.sum()),
             'sync_missing':int(df.mean_synchronization_performance.isna().sum())},indent=2,default=str))
    print(f'Pair {pair:02d}: saved {len(df)} trials, {int(df.n_erp_epochs_good.sum())} '
          f'clean beat epochs, sync missing={int(df.mean_synchronization_performance.isna().sum())}',flush=True)


def load_features_targets(root:Path,pairs=PAIRS):
    target=pd.read_csv(root/'outputs/connectivity/trial_targets_all.csv')
    target=target.loc[target.pair.isin(pairs)].copy()
    if target[['pair','trial']].duplicated().any():
        raise ValueError('Duplicate trial ratings')
    frames=[]
    for p in pairs:
        file=root/OUT/f'sub-{p:02d}/features.csv'
        if not file.is_file():
            raise FileNotFoundError(f'{file}: first run --all')
        df=pd.read_csv(file)
        if df[['pair','trial']].duplicated().any() or set(df.pair.astype(int))!={p}:
            raise ValueError(f'Pair {p}: duplicate/misassigned features')
        frames.append(df)
    feats=pd.concat(frames,ignore_index=True)
    a=set(map(tuple,feats[['pair','trial']].to_numpy(int)))
    b=set(map(tuple,target[['pair','trial']].to_numpy(int)))
    missing=b-a
    extra=a-b
    if missing:
        raise ValueError(f'Missing ERP/behavior features for QC-approved target trials: {sorted(missing)[:10]}')
    unexpected=extra-KNOWN_CONNECTIVITY_QC_EXCLUSIONS
    if unexpected:
        raise ValueError(f'Unexpected feature-only trials (not documented QC exclusions): {sorted(unexpected)[:10]}')
    # Per-pair feature extraction intentionally covers all 40 behavioral trials,
    # whereas trial_targets_all.csv contains the fixed 1198-trial modeling cohort.
    # Keep the source features intact and restrict evaluation to those 1198 rows.
    # The two known omissions must never be added back to held-out evaluation.
    if extra:
        print('Excluding feature-only trials absent from connectivity QC targets: '
              +repr([(int(pid),int(tid)) for pid,tid in sorted(extra)]),flush=True)
        audit=root/OUT/'excluded_feature_only_trials.csv'
        audit.parent.mkdir(parents=True,exist_ok=True)
        pd.DataFrame([{'pair':int(pid),'trial':int(tid),
                       'reason':'Not in canonical connectivity QC trial_targets_all.csv'}
                      for pid,tid in sorted(extra)]).to_csv(audit,index=False)
    combined=target[['pair','trial','condition','rating_mean','rating_A','rating_B']].merge(
        feats,on=['pair','trial'],how='left',validate='one_to_one',indicator=True)
    if not combined['_merge'].eq('both').all() or len(combined)!=len(target):
        raise AssertionError('QC-target-to-ERP join incomplete')
    combined=combined.drop(columns='_merge').sort_values(['pair','trial']).reset_index(drop=True)
    if not combined.rating_mean.between(1,7).all() or not combined.condition.isin((0,1)).all():
        raise ValueError('Target rating/condition invalid')
    if combined['mean_synchronization_performance'].notna().sum() < len(combined)*0.5:
        raise ValueError('Too many missing behavioral synchronization values; verify source TSV columns')
    names=[c for c in combined.columns if c.startswith('erp_')]
    finite_erp=np.isfinite(combined[names].to_numpy(float)).all(axis=1)
    if finite_erp.mean() < 0.70:
        raise ValueError(f'Only {finite_erp.mean():.1%} of trials have valid ERP features; investigate preprocessing/markers')
    print(f'ERP coverage: {finite_erp.sum()}/{len(combined)} trials; missing values imputed on TRAIN only',flush=True)
    return combined,{'behavior':['mean_synchronization_performance'],
                     'erp':names,'behavior_erp':['mean_synchronization_performance']+names}


def condition_pred(ytrain,ctrain,ctest):
    fallback=float(np.mean(ytrain))
    means={c:(float(ytrain[ctrain==c].mean()) if np.any(ctrain==c) else fallback)
           for c in (0,1)}
    return np.array([means[int(c)] for c in ctest],float)


def fit_predict(xtr,ytr,ctr,xte,cte,alpha):
    base_tr=condition_pred(ytr,ctr,ctr)
    base_te=condition_pred(ytr,ctr,cte)
    model=make_pipeline(SimpleImputer(strategy='median',add_indicator=False),
                        StandardScaler(),Ridge(alpha=float(alpha)))
    model.fit(xtr,ytr-base_tr)
    return base_te,model.predict(xte)


def choose_inner(x,y,c,groups,nfolds,alphas=ALPHAS,gammas=GAMMAS):
    options={(a,g):np.full(len(y),np.nan,float) for a in alphas for g in gammas}
    for tr,va in GroupKFold(n_splits=nfolds).split(x,y,groups):
        if set(groups[tr]) & set(groups[va]):
            raise AssertionError('Inner pairs overlap')
        for a in alphas:
            base,res=fit_predict(x[tr],y[tr],c[tr],x[va],c[va],a)
            for g in gammas:
                options[a,g][va]=np.clip(base+g*res,1,7)
    def pair_loss(p):
        return float(np.mean([np.abs(y[groups==i]-p[groups==i]).mean()
                              for i in np.unique(groups)]))
    return min(options,key=lambda k:(pair_loss(options[k]),k[1],-k[0]))


def bootstrap_delta(y,base,pred,pairs,draws=2000,seed=42):
    g=np.unique(pairs)
    dif=np.array([np.abs(y[pairs==i]-pred[pairs==i]).mean()-
                  np.abs(y[pairs==i]-base[pairs==i]).mean() for i in g])
    rng=np.random.default_rng(seed)
    v=rng.choice(dif,size=(draws,len(g)),replace=True).mean(axis=1)
    return float(dif.mean()),float(np.quantile(v,.025)),float(np.quantile(v,.975)),int((dif<0).sum())


def run_cv(frame,groups,output:Path,outer=5,inner=4,alphas=ALPHAS,gammas=GAMMAS):
    if frame[['pair','trial']].duplicated().any():
        raise ValueError('Duplicate keys')
    if frame.pair.nunique() < max(outer,inner+1):
        raise ValueError('Not enough independent pairs')
    y=frame.rating_mean.to_numpy(float)
    c=frame.condition.to_numpy(int)
    pair=frame.pair.to_numpy(int)
    results=frame[['pair','trial','condition','rating_mean']].copy()
    results.insert(0,'fold',-1)
    results['condition_baseline']=np.nan
    for name in groups:
        results[f'condition_plus_{name}']=np.nan
    chosen=[]
    for i,(tr,te) in enumerate(GroupKFold(n_splits=outer).split(y,y,pair),1):
        if set(pair[tr]) & set(pair[te]):
            raise AssertionError('Outer pair overlap')
        results.loc[te,'fold']=i
        results.loc[te,'condition_baseline']=condition_pred(y[tr],c[tr],c[te])
        desc=[]
        for name,cols in groups.items():
            x=frame[cols].to_numpy(float)
            alpha,gamma=choose_inner(x[tr],y[tr],c[tr],pair[tr],min(inner,len(set(pair[tr]))),alphas,gammas)
            base,res=fit_predict(x[tr],y[tr],c[tr],x[te],c[te],alpha)
            results.loc[te,f'condition_plus_{name}']=np.clip(base+gamma*res,1,7)
            chosen.append(dict(fold=i,view=name,alpha=alpha,gamma=gamma,
                               train_pairs=len(set(pair[tr])),test_pairs=len(set(pair[te]))))
            desc.append(f'{name}:a={alpha:g},g={gamma:g}')
        print(f'Fold {i}: {len(set(pair[tr]))} train, {len(set(pair[te]))} test pairs | '+
              ' ; '.join(desc),flush=True)
    if results.fold.min()<1 or results.isna().any().any():
        raise ValueError('Missing OOF predictions')
    b=results.condition_baseline.to_numpy(float)
    summary=[]
    for model in ['condition_baseline']+[f'condition_plus_{n}' for n in groups]:
        p=results[model].to_numpy(float)
        d,lo,hi,nwin=bootstrap_delta(y,b,p,pair)
        summary.append({'model':model,'n_trials':len(y),'n_pairs':len(set(pair)),
                        'MAE':mean_absolute_error(y,p),
                        'RMSE':np.sqrt(mean_squared_error(y,p)),
                        'R2':r2_score(y,p),
                        'accuracy_within_0_5_percent':100*np.mean(np.abs(y-p)<=.5),
                        'accuracy_within_1_0_percent':100*np.mean(np.abs(y-p)<=1),
                        'pair_avg_delta_MAE_vs_condition':d,'CI95_low':lo,'CI95_high':hi,
                        'n_pairs_better':nwin})
    table=pd.DataFrame(summary).sort_values('MAE').reset_index(drop=True)
    # Direct paired incremental contrasts, not just comparisons to condition.
    contrasts=[]
    for model1,model2 in [('condition_plus_erp','condition_baseline'),
                           ('condition_plus_behavior','condition_baseline'),
                           ('condition_plus_behavior_erp','condition_plus_behavior'),
                           ('condition_plus_behavior_erp','condition_plus_erp')]:
        pred1=results[model1].to_numpy(float)
        pred2=results[model2].to_numpy(float)
        d,lo,hi,nwin=bootstrap_delta(y,pred2,pred1,pair)
        contrasts.append({'model_1':model1,'model_2':model2,
                          'pair_avg_MAE_1_minus_2':d,'CI95_low':lo,
                          'CI95_high':hi,'n_pairs_model1_better':nwin})
    pair_diagnostic=[]
    for pid,d in results.groupby('pair'):
        yy=d.rating_mean.to_numpy(float)
        row={'pair':int(pid),'fold':int(d.fold.iloc[0]),'n_trials':len(d)}
        for model in ['condition_baseline']+[f'condition_plus_{n}' for n in groups]:
            row[f'{model}_MAE']=float(np.abs(d[model].to_numpy(float)-yy).mean())
        pair_diagnostic.append(row)
    output.mkdir(parents=True,exist_ok=True)
    results.to_csv(output/'oof_predictions.csv',index=False)
    pd.DataFrame(chosen).to_csv(output/'chosen_parameters.csv',index=False)
    pd.DataFrame(contrasts).to_csv(output/'paired_model_comparisons.csv',index=False)
    pd.DataFrame(pair_diagnostic).to_csv(output/'pair_errors.csv',index=False)
    table.to_csv(output/'summary.csv',index=False)
    frame[['pair','trial','mean_synchronization_performance','n_salient_notes','n_erp_epochs_good',
           'n_erp_epochs_attempted']].to_csv(output/'feature_coverage.csv',index=False)
    (output/'evaluation_info.json').write_text(json.dumps({
        'version':VERSION,'models':{k:v for k,v in groups.items()},
        'n_trials':len(y),'n_pairs':len(set(pair)),
        'outer_group_folds':outer,'inner_group_folds':inner,
        'baseline':'train-only condition mean',
        'selection':'inner pair-average MAE, Ridge alpha and EEG residual gamma',
        'proxy_vs_original':'Scalp electrode Fz/FCz ERP, NOT CORRMAP auditory ICA',
        'behavior_predictor_timing':'Observed during current trial, available after task, not before',
        'note_selection':'High-pitch/melody performer using PartPerformed (S128 after 5 metronome or S4)',
        'no_final_external_holdout':True,'exploratory':True},indent=2))
    print('\nBEHAVIOR + AUDITORY ERP HELD-OUT TEST RESULTS (lower MAE better)')
    print(table.round(4).to_string(index=False))
    print('\nSaved:',output)
    return table,results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mx=parser.add_mutually_exclusive_group(required=True)
    mx.add_argument('--pair',type=int)
    mx.add_argument('--all',action='store_true')
    mx.add_argument('--evaluate',action='store_true')
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--force',action='store_true')
    args=parser.parse_args()
    root=args.root.resolve()
    if args.evaluate:
        frame,groups=load_features_targets(root)
        print(f'Loaded {len(frame)} trials, {frame.pair.nunique()} independent pairs')
        print(f'Feature counts: { {k:len(v) for k,v in groups.items()} }')
        run_cv(frame,groups,root/OUT)
    else:
        pairs=PAIRS if args.all else (args.pair,)
        for pair in pairs:
            extract_pair(root,pair,force=args.force)


if __name__=='__main__':
    main()
