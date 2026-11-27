#!/usr/bin/env python3
"""Read-only quality, geometry and pre-pooling diagnostics for NeuroSync CBraMod.

No model refit, no train/test tuning, and no target-derived feature selection.
`--audit` uses previously cached per-trial 200D person embeddings and metadata.
`--structure` selectively re-encodes a few QC-approved windows to inspect 27x4x200
activations BEFORE channel/patch pooling, without replacing cached features.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

import cbramod_frozen_v01 as frozen

VERSION='1.0.0'
OUT=Path('outputs/modeling/cbramod_diagnostics_v01')


def safe_corr(a,b):
    a=np.asarray(a,float); b=np.asarray(b,float)
    if len(a)<3 or not np.isfinite(a).all() or not np.isfinite(b).all(): return float('nan')
    if np.std(a)<1e-12 or np.std(b)<1e-12: return float('nan')
    return float(np.corrcoef(a,b)[0,1])


def cosine_rows(a,b):
    a=np.asarray(a,float);b=np.asarray(b,float)
    if a.shape!=b.shape or a.ndim!=2: raise ValueError('Expected equal 2D feature matrices')
    den=np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)
    return np.divide(np.sum(a*b,axis=1),den,out=np.full(len(a),np.nan),where=den>1e-12)


def robust_outlier_distance(z):
    """Robust L2 distance in ORIGINAL embedding space (not a predictive score)."""
    z=np.asarray(z,float)
    center=np.median(z,axis=0)
    distances=np.linalg.norm(z-center,axis=1)
    med=np.median(distances)
    mad=np.median(np.abs(distances-med))
    return distances, np.zeros_like(distances) if mad<1e-12 else (distances-med)/(1.4826*mad)


def load_caches(root:Path, *, pairs=None, verify_sources=True, verify_checkpoint=True):
    """Join cached keys and QC bookkeeping. Original OOF labels are not needed."""
    if pairs is None: pairs=frozen.PAIRS
    rows=[]; A=[];B=[]; channels=None; digest=None
    for pair in pairs:
        base=root/frozen.BASE/f'sub-{pair:02d}'
        file=base/'embeddings.npz'; done=base/'complete.json'
        if not file.is_file() or not done.is_file(): raise FileNotFoundError(f'Missing pair cache: {file} or {done}')
        info=json.loads(done.read_text())
        with np.load(file,allow_pickle=False) as z:
            trial=np.asarray(z['trial'],int)
            p=np.asarray(z['pair'],int)
            a=np.asarray(z['embedding_A'],float)
            b=np.asarray(z['embedding_B'],float)
            count=np.asarray(z['n_nonoverlap'],int)
            c=z['channel_names'].astype(str).tolist()
            d=str(np.asarray(z['pretrained_checkpoint_sha256']).item())
        if len(trial)==0 or len(trial)!=len(set(trial)) or not np.all(p==pair):
            raise ValueError(f'Duplicate or incorrect pair/trial identifiers: {pair}')
        if a.shape!=(len(trial),200) or b.shape!=a.shape or count.shape!=(len(trial),):
            raise ValueError(f'Malformed 200D cache: {pair}')
        if not (np.isfinite(a).all() and np.isfinite(b).all() and (count>=1).all()):
            raise ValueError(f'Nonfinite features or no windows: {pair}')
        if len(c)!=27 or len(set(c))!=27: raise ValueError('Invalid channel names')
        if channels is None: channels=c
        if c!=channels: raise ValueError('Channel ordering changed between dyads')
        if digest is None: digest=d
        if d!=digest or info.get('checkpoint_sha256')!=digest:
            raise ValueError('Checkpoint digest mismatch between cached data and provenance')
        if int(info.get('pair',-1))!=pair or int(info.get('n_trials',-1))!=len(trial):
            raise ValueError('Cache provenance pair/trial mismatch')
        if int(info.get('n_nonoverlap_windows',-1))!=int(count.sum()):
            raise ValueError('Cache provenance windows count mismatch')
        qc_flagged=int(info.get('windows_above_100uv_pre_resampling',-1))
        if not 0<=qc_flagged<=count.sum(): raise ValueError('Invalid flagged windows count')
        if verify_sources:
            source=root/f'outputs/preprocessing/sub-{pair:02d}/aligned_windows.npz'
            metadata=root/f'outputs/preprocessing/sub-{pair:02d}/window_metadata.csv'
            for path in (source,metadata):
                if not path.is_file(): raise FileNotFoundError(path)
            expected=frozen._signature(source,metadata,d,code=Path(frozen.__file__))
            if info.get('source_signature')!=expected:
                raise ValueError(f'Stale embedding cache for pair {pair:02d}: source/code signature differs. '
                                 'Do not ignore this mismatch or silently re-extract.')
        rows.extend({'pair':int(pair),'trial':int(t),'n_windows':int(k),
                     'flagged_windows_pair':qc_flagged,'total_windows_pair':int(count.sum()),
                     'flag_fraction_pair':qc_flagged/int(count.sum())} for t,k in zip(trial,count))
        A.append(a);B.append(b)
    if verify_checkpoint:
        ckpt=root/'external/CBraMod/pretrained_weights/pretrained_weights.pth'
        if not ckpt.is_file() or frozen.sha256(ckpt)!=digest:
            raise ValueError('Current checkpoint hash does not match cached features')
    keys=pd.DataFrame(rows)
    if keys[['pair','trial']].duplicated().any(): raise ValueError('Duplicate cache keys')
    return keys,np.concatenate(A,axis=0),np.concatenate(B,axis=0),digest


def validate_oof_alignment(keys:pd.DataFrame,oof:pd.DataFrame):
    for col in ('pair','trial','rating_A','rating_B','behavior_self_A','behavior_self_B','condition_behavior_A','condition_behavior_B'):
        if col not in oof: raise ValueError(f'Expected historical OOF column: {col}')
    if oof[['pair','trial']].duplicated().any() or oof[['pair','trial']].isna().any().any():
        raise ValueError('Duplicate/NA historical OOF keys')
    keyset=set(map(tuple,keys[['pair','trial']].to_numpy(int)))
    oldset=set(map(tuple,oof[['pair','trial']].to_numpy(int)))
    if keyset!=oldset: raise ValueError(f'History and cache trial keys differ: missing={len(keyset-oldset)} extra={len(oldset-keyset)}')
    merged=keys[['pair','trial']].merge(oof,on=['pair','trial'],how='left',validate='one_to_one',sort=False)
    if merged.isna().any().any():
        # Optional old columns may legitimately contain NaNs; key target/prediction columns cannot.
        needed=['rating_A','rating_B','behavior_self_A','behavior_self_B','condition_behavior_A','condition_behavior_B']
        if merged[needed].isna().any().any():raise ValueError('Missing historical OOF labels/predictions')
    if 'fold' in merged and (merged.groupby('pair').fold.nunique()!=1).any():
        raise ValueError('Historical OOF fold splits a dyad')
    return merged


def pair_control(keys,a,b,*,shifts=10):
    """Compare same-trial A/B similarity with *within-dyad other-trial* controls.

    Global mean centering is UNSUPERVISED, purely descriptive, not downstream CV.
    Do not interpret a positive difference as neural coupling; shared stimulus may do it.
    """
    zmean=np.vstack([a,b]).mean(axis=0)
    u=a-zmean;v=b-zmean
    rows=[]
    for pair,ix in keys.groupby('pair',sort=True).indices.items():
        ix=np.asarray(ix,int)
        if len(ix)<2: raise ValueError('Need >=2 trials per pair for shuffling')
        actual=cosine_rows(u[ix],v[ix]); ref=[]
        for shift in range(1,min(shifts,len(ix)-1)+1):
            ref.extend(cosine_rows(u[ix],np.roll(v[ix],shift,axis=0)).tolist())
        ref=np.asarray(ref,float)
        rows.append({'pair':int(pair),'n_trials':len(ix),
                     'actual_cosine_mean':float(np.nanmean(actual)),
                     'shifted_cosine_mean':float(np.nanmean(ref)),
                     'delta_actual_minus_shifted':float(np.nanmean(actual)-np.nanmean(ref)),
                     'undefined_actual_cosines':int(np.isnan(actual).sum())})
    return pd.DataFrame(rows)


def geometry_metrics(a,b):
    z=np.vstack([a,b]);center=z.mean(axis=0)
    x=z-center
    # Low-dimensional, label-free PCA diagnostics; high dimensionality collapse is descriptive only.
    s=np.linalg.svd(x,compute_uv=False)
    eigen=s*s
    if eigen.sum()<1e-20: raise ValueError('Nearly constant embeddings; cannot calculate spectrum')
    frac=eigen/eigen.sum(); eff=float(np.exp(-np.sum(frac[frac>0]*np.log(frac[frac>0]))))
    return {'n_people_trials':len(z),'feature_dim':z.shape[1],
            'explained_variance_PC1':float(frac[0]),
            'explained_variance_top_5':float(frac[:5].sum()),
            'explained_variance_top_10':float(frac[:10].sum()),
            'explained_variance_top_20':float(frac[:20].sum()),
            'effective_rank_entropy':eff,
            'raw_pooled_embedding_L2_mean':float(np.linalg.norm(z,axis=1).mean()),
            'raw_pooled_embedding_L2_median':float(np.median(np.linalg.norm(z,axis=1)))}


def variance_by_pair(keys,a,b):
    z=np.stack([a,b],axis=1).reshape(-1,200)
    group=np.repeat(keys.pair.to_numpy(int),2)
    center=z.mean(axis=0); total=float(np.mean(np.sum((z-center)**2,axis=1)))
    between=0.0
    for p in np.unique(group):
        zp=z[group==p]
        between+=len(zp)*float(np.sum((zp.mean(axis=0)-center)**2))
    between/=len(z)
    return {'total_trace_variance':total,'pair_mean_between_variance':between,
            'within_pair_variance':total-between,
            'fraction_variance_between_pairs':between/total if total>0 else float('nan')}


def per_trial_stats(keys,a,b):
    e=np.stack([a,b],axis=1).reshape(-1,200)
    distances,z_scores=robust_outlier_distance(e)
    own_dist=np.linalg.norm(a-b,axis=1)
    centered=np.vstack((a,b)).mean(axis=0)
    sim=cosine_rows(a-centered,b-centered)
    out=keys.copy()
    out['norm_A']=np.linalg.norm(a,axis=1)
    out['norm_B']=np.linalg.norm(b,axis=1)
    out['a_b_euclidean_distance']=own_dist
    out['a_b_centered_cosine']=sim
    out['outlier_z_A']=z_scores[::2]
    out['outlier_z_B']=z_scores[1::2]
    out['max_outlier_z']=np.maximum(out.outlier_z_A,out.outlier_z_B)
    return out


def summarize_pairs(trials):
    return (trials.groupby('pair',sort=True).agg(
        n_trials=('trial','size'),total_windows=('n_windows','sum'),
        min_windows_per_trial=('n_windows','min'),
        median_windows_per_trial=('n_windows','median'),
        one_window_trials=('n_windows',lambda x:int((x==1).sum())),
        flagged_windows=('flagged_windows_pair','first'),
        flagged_fraction=('flag_fraction_pair','first'),
        median_norm_A=('norm_A','median'),median_norm_B=('norm_B','median'),
        median_A_B_distance=('a_b_euclidean_distance','median'),
        median_max_outlier_z=('max_outlier_z','median')
    ).reset_index())


def explorative_errors(keys, oof_path:Path, *, pair_qc):
    if not oof_path.is_file(): return None,None
    oof=pd.read_csv(oof_path)
    merged=validate_oof_alignment(keys,oof)
    pairs=[]
    candidates={'behavior_only':'condition_behavior', 'riemannian_self':'behavior_self'}
    for pair,df in merged.groupby('pair',sort=True):
        d={'pair':int(pair),'n_trials':len(df)}
        for label,prefix in candidates.items():
            if f'{prefix}_A' not in df: continue
            err=np.abs(df.rating_A-df[prefix+'_A'])+np.abs(df.rating_B-df[prefix+'_B'])
            d[f'MAE_{label}']=float(err.mean()/2)
        pairs.append(d)
    errors=pd.DataFrame(pairs).merge(pair_qc,on='pair',validate='one_to_one')
    corrs=[]
    features=['total_windows','one_window_trials','flagged_fraction','median_max_outlier_z']
    losses=[c for c in errors if c.startswith('MAE_')]
    for feature in features:
        for loss in losses:
            x=errors[feature].rank().to_numpy(float)
            y=errors[loss].rank().to_numpy(float)
            corrs.append({'qc_variable':feature,'error_variable':loss,
                          'spearman_r_descriptive':safe_corr(x,y),'n_pairs':len(errors)})
    return errors,pd.DataFrame(corrs)


def audit(root:Path, output:Path, *, pairs=None, require_history=True):
    keys,a,b,ckpt=load_caches(root,pairs=pairs)
    if pairs is None and (len(keys)!=1198 or keys.pair.nunique()!=30):
        raise ValueError(f'Canonical QC cohort mismatch: {len(keys)} trials from {keys.pair.nunique()} pairs')
    trials=per_trial_stats(keys,a,b)
    qc=summarize_pairs(trials)
    sims=pair_control(keys,a,b)
    geom=geometry_metrics(a,b)
    geom.update(variance_by_pair(keys,a,b))
    geom.update({'checkpoint_sha256':ckpt,'version':VERSION,'n_pairs':keys.pair.nunique(),
                 'n_trials':len(keys),'n_one_window_trials':int((keys.n_windows==1).sum()),
                 'n_total_windows':int(keys.n_windows.sum()),
                 'n_flagged_windows_pair_sum':int(qc.flagged_windows.sum()),
                 'mean_actual_minus_within_pair_shift_cosine':float(sims.delta_actual_minus_shifted.mean())})
    # Diagnostic error correlations are posthoc only; OOF scores are never features or training targets here.
    old=root/'outputs/modeling/individual_riemannian_v01/oof_individual_predictions.csv'
    if require_history and not old.is_file(): raise FileNotFoundError(f'Cannot audit existing OOF predictions: {old}')
    errs,corrs=explorative_errors(keys,old,pair_qc=qc) if old.is_file() else (None,None)
    if errs is not None:
        new=root/'outputs/modeling/cbramod_individual_v02/oof_individual_predictions.csv'
        if new.is_file():
            t=validate_oof_alignment(keys,pd.read_csv(new))
            historic=validate_oof_alignment(keys,pd.read_csv(old))
            for label in ('rating_A','rating_B'):
                if not np.allclose(t[label],historic[label],atol=1e-8,rtol=0):
                    raise ValueError(f'New CBraMod and historic Riemannian OOF {label} do not match')
            if 'fold' in t and 'fold' in historic and not np.array_equal(t.fold.to_numpy(int),historic.fold.to_numpy(int)):
                raise ValueError('New CBraMod and historic Riemannian OOF folds differ')
            for name in ('behavior_self','condition_self'):
                rows=[]
                for pair,df in t.groupby('pair'):
                    v=((df.rating_A-df[name+'_A']).abs()+(df.rating_B-df[name+'_B']).abs()).mean()/2
                    rows.append({'pair':int(pair),f'MAE_CBraMod_{name}':float(v)})
                errs=errs.merge(pd.DataFrame(rows),on='pair',validate='one_to_one')
            # Recalculate the descriptive Spearman associations including CBraMod OOF.
            for feature in ['total_windows','one_window_trials','flagged_fraction','median_max_outlier_z']:
                for loss in ('MAE_CBraMod_behavior_self','MAE_CBraMod_condition_self'):
                    corrs=pd.concat([corrs,pd.DataFrame([{'qc_variable':feature,'error_variable':loss,
                        'spearman_r_descriptive':safe_corr(errs[feature].rank(),errs[loss].rank()),
                        'n_pairs':len(errs)}])],ignore_index=True)
    output.mkdir(parents=True,exist_ok=True)
    trials.to_csv(output/'trial_embedding_diagnostics.csv',index=False)
    qc.to_csv(output/'pair_quality_diagnostics.csv',index=False)
    sims.to_csv(output/'same_trial_vs_shifted_similarity.csv',index=False)
    trials.sort_values('max_outlier_z',ascending=False).head(30).to_csv(output/'top_embedding_outliers.csv',index=False)
    (output/'embedding_geometry.json').write_text(json.dumps(geom,indent=2))
    if errs is not None:
        errs.to_csv(output/'pair_errors_exploratory.csv',index=False)
        corrs.to_csv(output/'qc_error_correlations_exploratory.csv',index=False)
    (output/'REPORT.md').write_text(
        '# CBraMod frozen embedding audit (descriptive, not an evaluation)\n\n'
        f'- Canonical trials: **{len(keys)}** across **{keys.pair.nunique()}** dyads.\n'
        f'- Checkpoint SHA-256: `{ckpt}`. Source signatures verified.\n'
        f'- QC-approved nonoverlap windows: **{int(keys.n_windows.sum())}**; '
        f'one-window trials: **{int((keys.n_windows==1).sum())}**.\n'
        f'- >100uV windows (per-pair pre-resampling diagnostic): **{int(qc.flagged_windows.sum())}** '
        f'of {int(keys.n_windows.sum())}. These windows were not excluded.\n'
        f'- PCA first-component variance share: **{geom["explained_variance_PC1"]:.3f}**; '
        f'effective rank: **{geom["effective_rank_entropy"]:.1f}** of 200.\n'
        f'- Fraction of pooled embedding variance associated with dyad means: '
        f'**{geom["fraction_variance_between_pairs"]:.3f}**. This does not establish person identification.\n'
        f'- Same-trial A/B cosine minus within-pair shifted trial cosine '
        f'(pair average): **{geom["mean_actual_minus_within_pair_shift_cosine"]:.4f}**. '
        'This difference can reflect shared sensory input or task events, not neural coupling.\n\n'
        '## Interpretation boundaries\n\n'
        '- Cached 200D trial embeddings have ALREADY been averaged across windows, channels and 1s patches. '
        'They cannot identify how much useful task signal was discarded by pooling. '
        'Run `--structure` to inspect pre-pooling activation energy on a fixed QC sample.\n'
        '- Activation variance BEFORE pooling is not necessarily useful information; it can be noise. '
        'No supervised pooling alternatives, model selection or hypothesis testing are done here.\n'
        '- Pair-wise correlations between EEG quality and held-out errors (if files present) are '
        'posthoc exploratory associations on only 30 dyads. Do not interpret them as causal evidence.\n'
        '- The frozen CBraMod vs. Riemannian predictive comparison belongs to earlier CV reports. '
        'This audit does not add independent test participants.\n')
    print('\nCBRAMOD FROZEN EMBEDDING AUDIT (DESCRIPTIVE ONLY)')
    print(f'Pairs: {keys.pair.nunique()} | trials: {len(keys)} | windows: {keys.n_windows.sum()} '
          f'| 1-window trials: {(keys.n_windows==1).sum()}')
    print(f'Flagged >100uV windows: {qc.flagged_windows.sum()} | effective rank: {geom["effective_rank_entropy"]:.1f}/200')
    print(f'Between-pair embedding variance fraction: {geom["fraction_variance_between_pairs"]:.3f}')
    print(f'Same-trial minus within-pair shifted cosine: {geom["mean_actual_minus_within_pair_shift_cosine"]:.4f}')
    print('Saved:',output)
    return trials,qc,sims,geom


def decompose_prepooling(activations:np.ndarray):
    """Exact two-way channel x temporal patch energy decomposition, per sample.

    X is [n_samples,27,4,200]. Variance energy not task-relevance or information.
    """
    x=np.asarray(activations,float)
    if x.ndim!=4 or x.shape[1:]!=(27,4,200) or not np.isfinite(x).all():
        raise ValueError(f'Expected finite [N,27,4,200] prepool activations, got {x.shape}')
    mean=x.mean(axis=(1,2),keepdims=True)
    ch=x.mean(axis=2,keepdims=True)-mean
    tm=x.mean(axis=1,keepdims=True)-mean
    interaction=x-mean-ch-tm
    total=np.mean(np.sum((x-mean)**2,axis=-1),axis=(1,2))
    spatial=np.mean(np.sum(ch*ch,axis=-1),axis=(1,2))
    temporal=np.mean(np.sum(tm*tm,axis=-1),axis=(1,2))
    residue=np.mean(np.sum(interaction*interaction,axis=-1),axis=(1,2))
    if not np.allclose(total,spatial+temporal+residue,atol=1e-6,rtol=1e-6):
        raise AssertionError('Activation ANOVA decomposition does not sum')
    rows=[]
    for i in range(len(x)):
        t=float(total[i]); v=float(np.linalg.norm(mean[i].reshape(-1)))
        rows.append({'pooled_embedding_norm':v,'activation_deviation_RMS':float(np.sqrt(max(t,0))),
                     'total_energy_per_channel_patch':t,
                     'spatial_fraction':float(spatial[i]/t) if t>1e-15 else 0.,
                     'temporal_fraction':float(temporal[i]/t) if t>1e-15 else 0.,
                     'spatial_temporal_interaction_fraction':float(residue[i]/t) if t>1e-15 else 0.,
                     'pooled_dim':x.shape[-1]})
    return pd.DataFrame(rows)


def structure(root:Path,output:Path,*,pairs=(1,7,25),max_windows_per_pair=8,device='cpu',batch_size=2):
    if max_windows_per_pair<1: raise ValueError('Need positive max_windows_per_pair')
    if any(p not in frozen.PAIRS for p in pairs): raise ValueError('Unknown/excluded dyad')
    if len(set(pairs))!=len(pairs): raise ValueError('Duplicate pair IDs')
    model,dev,digest=frozen.load_frozen_encoder(root,device)
    import torch
    rows=[]
    for pair in pairs:
        cache=root/frozen.BASE/f'sub-{pair:02d}/embeddings.npz'
        meta_path=root/f'outputs/preprocessing/sub-{pair:02d}/window_metadata.csv'
        source=root/f'outputs/preprocessing/sub-{pair:02d}/aligned_windows.npz'
        target=root/f'outputs/connectivity/sub-{pair:02d}/trial_targets.csv'
        if not all(p.is_file() for p in (cache,meta_path,source,target)):
            raise FileNotFoundError(f'Input file absent for pair {pair:02d}')
        meta=pd.read_csv(meta_path)
        ids=set(pd.read_csv(target).trial.astype(int))
        with np.load(cache,allow_pickle=False) as saved:
            cached_digest=str(np.asarray(saved['pretrained_checkpoint_sha256']).item())
            cache_trials=saved['trial'].astype(int).tolist()
        done_path=root/frozen.BASE/f'sub-{pair:02d}/complete.json'
        if not done_path.is_file():raise FileNotFoundError(done_path)
        info=json.loads(done_path.read_text())
        if info.get('checkpoint_sha256')!=digest or cached_digest!=digest:
            raise ValueError(f'Structure probe/cache checkpoint mismatch for pair {pair:02d}')
        if info.get('source_signature')!=frozen._signature(source,meta_path,digest,code=Path(frozen.__file__)):
            raise ValueError(f'Structure probe/cache source mismatch for pair {pair:02d}')
        with np.load(source,allow_pickle=False) as z:
            fs,_,selected=frozen.validate_eeg_metadata(z,meta,ids)
            if set(selected)!=set(cache_trials):raise ValueError('Structure probe trial IDs do not match frozen cache')
            trials=sorted(selected)
            # Select uniformly spaced TRIALS, not simply the earliest continuous windows.
            ix=np.unique(np.linspace(0,len(trials)-1,min(max_windows_per_pair,len(trials)),dtype=int))
            trial_ids=[trials[i] for i in ix]
            windows=z['eeg'][np.array([selected[t][0] for t in trial_ids],int)]
            batch=frozen.prep_batch(windows,fs)
        results=[]
        with torch.inference_mode():
            for start in range(0,len(batch),batch_size):
                x=torch.from_numpy(np.ascontiguousarray(batch[start:start+batch_size])).to(dev)
                y=model(x).float().cpu().numpy()
                if y.shape!=(len(x),27,4,200): raise ValueError(f'Unexpected prepool shape: {y.shape}')
                results.append(y)
        arr=np.concatenate(results,axis=0)
        if not np.isfinite(arr).all(): raise ValueError('Nonfinite pretrained activation')
        stats=decompose_prepooling(arr)
        for i,tid in enumerate(trial_ids):
            for j,person in enumerate(('A','B')):
                r=stats.iloc[2*i+j].to_dict()
                r.update({'pair':pair,'trial':tid,'person':person,'window_data_index':int(selected[tid][0]),
                          'window_peak_abs_uV':float(np.max(np.abs(windows[i,j]))*1e6),
                          'over_100uV_in_sample':bool(np.any(np.abs(windows[i,j])>100e-6))})
                rows.append(r)
        print(f'Pair {pair:02d}: examined {len(trial_ids)} pre-pooling windows x 2 persons',flush=True)
    result=pd.DataFrame(rows)
    summary=(result.groupby(['pair','person']).agg(n_windows=('trial','size'),
        spatial_fraction_median=('spatial_fraction','median'),
        temporal_fraction_median=('temporal_fraction','median'),
        interaction_fraction_median=('spatial_temporal_interaction_fraction','median'),
        activation_deviation_RMS_median=('activation_deviation_RMS','median'),
        pooled_norm_median=('pooled_embedding_norm','median'),
        peak_abs_uV_median=('window_peak_abs_uV','median'),
        n_over_100uV=('over_100uV_in_sample','sum')).reset_index())
    output.mkdir(parents=True,exist_ok=True)
    result.to_csv(output/'sampled_prepool_activations.csv',index=False)
    summary.to_csv(output/'sampled_prepool_summary.csv',index=False)
    (output/'prepool_run_info.json').write_text(json.dumps({
        'version':VERSION,'checkpoint_sha256':digest,'sampled_pairs':list(pairs),
        'max_windows_per_pair':max_windows_per_pair,'device':device,
        'rule':'Evenly spaced trial IDs, first deterministic nonoverlap QC-approved 4s window per trial',
        'inference':'Frozen CBraMod, 27x4x200 pre-pooling features, train/eval mode disabled (eval only)',
        'limitation':'Activation energy decomposes spatial/temporal variation but not predictive signal. '
            'Selected subset is not a representative sample without separate sampling analysis.'},indent=2))
    (output/'STRUCTURE_REPORT.md').write_text(
        '# CBraMod pre-pooling activation decomposition (descriptive subset)\n\n'
        f'Sampled {len(result)//2} nonoverlapping 4-second windows from {len(pairs)} pairs; '
        f'each yields A and B [27 channels, 4 patches, 200 hidden dimensions].\n\n'
        'For each window/person, total channel×patch variation is exactly partitioned '
        'into channel main effect, patch main effect, and channel×patch interaction. '
        'Pooling eliminates all these variations from the stored 200D mean, '
        '**but it is unknown whether any of them predicts joint agency**. '
        'No nested CV, prediction, or feature selection was done here.\n\n'
        'Inspect `sampled_prepool_summary.csv`. '
        'If spatial/temporal variation is sizable, a preregistered, low-capacity pooling '
        'experiment with independent validation could be proposed later.\n')
    print('\nPRE-POOL CBraMod SAMPLE (NOT PREDICTIVE EVALUATION)')
    print(summary.round(4).to_string(index=False))
    print('Saved:',output)
    return result,summary


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--audit',action='store_true',help='Read existing 30-pair trial embedding caches')
    g.add_argument('--structure',action='store_true',help='Recompute only a few prepool windows')
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--pairs',type=int,nargs='+',default=[1,7,25],help='Structure mode only, default 1 7 25')
    p.add_argument('--max-windows-per-pair',type=int,default=8)
    p.add_argument('--device',choices=('cpu','mps','cuda'),default='cpu')
    p.add_argument('--batch-size',type=int,default=2)
    args=p.parse_args(argv)
    root=args.root.expanduser().resolve()
    output=root/OUT
    if args.audit:
        if args.pairs!=[1,7,25] or args.max_windows_per_pair!=8:
            p.error('--pairs and --max-windows-per-pair are meaningful for --structure only')
        audit(root,output)
    else:
        if args.batch_size<1:p.error('batch size must be positive')
        structure(root,output,pairs=tuple(args.pairs),max_windows_per_pair=args.max_windows_per_pair,
                  device=args.device,batch_size=args.batch_size)


if __name__=='__main__':
    main()
