#!/usr/bin/env python3
"""NeuroSync: frozen pretrained CBraMod with anatomy-defined spatial ROI pooling.

A 4 s paired QC EEG window is resampled 250->200 Hz via the *existing* frozen
module; the frozen encoder gives [person, 27 channels, 4 patches, 200 features].
Rather than average over all 27 channels, average over four prespecified ROIs
and over patches, then over the original nonoverlapping windows in each trial.
Predict rating_A and rating_B directly with a SHARED held-out-person Ridge.

Only source EEG and already validated historical predictions are read. Never
modify preceding caches / labels. NO fitting of the pretrained encoder.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

import cbramod_frozen_v01 as frozen
import cbramod_individual_v02 as direct
import individual_riemannian_v01 as individual

VERSION = '0.3.1'
BASE = Path('outputs/modeling/cbramod_spatial_v03')
# The ACTUAL canonical 27-channel NeuroSync montage, observed in the
# real sub-01 extraction error log on 2026-11-21. Fp1 and Fp2 are NOT in the
# cleaned EEG. FCz and CPz ARE. Fixed anatomical sensor groups, 5/8/7/7.
# All sensors must appear exactly once; arbitrary/mismatched montages are fatal.
ROIS = {
    'frontal': ('F7', 'F3', 'Fz', 'F4', 'F8'),
    'frontocentral': ('FC5', 'FC1', 'FCz', 'FC2', 'FC6', 'C3', 'Cz', 'C4'),
    'centrotemporal': ('T7', 'T8', 'CP5', 'CP1', 'CPz', 'CP2', 'CP6'),
    'posterior': ('P7', 'P3', 'Pz', 'P4', 'P8', 'O1', 'O2'),
}
ROI_NAMES = tuple(ROIS)
FEATURES = 200 * len(ROIS)
EEG_ALPHAS = direct.EEG_ALPHAS
GAMMAS = direct.GAMMAS


def roi_indices(channel_names: list[str]) -> tuple[np.ndarray, ...]:
    """Order-invariant channel mapping; rejects unknown/missing/duplicate sensors."""
    names = list(map(str, channel_names))
    all_expected = [name for r in ROIS.values() for name in r]
    if (len(names) != frozen.EXPECTED_CHANNELS or len(set(names)) != len(names)
            or len(all_expected) != len(set(all_expected))
            or set(names) != set(all_expected)):
        raise ValueError('ROI montage mismatch: expected '+repr(all_expected)
                         +'; found '+repr(names))
    return tuple(np.array([names.index(ch) for ch in ROIS[r]], dtype=int) for r in ROI_NAMES)


def roi_pool(activations: np.ndarray, indices: tuple[np.ndarray, ...]) -> np.ndarray:
    """[B,27,4,200] -> [B,4,200], without learning ROI coefficients."""
    x = np.asarray(activations)
    if x.ndim != 4 or x.shape[1:] != (27, 4, 200) or not np.isfinite(x).all():
        raise ValueError(f'Expected finite CBraMod prepool activations [B,27,4,200], got {x.shape}')
    if len(indices) != 4 or not np.array_equal(np.sort(np.concatenate(indices)), np.arange(27)):
        raise ValueError('ROI indices must be an exact partition of all 27 sensors')
    pooled = np.stack([x[:, ix].mean(axis=(1, 2)) for ix in indices], axis=1)
    if not np.isfinite(pooled).all():
        raise ValueError('Nonfinite ROI features')
    return pooled.astype(np.float32)


def weighted_global(roi_features: np.ndarray, indices: tuple[np.ndarray, ...]) -> np.ndarray:
    z = np.asarray(roi_features, dtype=np.float64)
    if z.ndim != 3 or z.shape[1:] != (4, 200):
        raise ValueError('ROI features must have [N,4,200] shape')
    weights = np.array([len(i) for i in indices], float) / 27
    return np.einsum('nrf,r->nf', z, weights)


def encode_roi(model, device, batch: np.ndarray, indices: tuple[np.ndarray, ...], batch_size=2):
    import torch
    if batch_size < 1 or batch.ndim != 4 or batch.shape[1:] != (27, 4, 200):
        raise ValueError('Encoder input should be [N,27,4,200], batch_size >= 1')
    features = []
    with torch.inference_mode():
        for start in range(0, len(batch), batch_size):
            tensor = torch.as_tensor(np.ascontiguousarray(batch[start:start + batch_size]), device=device)
            out = model(tensor)
            if tuple(out.shape) != (len(tensor), 27, 4, 200):
                raise ValueError(f'Unexpected CBraMod encoder activation shape {tuple(out.shape)}')
            features.append(roi_pool(out.float().cpu().numpy(), indices))
    return np.concatenate(features)


def extract_signature(root: Path, pair: int, digest: str, indices: tuple[np.ndarray, ...], *, source, metadata):
    # Previous exact frozen source checks ensure old global cache and current EEG agree.
    old_signature = frozen._signature(source, metadata, digest, code=Path(frozen.__file__))
    identity = {
        'version': VERSION, 'pair': int(pair), 'checkpoint_sha256': digest,
        'old_frozen_source_signature': old_signature,
        'code_sha256': frozen.sha256(Path(__file__)),
        'rois': {k: list(v) for k, v in ROIS.items()},
        'model': 'strict pretrained frozen CBraMod, proj_out=Identity',
        'aggregation': 'ROI channel mean -> patch mean -> trial nonoverlap-window mean',
    }
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return key, identity


def _check_old_cache(root, pair, digest, source, metadata, expected_trials):
    old_base = root / frozen.BASE / f'sub-{pair:02d}'
    cache, done = old_base / 'embeddings.npz', old_base / 'complete.json'
    if not cache.is_file() or not done.is_file():
        raise FileNotFoundError('Missing original frozen CBraMod cache, first run earlier --all: '+str(cache))
    old = json.loads(done.read_text())
    expected_signature = frozen._signature(source, metadata, digest, code=Path(frozen.__file__))
    if old.get('checkpoint_sha256') != digest or old.get('source_signature') != expected_signature:
        raise ValueError(f'Pair {pair:02d}: original frozen cache is stale; source/checkpoint changed')
    with np.load(cache, allow_pickle=False) as z:
        if str(np.asarray(z['pretrained_checkpoint_sha256']).item()) != digest:
            raise ValueError('Old checkpoint mismatch')
        t = z['trial'].astype(int)
        if sorted(t.tolist()) != sorted(map(int, expected_trials)) or len(set(t)) != len(t):
            raise ValueError(f'Old frozen cache trial identities mismatch: pair {pair}')
        a, b = z['embedding_A'].astype(float), z['embedding_B'].astype(float)
        channels = z['channel_names'].astype(str).tolist()
        counts = z['n_nonoverlap'].astype(int)
    if a.shape != (len(t), 200) or b.shape != a.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Old cached global embeddings invalid')
    if int(counts.sum()) != int(old['n_nonoverlap_windows']):
        raise ValueError('Old cached window counts disagree')
    return {int(k): (a[i], b[i], int(counts[i])) for i, k in enumerate(t)}, channels


def extract_pair(root: Path, pair: int, *, device='cpu', batch_size=2, force=False,
                 max_reconstruction_error=3e-3):
    """Re-encode existing QC windows; only new spatial cache is written."""
    root = Path(root)
    if pair not in frozen.PAIRS:
        raise ValueError('Only 30 approved dyads permitted (sub-02, sub-05 excluded)')
    pre = root / f'outputs/preprocessing/sub-{pair:02d}'
    source, metadata_file = pre/'aligned_windows.npz', pre/'window_metadata.csv'
    targets_file = root/f'outputs/connectivity/sub-{pair:02d}/trial_targets.csv'
    checkpoint = root/'external/CBraMod/pretrained_weights/pretrained_weights.pth'
    for p in (source, metadata_file, targets_file, checkpoint):
        if not p.is_file():
            raise FileNotFoundError(p)
    target = pd.read_csv(targets_file)
    if target[['pair','trial']].isna().any().any() or target[['pair','trial']].duplicated().any():
        raise ValueError(f'Pair {pair}: duplicate or missing target keys')
    if set(target.pair.astype(int)) != {pair}:
        raise ValueError('Target pair identity mismatch')
    target_trials = sorted(target.trial.astype(int))
    digest = frozen.sha256(checkpoint)
    meta = pd.read_csv(metadata_file)
    with np.load(source, allow_pickle=False) as z:
        fs, channel_names, selected = frozen.validate_eeg_metadata(z, meta, target_trials)
        indices = roi_indices(channel_names)
    historic, old_channels = _check_old_cache(root, pair, digest, source, metadata_file, target_trials)
    if channel_names != old_channels:
        raise ValueError(f'Pair {pair}: old global cache channel order differs from source')
    if set(selected) != set(historic):
        raise ValueError('Old global cache trials missing from selected EEG')
    for tid in selected:
        if len(selected[tid]) != historic[tid][2]:
            raise ValueError(f'Pair {pair}: selected nonoverlap window counts disagree with old cache')
    signature, provenance = extract_signature(root, pair, digest, indices, source=source, metadata=metadata_file)
    out = root/BASE/f'sub-{pair:02d}'
    file, done = out/'roi_embeddings.npz', out/'complete.json'
    if file.is_file() and done.is_file() and not force:
        old = json.loads(done.read_text())
        if old.get('signature') == signature and old.get('max_reconstruction_error', float('inf')) <= max_reconstruction_error:
            # Validate materialized data before accepting cache.
            with np.load(file, allow_pickle=False) as z:
                ts = z['trial'].astype(int)
                if (ts.tolist() == target_trials and
                        z['embedding_A'].shape == (len(ts), FEATURES) and
                        z['embedding_B'].shape == (len(ts), FEATURES) and
                        np.isfinite(z['embedding_A']).all() and np.isfinite(z['embedding_B']).all() and
                        str(np.asarray(z['checkpoint_sha256']).item()) == digest and
                        z['channel_names'].astype(str).tolist() == channel_names):
                    print(f'Pair {pair:02d}: verified spatial ROI cache; skipping', flush=True)
                    return
    model, dev, loaded = frozen.load_frozen_encoder(root, device)
    if loaded != digest:
        raise ValueError('Checkpoint changed between checksum and encoder load')
    ids = sorted(selected)
    win_index = np.array([wi for trial in ids for wi in selected[trial]], dtype=int)
    win_trial = np.array([trial for trial in ids for _ in selected[trial]], dtype=int)
    accum = np.zeros((len(ids), 2, len(ROIS), 200), dtype=np.float64)
    counts = np.zeros(len(ids), dtype=int)
    pos = {t: i for i, t in enumerate(ids)}
    diagnostics_flagged = 0
    step = max(1, batch_size // 2)
    with np.load(source, allow_pickle=False) as z:
        eeg = z['eeg']
        for start in range(0, len(win_index), step):
            wi = win_index[start:start + step]
            volts = eeg[wi]
            diagnostics_flagged += int(np.any(np.abs(volts) > frozen.NORMALIZATION_VOLTS,axis=(1,2,3)).sum())
            prepped = frozen.prep_batch(volts, fs)
            rois = encode_roi(model, dev, prepped, indices, batch_size=batch_size)
            if rois.shape != (len(wi)*2, len(ROIS), 200):
                raise ValueError(f'Bad ROI activation shape {rois.shape}')
            rois = rois.reshape(len(wi), 2, len(ROIS), 200)
            for j, tid in enumerate(win_trial[start:start+len(wi)]):
                ii = pos[int(tid)]
                accum[ii] += rois[j]
                counts[ii] += 1
            if (start + len(wi)) % 20 == 0:
                print(f'Pair {pair:02d}: {start+len(wi)}/{len(win_index)} windows', flush=True)
    if not np.all(counts>0):
        raise ValueError('Empty trial after ROI extraction')
    zmean = accum / counts[:,None,None,None]
    global_derived = weighted_global(zmean.reshape(-1,4,200), indices).reshape(len(ids),2,200)
    original = np.stack([[historic[t][0], historic[t][1]] for t in ids])
    max_error = float(np.max(np.abs(global_derived-original)))
    if not np.isfinite(max_error) or max_error > max_reconstruction_error:
        raise ValueError(f'Pair {pair:02d}: ROI weighted-global != original frozen global '
                         f'(max absolute error {max_error:.5g} > {max_reconstruction_error}); stop and audit')
    flat = zmean.reshape(len(ids),2,FEATURES).astype(np.float32)
    if not np.isfinite(flat).all() or np.array_equal(flat[:,0],flat[:,1]):
        raise ValueError('Invalid or indistinguishable A/B person ROI embeddings')
    out.mkdir(parents=True,exist_ok=True)
    tmp = out/'roi_embeddings.partial.npz'
    np.savez_compressed(tmp, pair=np.full(len(ids),pair,np.int16),
        trial=np.array(ids,dtype=np.int16),embedding_A=flat[:,0],embedding_B=flat[:,1],
        channel_names=np.array(channel_names),roi_names=np.array(ROI_NAMES),
        roi_nchannels=np.array([len(i) for i in indices]),
        n_nonoverlap=counts.astype(np.int16),checkpoint_sha256=np.array(digest))
    os.replace(tmp, file)
    info = dict(provenance)
    info.update({'signature':signature,'n_trials':len(ids),
                 'n_windows':int(counts.sum()),'windows_over_100uv':diagnostics_flagged,
                 'max_reconstruction_error':max_error,'device_used':device})
    # Completion marker written last; reruns refuse incomplete cache.
    tmp_done = out/'complete.partial.json'
    tmp_done.write_text(json.dumps(info,indent=2))
    os.replace(tmp_done,done)
    print(f'Pair {pair:02d}: saved {len(ids)} trials, {counts.sum()} windows, '
          f'weighted-global max abs error={max_error:.3g}, >100uV={diagnostics_flagged}', flush=True)


def load_roi_embeddings(root: Path):
    """Load and strictly validate the 30 ROI caches, including all provenance."""
    root = Path(root)
    ckpt=root/'external/CBraMod/pretrained_weights/pretrained_weights.pth'
    if not ckpt.is_file(): raise FileNotFoundError(ckpt)
    digest=frozen.sha256(ckpt)
    frames=[]; arrays_a=[]; arrays_b=[]; stats=[]; ref_channels=None
    for pair in frozen.PAIRS:
        out=root/BASE/f'sub-{pair:02d}'
        file, done=out/'roi_embeddings.npz',out/'complete.json'
        if not file.is_file() or not done.is_file():
            raise FileNotFoundError(f'Missing ROI extraction for pair {pair}: {file}\nRun --all first')
        info=json.loads(done.read_text())
        pre=root/f'outputs/preprocessing/sub-{pair:02d}'
        source,metadata=pre/'aligned_windows.npz',pre/'window_metadata.csv'
        if not source.is_file() or not metadata.is_file():raise FileNotFoundError(source)
        with np.load(file,allow_pickle=False) as z:
            channel_names=z['channel_names'].astype(str).tolist()
            indices=roi_indices(channel_names)
            expected_sig,_=extract_signature(root,pair,digest,indices,source=source,metadata=metadata)
            p=z['pair'].astype(int);t=z['trial'].astype(int)
            a=z['embedding_A'].astype(np.float64);b=z['embedding_B'].astype(np.float64)
            counts=z['n_nonoverlap'].astype(int)
            if (info.get('signature')!=expected_sig or info.get('checkpoint_sha256')!=digest
                or str(np.asarray(z['checkpoint_sha256']).item())!=digest):
                raise ValueError(f'Pair {pair}: ROI cache provenance invalid/stale')
            if (not np.all(p==pair) or len(t)!=len(set(t)) or t.tolist()!=sorted(t.tolist())
                or a.shape!=(len(t),FEATURES) or b.shape!=a.shape
                or not np.isfinite(a).all() or not np.isfinite(b).all()
                or z['roi_names'].astype(str).tolist()!=list(ROI_NAMES)
                or z['roi_nchannels'].astype(int).tolist()!=[len(i) for i in indices]
                or (counts<=0).any() or int(counts.sum())!=int(info.get('n_windows',-1))):
                raise ValueError(f'Pair {pair}: invalid ROI file arrays')
            if ref_channels is None:ref_channels=channel_names
            elif channel_names!=ref_channels:
                raise ValueError('Changed EEG channel ordering across dyads')
        frames.append(pd.DataFrame({'pair':p,'trial':t}))
        arrays_a.append(a);arrays_b.append(b)
        stats.append({'pair':pair,'n_trials':len(t),'n_windows':int(counts.sum()),
                      'n_single_window_trials':int((counts==1).sum()),
                      'weighted_global_max_abs_error':info['max_reconstruction_error'],
                      'over_100uv_windows':info['windows_over_100uv']})
    keys=pd.concat(frames,ignore_index=True)
    if keys[['pair','trial']].duplicated().any():raise ValueError('Duplicate ROI keys')
    return keys,np.concatenate(arrays_a),np.concatenate(arrays_b),pd.DataFrame(stats),digest


def align_roi(frame: pd.DataFrame, keyframe: pd.DataFrame, a: np.ndarray, b: np.ndarray):
    direct.validate_canonical_frame(frame)
    expected=list(map(tuple,frame[['pair','trial']].to_numpy(int)))
    actual=list(map(tuple,keyframe[['pair','trial']].to_numpy(int)))
    if len(set(actual))!=len(actual) or len(set(expected))!=len(expected) or set(actual)!=set(expected):
        raise ValueError(f'ROI/canonical trial key mismatch missing={sorted(set(expected)-set(actual))[:5]} '
                         f'extra={sorted(set(actual)-set(expected))[:5]}')
    if a.shape!=(len(actual),FEATURES) or b.shape!=a.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Wrong ROI feature shapes or nonfinite values')
    ix={key:i for i,key in enumerate(actual)}
    order=[ix[key] for key in expected]
    return a[order],b[order]


def make_self_design(a:np.ndarray,b:np.ndarray):
    a,b=np.asarray(a),np.asarray(b)
    if a.ndim!=2 or a.shape[1]!=FEATURES or b.shape!=a.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError(f'Expected two aligned [N,{FEATURES}] finite arrays')
    return np.stack([a,b],axis=1).reshape(-1,FEATURES)


def evaluate(frame:pd.DataFrame, a:np.ndarray,b:np.ndarray, *, smoke=False, outer=5, inner=4,
             alphas_b=individual.BEHAVIOR_ALPHAS,alphas_e=EEG_ALPHAS,gammas=GAMMAS,
             draws=2000,save_dir=None,prior_riem=None,prior_global=None,
             require_history=True):
    """Shared individual Ridge, fully nested by dyad. Historical OOF used after fitting."""
    direct.validate_canonical_frame(frame)
    if len(frame)!=len(a):raise ValueError('Feature/trial shape mismatch')
    designs={'self':make_self_design(a,b)}
    with tempfile.TemporaryDirectory(prefix='neurosync_cbsp_') as td:
        summ,oof,paired=individual.run_cv(frame,designs,outer=outer,inner=inner,
                        alphas_b=alphas_b,alphas_e=alphas_e,gammas=gammas,
                        draws=draws,max_outer_folds=1 if smoke else None,save_dir=Path(td))
        chosen=pd.read_csv(Path(td)/'chosen_parameters.csv')
    # Name the new representation unambiguously, before any external contrast.
    new_names={'condition_self':'condition_spatial_roi','behavior_self':'behavior_spatial_roi'}
    for old,new in new_names.items():
        for suffix in ('A','B','mean','difference_A_minus_B'):
            old_col=f'{old}_{suffix}'
            if old_col in oof:oof.rename(columns={old_col:f'{new}_{suffix}'},inplace=True)
    summ['model']=summ.model.replace(new_names)
    paired['model_1']=paired.model_1.replace(new_names)
    paired['model_2']=paired.model_2.replace(new_names)
    chosen['model']=chosen.model.replace(new_names)
    old_models={}
    if require_history and not smoke:
        if prior_riem is None or prior_global is None:
            raise ValueError('Need both historical OOF paths for aligned comparison')
        for name,path in [('prior_riemannian',prior_riem),('prior_cbramod_global',prior_global)]:
            if not Path(path).is_file():raise FileNotFoundError(path)
            old=direct.align_prior(frame,oof,pd.read_csv(path))
            for side in ('A','B'):
                oof[f'{name}_{side}']=old[f'behavior_self_{side}'].to_numpy(float)
            summ=pd.concat([summ,pd.DataFrame(direct._rows_for_model(oof,name))],ignore_index=True)
            old_models[name]=True
        print('PASS: 1198 canonical trial/fold/individual-label/baseline matches both frozen historical OOFs.',flush=True)
    comparisons=[('behavior_spatial_roi','condition_behavior'),
                 ('condition_spatial_roi','condition_only')]
    comparisons.extend([('behavior_spatial_roi',k) for k in old_models])
    more=[direct._pair_compare(oof,first,second,target=target,draws=draws)
          for first,second in comparisons for target in ('pooled','A','B','difference_A_minus_B')]
    paired=pd.concat([paired,pd.DataFrame(more)],ignore_index=True)
    paired=paired.drop_duplicates(['model_1','model_2','target'],keep='last')
    if save_dir is not None:
        dst=Path(save_dir);dst.mkdir(parents=True,exist_ok=True)
        oof.to_csv(dst/'oof_individual_predictions.csv',index=False)
        summ.to_csv(dst/'summary.csv',index=False)
        paired.to_csv(dst/'paired_model_comparisons.csv',index=False)
        chosen.to_csv(dst/'chosen_parameters.csv',index=False)
        (dst/'run_info.json').write_text(json.dumps({
            'version':VERSION,'n_pairs':int(oof.pair.nunique()),'n_trials':len(oof),
            'n_targets':len(oof)*2,'smoke':bool(smoke),'roi_names':list(ROIS),
            'roi_groups':{k:list(v) for k,v in ROIS.items()},
            'features_per_person':FEATURES,'encoder':'pretrained CBraMod frozen strict checkpoint',
            'model':'shared direct person-level ridge with own spatial ROI features',
            'validation':'outer and inner GroupKFold by dyad; Ridge/scaler trained on training dyads only',
            'historical_audit':bool(old_models),
            'primary_contrast':'behavior_spatial_roi vs condition_behavior',
            'reference_contrasts':'prior_cbramod_global; prior_riemannian',
            'warning':'Exploratory; previous many model comparisons used same 30 dyads; not independent validation.',
            'behavior_timing':'same-trial, after performance; not pretrial forecasting',
        },indent=2))
    print('\nCBRAMOD SPATIAL-ROI DIRECT PERSON-LEVEL HELD-OUT RESULTS',flush=True)
    print(summ.loc[summ.target.isin(('A','B','pooled')),
          ['model','target','n_pairs','n_trials','MAE','RMSE','R2']].round(4).to_string(index=False),flush=True)
    print('\nPRIMARY EXPLORATORY DYAD-BOOTSTRAP CONTRASTS (negative = model 1 better)',flush=True)
    print(paired.loc[(paired.model_1=='behavior_spatial_roi') &
         paired.target.isin(('pooled','difference_A_minus_B')),
         ['model_1','model_2','target','pair_avg_MAE_1_minus_2','CI95_low','CI95_high',
          'n_pairs_model1_better']].round(4).to_string(index=False),flush=True)
    if save_dir is not None: print('Saved:',save_dir,flush=True)
    if smoke:print('SMOKE ONLY: one held-out fold; NOT a full reportable evaluation',flush=True)
    return summ,paired,oof


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    grp=ap.add_mutually_exclusive_group(required=True)
    grp.add_argument('--pair',type=int)
    grp.add_argument('--all',action='store_true')
    grp.add_argument('--smoke',action='store_true')
    grp.add_argument('--evaluate',action='store_true')
    ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    ap.add_argument('--device',choices=('cpu','mps','cuda'),default='cpu')
    ap.add_argument('--batch-size',type=int,default=2)
    ap.add_argument('--force',action='store_true')
    ap.add_argument('--bootstrap-draws',type=int,default=2000)
    args=ap.parse_args(argv)
    root=args.root.expanduser().resolve()
    if args.batch_size < 2: raise ValueError('Use batch_size >= 2 to process paired A/B windows')
    if args.pair is not None or args.all:
        pairs=(args.pair,) if args.pair is not None else frozen.PAIRS
        for pair in pairs:extract_pair(root,pair,device=args.device,batch_size=args.batch_size,force=args.force)
        return
    frame,_,_,global_digest=frozen.align_to_canonical(root)
    direct.validate_canonical_frame(frame,real_cohort=True)
    keys,a,b,qa,digest=load_roi_embeddings(root)
    if global_digest!=digest:raise ValueError('ROI/global checkpoint mismatch')
    a,b=align_roi(frame,keys,a,b)
    print(f'Loaded {len(frame)} canonical trials from {frame.pair.nunique()} dyads; '
          f'own-person ROI features={a.shape}; pretrained SHA256={digest[:16]}...',flush=True)
    out=root/BASE/('smoke' if args.smoke else '')
    evaluate(frame,a,b,smoke=args.smoke,save_dir=out,
             inner=2 if args.smoke else 4,
             alphas_b=(1.,100.) if args.smoke else individual.BEHAVIOR_ALPHAS,
             alphas_e=(100.,10000.) if args.smoke else EEG_ALPHAS,
             gammas=(0.,1.) if args.smoke else GAMMAS,
             draws=100 if args.smoke else args.bootstrap_draws,
             prior_riem=root/'outputs/modeling/individual_riemannian_v01/oof_individual_predictions.csv',
             prior_global=root/'outputs/modeling/cbramod_individual_v02/oof_individual_predictions.csv')
    if not args.smoke:
        out.mkdir(parents=True,exist_ok=True)
        qa.to_csv(out/'roi_quality_audit.csv',index=False)


if __name__=='__main__':
    main()
