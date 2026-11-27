#!/usr/bin/env python3
"""NeuroSync: externally pretrained CBraMod frozen encoder + dyad-held-out Ridge.

Source EEG: QC-accepted aligned_windows.npz, volts, 250 Hz, [window, A/B, 27, 1000].
Transform: nonoverlapping 4-s windows -> 200 Hz (4x200) -> volts / 100e-6.
CBraMod: pretrained state_dict strict=True, proj_out Identity, frozen eval mode.
Trial-level 200-D person embeddings from channel/patch/time/window averaging.
Downstream labels only enter grouped nested-CV, NEVER embedding extraction.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.signal import resample_poly
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

VERSION = '1.0.0'
PAIRS = tuple(i for i in range(1, 33) if i not in (2, 5))
BASE = Path('outputs/modeling/cbramod_frozen_v01')
ALPHAS = (1., 10., 100., 1000., 10000., 100000.)
GAMMAS = (0., 0.25, 0.5, 1.)
FS_OUT = 200
NORMALIZATION_VOLTS = 100e-6
EXPECTED_CHANNELS = 27
EXPECTED_TIME_S = 4


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _signature(source: Path, metadata: Path, checkpoint_hash: str, *, code: Path):
    stat = []
    for f in (source, metadata, code):
        s = f.stat()
        stat.append((str(f.resolve()), s.st_size, s.st_mtime_ns))
    raw = json.dumps([VERSION, checkpoint_hash, stat, FS_OUT, NORMALIZATION_VOLTS,
                      EXPECTED_CHANNELS, EXPECTED_TIME_S], sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()


def _bool_kept(column):
    s = column.astype(str).str.strip().str.lower()
    if not s.isin(('true', 'false', '0', '1')).all():
        raise ValueError('Invalid window_metadata.kept values')
    return s.isin(('true', '1'))


def selected_indices(meta: pd.DataFrame, n_windows: int, fs: float,
                     n_samples: int) -> dict[int, list[int]]:
    """Same deterministic non-overlap rule as Riemannian v01; data_index is source-row index."""
    for col in ('trial', 'start_s', 'end_s', 'kept', 'data_index'):
        if col not in meta:
            raise ValueError(f'window_metadata.csv missing {col}')
    kept = meta.loc[_bool_kept(meta['kept'])].sort_values('data_index').reset_index(drop=True)
    if len(kept) != n_windows or not np.array_equal(kept.data_index.to_numpy(int), np.arange(n_windows)):
        raise ValueError('Kept metadata data_index does not align to EEG array')
    if not np.allclose((kept.end_s - kept.start_s).to_numpy(float), n_samples / fs,
                       atol=1.1 / fs, rtol=0):
        raise ValueError('Window duration and EEG sampling do not match')
    selected: dict[int, list[int]] = {}
    for trial, df in kept.groupby('trial'):
        chosen = []
        previous_end_sample = -1
        for row in df.sort_values('start_s', kind='stable').itertuples():
            sample_start = int(round(float(row.start_s) * fs))
            if sample_start >= previous_end_sample:
                chosen.append(int(row.data_index))
                previous_end_sample = sample_start + n_samples
        if not chosen:
            raise ValueError(f'Trial {trial} has no nonoverlapping QC-accepted window')
        selected[int(trial)] = chosen
    return selected


def validate_eeg_metadata(z, metadata, canonical_trials=None):
    eeg = z['eeg']
    fs = float(np.asarray(z['sampling_rate_hz']).ravel()[0])
    name_a = z['channel_names_A'].astype(str).tolist()
    name_b = z['channel_names_B'].astype(str).tolist()
    common = z['scalp_channel_names'].astype(str).tolist()
    if eeg.ndim != 4 or eeg.shape[1:3] != (2, EXPECTED_CHANNELS):
        raise ValueError(f'Expected [windows,2,27,time], got {eeg.shape}')
    if len(common) != EXPECTED_CHANNELS or len(set(common)) != EXPECTED_CHANNELS:
        raise ValueError('Expected 27 unique common EEG channel names')
    if name_a != ['A_'+c for c in common] or name_b != ['B_'+c for c in common]:
        raise ValueError('A/B channel order mismatch; never silently swap persons')
    if not np.isclose(fs, 250.) or eeg.shape[-1] != EXPECTED_TIME_S * 250:
        raise ValueError(f'Expected 250-Hz, 4-s input, got {fs} Hz, {eeg.shape[-1]} samples')
    inds = selected_indices(metadata, eeg.shape[0], fs, eeg.shape[-1])
    if canonical_trials is not None and set(inds) != set(map(int, canonical_trials)):
        raise ValueError(f'Trial IDs mismatch; missing={sorted(set(canonical_trials)-set(inds))}; '
                         f'extra={sorted(set(inds)-set(canonical_trials))}')
    return fs, common, inds


def prep_batch(eeg_volts: np.ndarray, fs_in: float) -> np.ndarray:
    """Convert paired 4-s 250-Hz window(s) to [windows*2,27,4,200]."""
    a = np.asarray(eeg_volts)
    if a.ndim != 4 or a.shape[1] != 2 or a.shape[2] != EXPECTED_CHANNELS:
        raise ValueError('Expected paired EEG windows [N,2,27,time]')
    if not np.isclose(a.shape[-1] / fs_in, EXPECTED_TIME_S, atol=1e-6):
        raise ValueError('Expected exactly 4-second windows')
    if not np.isfinite(a).all():
        raise ValueError('Non-finite QC-accepted EEG samples')
    ratio = Fraction(FS_OUT / fs_in).limit_denominator(1000)
    if abs(float(ratio) - FS_OUT / fs_in) > 1e-8:
        raise ValueError('Sampling rate cannot be exactly rationally resampled')
    out = resample_poly(a.astype(np.float64, copy=False), ratio.numerator, ratio.denominator, axis=-1)
    expected = FS_OUT * EXPECTED_TIME_S
    if out.shape[-1] != expected:
        raise ValueError(f'Resampling resulted in {out.shape[-1]} rather than {expected} samples')
    out = (out / NORMALIZATION_VOLTS).astype(np.float32)
    if not np.isfinite(out).all():
        raise ValueError('Nonfinite scaled EEG')
    return out.reshape(-1, EXPECTED_CHANNELS, EXPECTED_TIME_S, FS_OUT)


def load_frozen_encoder(root: Path, device_name: str):
    import torch
    from torch import nn
    repo = root / 'external/CBraMod'
    ckpt = repo / 'pretrained_weights/pretrained_weights.pth'
    if not (repo / 'models/cbramod.py').is_file() or not ckpt.is_file():
        raise FileNotFoundError(f'Clone CBraMod and download checkpoint first: {ckpt}')
    if device_name == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('MPS is unavailable: use --device cpu')
    if device_name == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable: use --device cpu')
    repo = repo.resolve()
    sys.path.insert(0, str(repo))
    from models.cbramod import CBraMod
    device = torch.device(device_name)
    model = CBraMod()
    state = torch.load(ckpt, map_location='cpu', weights_only=True)
    model.load_state_dict(state, strict=True)
    model.proj_out = nn.Identity()
    model.requires_grad_(False)
    model.eval().to(device)
    return model, device, sha256(ckpt)


def encode_frozen(model, device, eeg: np.ndarray, *, batch_size=2):
    import torch
    if batch_size < 1:
        raise ValueError('batch_size must be positive')
    results = []
    with torch.inference_mode():
        for i in range(0, len(eeg), batch_size):
            x = torch.from_numpy(np.ascontiguousarray(eeg[i:i+batch_size])).to(device)
            out = model(x)
            if tuple(out.shape) != (len(x), EXPECTED_CHANNELS, EXPECTED_TIME_S, 200):
                raise ValueError(f'Unexpected CBraMod patch features: {tuple(out.shape)}')
            pooled = out.mean(dim=(1, 2)).float().cpu().numpy()
            if not np.isfinite(pooled).all():
                raise ValueError('Nonfinite CBraMod features')
            results.append(pooled)
    return np.concatenate(results).astype(np.float32)


def probe(root: Path, device_name: str, batch_size: int):
    model, device, digest = load_frozen_encoder(root, device_name)
    # Synthetic volt-scale EEG; not an EEG/Joint Agency performance check.
    rng = np.random.default_rng(2026)
    fake = rng.normal(0, 20e-6, size=(1, 2, EXPECTED_CHANNELS, 1000)).astype(np.float32)
    x = prep_batch(fake, 250)
    features = encode_frozen(model, device, x, batch_size=batch_size)
    assert features.shape == (2, 200)
    print(f'PROBE PASS: device={device}, checkpoint SHA256={digest[:16]}..., '
          f'input={x.shape}, embeddings={features.shape}', flush=True)


def extract_pair(root: Path, pair: int, *, device='cpu', batch_size=2, force=False):
    if pair not in PAIRS:
        raise ValueError('Only canonical 30 pairs permitted; sub-02 and sub-05 excluded')
    pre = root / f'outputs/preprocessing/sub-{pair:02d}'
    source = pre / 'aligned_windows.npz'
    metadata_file = pre / 'window_metadata.csv'
    target_file = root / f'outputs/connectivity/sub-{pair:02d}/trial_targets.csv'
    for p in (source, metadata_file, target_file):
        if not p.is_file():
            raise FileNotFoundError(p)
    out = root / BASE / f'sub-{pair:02d}'
    dest = out / 'embeddings.npz'
    done = out / 'complete.json'
    ckpt = root / 'external/CBraMod/pretrained_weights/pretrained_weights.pth'
    if not ckpt.is_file():
        raise FileNotFoundError(ckpt)
    digest = sha256(ckpt)
    sig = _signature(source, metadata_file, digest, code=Path(__file__))
    if dest.is_file() and done.is_file() and not force:
        if json.loads(done.read_text()).get('source_signature') == sig:
            print(f'Pair {pair:02d}: verified embedding cache; skipping', flush=True)
            return
    target = pd.read_csv(target_file)
    if target[['pair','trial']].isna().any().any() or target[['pair','trial']].duplicated().any():
        raise ValueError('Duplicate/invalid per-pair target keys')
    if set(target.pair.astype(int)) != {pair}:
        raise ValueError('Target pair identity mismatch')
    target_trials = sorted(map(int, target.trial))
    meta = pd.read_csv(metadata_file)
    for label in ('rating_A', 'rating_B', 'rating_mean', 'condition'):
        if label in meta.columns and label in target.columns:
            lk = target.set_index('trial')
            kept_meta = meta.loc[_bool_kept(meta['kept'])]
            ids_meta = kept_meta.trial.astype(int).to_numpy()
            if not set(ids_meta).issubset(set(lk.index.astype(int))):
                raise ValueError(f'QC-kept metadata trial absent from targets: {pair}')
            expected_values = lk.loc[ids_meta,label].to_numpy(float)
            observed_values = kept_meta[label].to_numpy(float)
            if not np.allclose(expected_values,observed_values,atol=1e-6,rtol=0):
                raise ValueError(f'EEG metadata and target label disagree: {label}')
    with np.load(source, allow_pickle=False) as z:
        fs, channels, selected = validate_eeg_metadata(z, meta, target_trials)
        eeg = z['eeg']
        n_wins = eeg.shape[0]
        ids = sorted(selected)
        indices = np.array([j for trial in ids for j in selected[trial]], dtype=int)
        group_trials = np.array([trial for trial in ids for _ in selected[trial]], dtype=int)
        # Compute embeddings from all original QC-preserved selected windows, no labels used.
        model, model_device, loaded_hash = load_frozen_encoder(root, device)
        if loaded_hash != digest:
            raise ValueError('Checkpoint changed during loading')
        totals = np.zeros((len(ids), 2, 200), dtype=np.float64)
        counts = np.zeros(len(ids), dtype=int)
        trial_to_pos = {t: i for i, t in enumerate(ids)}
        n_flagged = 0
        windows_processed = 0
        for start in range(0, len(indices), max(1, batch_size // 2)):
            # Process a bounded number of paired windows to limit memory pressure.
            ix = indices[start:start + max(1, batch_size // 2)]
            batch_volts = eeg[ix]
            n_flagged += int(np.any(np.abs(batch_volts) > NORMALIZATION_VOLTS,
                                    axis=(1,2,3)).sum())
            scaled = prep_batch(batch_volts, fs)
            emb = encode_frozen(model, model_device, scaled, batch_size=batch_size)
            emb = emb.reshape(len(ix), 2, 200)
            for j, t in enumerate(group_trials[start:start+len(ix)]):
                p = trial_to_pos[int(t)]
                totals[p] += emb[j]
                counts[p] += 1
            windows_processed += len(ix)
            if windows_processed % 20 == 0:
                print(f'Pair {pair:02d}: {windows_processed}/{len(indices)} nonoverlap windows', flush=True)
    if not np.all(counts > 0):
        raise ValueError('Trial without encoded windows')
    means = totals / counts[:,None,None]
    if not np.isfinite(means).all():
        raise ValueError('Nonfinite trial embeddings')
    out.mkdir(parents=True, exist_ok=True)
    temp = out / 'embeddings.partial.npz'
    np.savez_compressed(temp, pair=np.full(len(ids), pair, dtype=np.int16),
                        trial=np.array(ids, dtype=np.int16),
                        embedding_A=means[:,0,:].astype(np.float32),
                        embedding_B=means[:,1,:].astype(np.float32),
                        n_nonoverlap=counts.astype(np.int16),
                        channel_names=np.array(channels),
                        fs_out=np.array(FS_OUT, dtype=np.int16),
                        pretrained_checkpoint_sha256=np.array(digest))
    os.replace(temp, dest)
    info = {'version':VERSION,'pair':pair,'n_trials':len(ids),
            'n_nonoverlap_windows':int(counts.sum()),'windows_above_100uv_pre_resampling':n_flagged,
            'total_kept_windows_in_input':n_wins,'device_used':device,
            'encoder':'CBraMod pretrained strict load, proj_out Identity, frozen eval',
            'checkpoint_sha256':digest,'source_signature':sig,
            'trial_embedding':'mean across selected windows, channels, 1-s patches',
            'input':'QC-approved windows from aligned_windows.npz, 4s, 250Hz, Volts',
            'preprocess':'polyphase resample 250->200Hz; /100uV amplitude; no train/test labels',
            'warning':'~100uV is pretraining QC threshold; all existing QC-approved windows retained.'}
    done.write_text(json.dumps(info, indent=2))
    print(f'Pair {pair:02d}: saved {len(ids)} trials and {counts.sum()} windows, '
          f'{n_flagged} windows exceed 100uV (diagnostic only)', flush=True)


def load_all_embeddings(root: Path):
    frames=[]
    arrays=[]
    channels_ref=None
    checkpoint_ref=None
    for pair in PAIRS:
        file=root/BASE/f'sub-{pair:02d}/embeddings.npz'
        done=root/BASE/f'sub-{pair:02d}/complete.json'
        if not file.is_file() or not done.is_file():
            raise FileNotFoundError(f'First extract --all; missing {file}')
        with np.load(file,allow_pickle=False) as z:
            p=z['pair'].astype(int)
            t=z['trial'].astype(int)
            a=z['embedding_A'].astype(np.float64)
            b=z['embedding_B'].astype(np.float64)
            channels=z['channel_names'].astype(str).tolist()
            digest=str(np.asarray(z['pretrained_checkpoint_sha256']).item())
            if not np.all(p==pair) or len(t)!=len(set(t)) or a.shape!=(len(t),200) or b.shape!=a.shape:
                raise ValueError(f'Invalid pair/embedding shape in {file}')
            if not np.isfinite(a).all() or not np.isfinite(b).all():
                raise ValueError(f'Nonfinite embeddings in {file}')
            if channels_ref is None:
                channels_ref,checkpoint_ref=channels,digest
            elif channels!=channels_ref or digest!=checkpoint_ref:
                raise ValueError('Inconsistent channels or checkpoint across dyads')
            frames.append(pd.DataFrame({'pair':p,'trial':t}))
            arrays.append((a,b))
    keys=pd.concat(frames,ignore_index=True)
    if keys[['pair','trial']].duplicated().any():
        raise ValueError('Duplicate embeddings across files')
    ckpt = root / 'external/CBraMod/pretrained_weights/pretrained_weights.pth'
    if not ckpt.is_file() or sha256(ckpt) != checkpoint_ref:
        raise ValueError('Current pretrained checkpoint differs from cached embedding checkpoint; re-extract')
    return keys,np.concatenate([a for a,b in arrays]),np.concatenate([b for a,b in arrays]),checkpoint_ref


def align_to_canonical(root: Path):
    """Return canonical ratings/features plus embeddings; no silent missing or extra trials."""
    import behavior_riemannian_v01 as br
    target=pd.read_csv(root/'outputs/connectivity/trial_targets_all.csv')
    if target[['pair','trial']].duplicated().any() or target[['pair','trial']].isna().any().any():
        raise ValueError('Duplicate/missing canonical targets')
    target=target.sort_values(['pair','trial']).reset_index(drop=True)
    expected=set(PAIRS)
    if len(target)!=1198 or set(target.pair.astype(int))!=expected:
        raise ValueError(f'Canonical cohort not 1198 trials/30 pairs: {len(target)}')
    if not np.allclose(target.rating_mean,(target.rating_A+target.rating_B)/2,atol=1e-8,rtol=0):
        raise ValueError('Individual and mean ratings disagree')
    beh=br.load_behavior_for_canonical(root,target)
    ek,ea,eb,ckpt=load_all_embeddings(root)
    expected_keys=list(map(tuple,target[['pair','trial']].to_numpy(int)))
    actual_keys=list(map(tuple,ek[['pair','trial']].to_numpy(int)))
    if set(expected_keys)!=set(actual_keys):
        raise ValueError(f'Embeddings/target mismatch missing={list(set(expected_keys)-set(actual_keys))[:5]}, '
                         f'extra={list(set(actual_keys)-set(expected_keys))[:5]}')
    pos={k:i for i,k in enumerate(actual_keys)}
    ix=np.array([pos[k] for k in expected_keys],int)
    if not np.array_equal(beh[['pair','trial']].to_numpy(int),target[['pair','trial']].to_numpy(int)):
        raise AssertionError('Behavior reordered target trial keys')
    frame=target[['pair','trial','condition','rating_mean','rating_A','rating_B']].copy()
    frame['mean_synchronization_performance']=beh['mean_synchronization_performance'].to_numpy(float)
    if not np.isfinite(frame.rating_mean).all() or not frame.rating_mean.between(1,7).all():
        raise ValueError('Invalid rating_mean')
    if not frame.condition.isin((0,1)).all():
        raise ValueError('Unexpected condition coding')
    return frame,ea[ix],eb[ix],ckpt


def pair_mae(y, pred, pairs):
    if not np.isfinite(pred).all():
        raise ValueError('Nonfinite predictions in pair MAE')
    return float(np.mean([np.abs(y[pairs==p]-pred[pairs==p]).mean() for p in np.unique(pairs)]))


def fit_diff(x_train, y_train, x_other, alpha):
    """Antisymmetric linear predictor: NO intercept and NO mean subtraction."""
    model=make_pipeline(StandardScaler(with_mean=False),
                        Ridge(alpha=float(alpha),fit_intercept=False))
    model.fit(x_train,y_train)
    return model.predict(x_other)


def choose_diff(x,y,pairs,*,inner=4,alphas=ALPHAS,gammas=GAMMAS):
    if 0. not in gammas:
        raise ValueError('Need zero EEG option for difference')
    opts={(a,g):np.full(len(y),np.nan) for a in alphas for g in gammas}
    for tr,va in GroupKFold(n_splits=inner).split(x,y,pairs):
        if set(pairs[tr]) & set(pairs[va]):
            raise AssertionError('Nested pair overlap')
        for a in alphas:
            d=fit_diff(x[tr],y[tr],x[va],a)
            for g in gammas:
                opts[(a,g)][va]=g*d
    return min(opts,key=lambda k:(pair_mae(y,opts[k],pairs),k[1],-k[0]))


def bootstrap(y,p1,p2,pairs,draws=3000,seed=2026):
    unique=np.unique(pairs)
    delta=np.array([np.mean(np.abs(y[pairs==p]-p1[pairs==p]))-
                    np.mean(np.abs(y[pairs==p]-p2[pairs==p])) for p in unique])
    rng=np.random.default_rng(seed)
    samp=delta[rng.integers(0,len(delta),size=(draws,len(delta)))].mean(axis=1)
    return float(delta.mean()),float(np.quantile(samp,.025)),float(np.quantile(samp,.975)),int((delta<0).sum())


def assess(frame, ea, eb, *, outer=5, inner=4, smoke=False, save_dir=None,
           prior_path=None, frozen_behavior_path=None,
           alpha_e=ALPHAS,gamma_e=GAMMAS, require_history=True):
    """Group-held-out 2-head ridge, mean and signed difference, frozen EEG encoder."""
    import behavior_erp_v01 as beh
    import behavior_riemannian_v01 as br
    n=len(frame)
    if ea.shape != eb.shape or ea.shape != (n,200) or not np.isfinite(ea).all() or not np.isfinite(eb).all():
        raise ValueError('EEG embedding matrix mismatch')
    if frame[['pair','trial']].duplicated().any():
        raise ValueError('Duplicated pair/trial')
    p=frame.pair.to_numpy(int)
    c=frame.condition.to_numpy(int)
    mean_y=frame.rating_mean.to_numpy(float)
    diff_y=(frame.rating_A-frame.rating_B).to_numpy(float)
    behavior=frame[['mean_synchronization_performance']].to_numpy(float)
    xm=(ea+eb)*0.5
    xd=ea-eb
    names=('condition_zero','behavior_zero','behavior_mean_eeg_zero',
           'behavior_diff_eeg','behavior_both_eeg')
    oof=frame[['pair','trial','condition','rating_mean','rating_A','rating_B']].copy()
    oof['fold']=-1
    for name in names:
        for end in ('A','B','mean','difference_A_minus_B'):
            oof[f'{name}_{end}']=np.nan
    choices=[]
    folds=list(GroupKFold(n_splits=outer).split(behavior,mean_y,p))
    if smoke:
        folds=folds[:1]
    for fi,(tr,te) in enumerate(folds,1):
        if set(p[tr])&set(p[te]):
            raise AssertionError('Outer dyad overlap')
        ab,gb=beh.choose_inner(behavior[tr],mean_y[tr],c[tr],p[tr],inner)
        btrain,btest=br.fit_behavior(behavior[tr],mean_y[tr],c[tr],
                                    behavior[te],c[te],ab,gb)
        cond=beh.condition_pred(mean_y[tr],c[tr],c[te])
        am,gm=br.choose_eeg_increment(behavior[tr],xm[tr],mean_y[tr],c[tr],p[tr],
                                      (ab,gb),inner=inner,alphas=alpha_e,gammas=gamma_e)
        bmean=br.increment_predict(behavior[tr],xm[tr],mean_y[tr],c[tr],
                                   behavior[te],xm[te],c[te],(ab,gb),(am,gm))
        ad,gd=choose_diff(xd[tr],diff_y[tr],p[tr],inner=inner,alphas=alpha_e,gammas=gamma_e)
        dd=np.zeros(len(te)) if gd==0 else gd*fit_diff(xd[tr],diff_y[tr],xd[te],ad)
        models={'condition_zero':(cond,np.zeros(len(te))),
                'behavior_zero':(btest,np.zeros(len(te))),
                'behavior_mean_eeg_zero':(bmean,np.zeros(len(te))),
                'behavior_diff_eeg':(btest,dd),
                'behavior_both_eeg':(bmean,dd)}
        oof.loc[te,'fold']=fi
        for name,(m,d) in models.items():
            yy_a=np.clip(m+d/2,1,7)
            yy_b=np.clip(m-d/2,1,7)
            oof.loc[te,f'{name}_A']=yy_a
            oof.loc[te,f'{name}_B']=yy_b
            oof.loc[te,f'{name}_mean']=(yy_a+yy_b)/2
            oof.loc[te,f'{name}_difference_A_minus_B']=yy_a-yy_b
        choices.append({'fold':fi,'train_pairs':len(set(p[tr])),'test_pairs':len(set(p[te])),
                        'behavior_alpha':ab,'behavior_gamma':gb,'mean_EEG_alpha':am,
                        'mean_EEG_gamma':gm,'difference_EEG_alpha':ad,'difference_EEG_gamma':gd})
        print(f'Fold {fi}: {len(set(p[tr]))} train, {len(set(p[te]))} test pairs | '
              f'behavior(a={ab:g},g={gb:g}) meanEEG(a={am:g},g={gm:g}) '
              f'diffEEG(a={ad:g},g={gd:g})',flush=True)
    oof=oof.loc[oof.fold.gt(0)].reset_index(drop=True)
    if not smoke and len(oof)!=len(frame):
        raise ValueError('Incomplete OOF predictions')
    if oof.isna().any().any():
        raise ValueError('Incomplete OOF outputs')
    # Critical: require exact historical behavior/condition predictions before comparing.
    if not smoke and require_history:
        if frozen_behavior_path is None or not Path(frozen_behavior_path).is_file():
            raise FileNotFoundError('Full eval requires previous behavior OOF prediction CSV')
        old=pd.read_csv(frozen_behavior_path)
        keys=list(map(tuple,oof[['pair','trial']].to_numpy(int)))
        if set(keys)!=set(map(tuple,old[['pair','trial']].to_numpy(int))):
            raise ValueError('Prior behavior OOF trial cohort mismatch')
        old=old.set_index(['pair','trial']).loc[keys].reset_index()
        if not np.array_equal(old.fold.astype(int).to_numpy(),oof.fold.astype(int).to_numpy()):
            raise ValueError('Prior behavior OOF folds mismatch')
        if not np.allclose(old.rating_mean,oof.rating_mean,atol=1e-8,rtol=0):
            raise ValueError('Prior behavior OOF targets mismatch')
        for newname, oldname in [('condition_zero','condition_baseline'),
                                 ('behavior_zero','condition_plus_behavior')]:
            err=np.max(np.abs(oof[f'{newname}_mean'].to_numpy(float)-old[oldname].to_numpy(float)))
            if err>1e-6:
                raise ValueError(f'Frozen prior {oldname} does not match new {newname} (max={err})')
        print('PASS: canonical pair/trial/folds and behavior mean OOF match prior.',flush=True)
        if prior_path is not None and Path(prior_path).is_file():
            prior=pd.read_csv(prior_path)
            if set(keys)!=set(map(tuple,prior[['pair','trial']].to_numpy(int))):
                raise ValueError('Prior individual OOF cohort mismatch')
            prior=prior.set_index(['pair','trial']).loc[keys].reset_index()
            if not np.array_equal(prior.fold.astype(int),oof.fold.astype(int)):
                raise ValueError('Prior individual model Fold mismatch')
            if not np.allclose(prior.rating_A,oof.rating_A) or not np.allclose(prior.rating_B,oof.rating_B):
                raise ValueError('Prior individual target mismatch')
            for target in ('A','B'):
                name='behavior_self_'+target
                if name not in prior:
                    raise ValueError(f'Missing prior individual OOF {name}')
                oof['previous_behavior_self_'+target]=prior[name].to_numpy(float)
            oof['previous_behavior_self_mean']=.5*(oof['previous_behavior_self_A']+oof['previous_behavior_self_B'])
            oof['previous_behavior_self_difference_A_minus_B']=oof['previous_behavior_self_A']-oof['previous_behavior_self_B']
            names+=('previous_behavior_self',)
            print('Added prior individual behavior_self OOF predictions (no retraining).',flush=True)
    rows=[]
    for name in names:
        for target in ('A','B','pooled','mean','difference_A_minus_B'):
            if target=='pooled':
                yy=np.column_stack([oof.rating_A.to_numpy(float),oof.rating_B.to_numpy(float)]).ravel()
                pred=np.column_stack([oof[name+'_A'].to_numpy(float),oof[name+'_B'].to_numpy(float)]).ravel()
            else:
                col={'A':'rating_A','B':'rating_B','mean':'rating_mean',
                     'difference_A_minus_B':None}[target]
                yy=(oof.rating_A-oof.rating_B).to_numpy(float) if col is None else oof[col].to_numpy(float)
                pred=oof[name+'_'+target].to_numpy(float)
            rows.append({'model':name,'target':target,'n_trials':len(oof),
                         'MAE':float(mean_absolute_error(yy,pred)),
                         'RMSE':float(np.sqrt(mean_squared_error(yy,pred))),
                         'R2':float(r2_score(yy,pred)) if len(set(yy))>1 else np.nan,
                         'accuracy_within_1_0_percent':float(np.mean(np.abs(yy-pred)<=1)*100)})
    summary=pd.DataFrame(rows)
    comparisons=[]
    for a,b,target in [('behavior_zero','condition_zero','mean'),
                       ('behavior_mean_eeg_zero','behavior_zero','mean'),
                       ('behavior_both_eeg','behavior_zero','mean'),
                       ('behavior_diff_eeg','behavior_zero','difference_A_minus_B'),
                       ('behavior_both_eeg','behavior_zero','difference_A_minus_B'),
                       ('behavior_both_eeg','behavior_mean_eeg_zero','difference_A_minus_B'),
                       ('behavior_both_eeg','behavior_zero','pooled')]:
        if target=='pooled':
            yy=np.column_stack([oof.rating_A.to_numpy(float),oof.rating_B.to_numpy(float)])
            v1=np.column_stack([oof[a+'_A'].to_numpy(float),oof[a+'_B'].to_numpy(float)])
            v2=np.column_stack([oof[b+'_A'].to_numpy(float),oof[b+'_B'].to_numpy(float)])
        elif target=='mean':
            yy=oof.rating_mean.to_numpy(float)
            v1=oof[a+'_mean'].to_numpy(float)
            v2=oof[b+'_mean'].to_numpy(float)
        else:
            yy=(oof.rating_A-oof.rating_B).to_numpy(float)
            v1=oof[a+'_'+target].to_numpy(float)
            v2=oof[b+'_'+target].to_numpy(float)
        delta,lo,hi,wins=bootstrap(yy,v1,v2,oof.pair.to_numpy(int))
        comparisons.append({'model_1':a,'model_2':b,'target':target,
                            'pair_avg_delta_MAE':delta,'CI95_low':lo,'CI95_high':hi,
                            'n_pairs_model1_better':wins})
    paired=pd.DataFrame(comparisons)
    if save_dir:
        save_dir=Path(save_dir)
        save_dir.mkdir(parents=True,exist_ok=True)
        oof.to_csv(save_dir/'oof_predictions.csv',index=False)
        summary.to_csv(save_dir/'summary.csv',index=False)
        paired.to_csv(save_dir/'paired_model_comparisons.csv',index=False)
        pd.DataFrame(choices).to_csv(save_dir/'chosen_parameters.csv',index=False)
        (save_dir/'run_info.json').write_text(json.dumps({'version':VERSION,
           'n_trials':len(oof),'n_pairs':int(oof.pair.nunique()),'outer':outer,'inner':inner,
           'encoder':'externally pretrained frozen CBraMod (20MB strict checkpoint)',
           'embedding':'200 dimensional, mean of patch, channel, window, separate A/B',
           'mean_features':'symmetric 0.5*(zA+zB)',
           'difference_features':'antisymmetric (zA-zB), linear zero-intercept fit',
           'validation':'train-only nested GroupKFold, OOF held-out pairs',
           'interpretation':'Repeated researcher analyses of these same 30 pairs; exploratory only.'},indent=2))
    print('\nFROZEN CBRAMOD — HELD-OUT RESULTS')
    print(summary.loc[summary.target.isin(['pooled','mean','difference_A_minus_B'])].round(4).to_string(index=False))
    print('\nPAIRED CONTRASTS (negative = model 1 better)')
    print(paired.round(4).to_string(index=False))
    if save_dir: print('\nSaved:',save_dir)
    return summary,paired,oof


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_mutually_exclusive_group(required=True)
    commands.add_argument('--probe',action='store_true')
    commands.add_argument('--pair',type=int)
    commands.add_argument('--all',action='store_true')
    commands.add_argument('--smoke',action='store_true')
    commands.add_argument('--evaluate',action='store_true')
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--device',choices=('cpu','mps','cuda'),default='cpu')
    parser.add_argument('--batch-size',type=int,default=2)
    parser.add_argument('--force',action='store_true')
    args=parser.parse_args(argv)
    root=args.root.resolve()
    if args.batch_size<1:
        parser.error('--batch-size must be >= 1')
    if args.probe:
        probe(root,args.device,args.batch_size)
    elif args.pair is not None or args.all:
        pairs=PAIRS if args.all else (args.pair,)
        for pair in pairs:
            extract_pair(root,pair,device=args.device,batch_size=args.batch_size,force=args.force)
    else:
        frame,a,b,ckpt=align_to_canonical(root)
        print(f'Loaded {len(frame)} canonical trials, {frame.pair.nunique()} pairs; '
              f'embeddings A/B={a.shape}; checkpoint={ckpt[:12]}...',flush=True)
        out=root/BASE/('smoke' if args.smoke else '')
        assess(frame,a,b,smoke=args.smoke,save_dir=out,
               frozen_behavior_path=root/'outputs/modeling/behavior_erp_v01/oof_predictions.csv',
               prior_path=root/'outputs/modeling/individual_riemannian_v01/oof_individual_predictions.csv')


if __name__=='__main__':
    main()
