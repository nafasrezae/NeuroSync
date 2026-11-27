#!/usr/bin/env python3
"""Trial-level PLV from pooled COMPLEX phase differences, not average magnitudes.

Filter continuous clean EEG; select nonoverlapping retained 4s windows per
trial; sum complex cross-phasors across selected samples, take absolute value
ONCE at the end. This differs fundamentally from mean(window-level PLV).
No saved EEG/connectivity is modified.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys

import mne
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'connectivity'))
from neurosync_connectivity.metrics import continuous_analytic,greedy_nonoverlap_indices

PAIRS=tuple(p for p in range(1,33) if p not in (2,5))


def pooled_phase_edge_means(unit_phase:np.ndarray, starts:list[int], n_samples:int, step:int):
    """Return (A intra, B intra, AB inter) mean trial PLV, excluding intra diagonals."""
    u=np.asarray(unit_phase)
    if u.ndim!=2 or u.shape[0]!=54 or not starts or step<1:
        raise ValueError('Phase must be 54xT, with at least one selected window')
    aa=np.zeros((27,27),dtype=np.complex128)
    bb=np.zeros((27,27),dtype=np.complex128)
    ab=np.zeros((27,27),dtype=np.complex128)
    length=0
    for start in starts:
        if start<0 or start+n_samples>u.shape[1]:raise ValueError('Window out of bounds')
        s=u[:,start:start+n_samples:step]
        a=s[:27];b=s[27:]
        aa+=a@a.conj().T; bb+=b@b.conj().T; ab+=a@b.conj().T
        length+=s.shape[1]
    if length<20:raise ValueError('Insufficient phase samples')
    tri=np.triu_indices(27,k=1)
    return (float(np.abs(aa/length)[tri].mean()),
            float(np.abs(bb/length)[tri].mean()),
            float(np.abs(ab/length).mean()))


def signature(pre:Path,conn:Path,config:Path):
    sources=[pre/'window_metadata.csv',pre/'A_clean_raw.fif',pre/'B_clean_raw.fif',
             conn/'window_plv.npz',conn/'trial_targets.csv',config]
    record=[]
    for p in sources:
        st=p.stat()
        record.append([str(p),st.st_size,st.st_mtime_ns])
    return hashlib.sha256(json.dumps(record).encode()).hexdigest()


def extract(root:Path,pair:int,force=False):
    pre=root/f'outputs/preprocessing/sub-{pair:02d}'
    conn=root/f'outputs/connectivity/sub-{pair:02d}'
    out=root/f'outputs/modeling/feature_validation_v01/sub-{pair:02d}'
    out.mkdir(parents=True,exist_ok=True)
    config=root/'connectivity/config.json'
    cfg=json.loads(config.read_text())
    key=signature(pre,conn,config)
    dest=out/'trial_phase_plv_features.csv'
    done=out/'phase_complete.json'
    if dest.exists() and done.exists() and not force:
        obj=json.loads(done.read_text())
        if obj.get('source_signature')==key:
            print(f'Pair {pair:02d}: phase features already current, skipping',flush=True)
            return pd.read_csv(dest)
    w=pd.read_csv(pre/'window_metadata.csv')
    kept=w.loc[w.kept.astype(str).str.lower().isin(('true','1'))].sort_values('data_index').reset_index(drop=True)
    with np.load(conn/'window_plv.npz',allow_pickle=False) as z:
        n_trials=z['trial'].astype(int); dindex=z['data_index'].astype(int)
        bands=z['band_names'].astype(str).tolist()
        names=z['channel_names'].astype(str).tolist();fs=float(np.asarray(z['sampling_rate_hz']).ravel()[0])
    if len(names)!=54 or kept.empty or not np.array_equal(kept.data_index.to_numpy(int),dindex) or not np.array_equal(kept.trial.to_numpy(int),n_trials):
        raise ValueError('Preprocessing and graph windows disagree')
    if [s[2:] for s in names[:27]] !=[s[2:] for s in names[27:]]:
        raise ValueError('Mismatched scalp EEG ordering')
    durations=np.rint((kept.end_s-kept.start_s).to_numpy(float)*fs).astype(int)
    if len(set(durations))!=1:raise ValueError('Different window durations')
    n=int(durations[0]); step=int(cfg['phase_decimation'])
    start_s=kept.start_s.to_numpy(float)
    starts=np.rint(start_s*fs).astype(int)
    # Select nonoverlapping windows separately for each trial, then reuse same
    # selection in every band to avoid making spectral comparisons inequivalent.
    groups={}
    for trial,ids in kept.groupby('trial',sort=True).indices.items():
        ids=np.asarray(ids,dtype=int)
        chosen=greedy_nonoverlap_indices(start_s[ids],n/fs)
        groups[int(trial)]=starts[ids[np.asarray(chosen,dtype=int)]].tolist()
    # Fit not involved: all computations depend solely on EEG and metadata.
    raw_a=mne.io.read_raw_fif(pre/'A_clean_raw.fif',preload=False,verbose='ERROR')
    raw_b=mne.io.read_raw_fif(pre/'B_clean_raw.fif',preload=False,verbose='ERROR')
    try:
        if not np.isclose(raw_a.info['sfreq'],fs) or not np.isclose(raw_b.info['sfreq'],fs) or raw_a.n_times!=raw_b.n_times:
            raise ValueError('A/B sampling mismatch')
        raw=np.vstack((raw_a.get_data(picks=names[:27]),raw_b.get_data(picks=names[27:]))).astype(np.float32)
    finally:
        raw_a.close();raw_b.close()
    rows={tid:dict(pair=pair,trial=tid,n_nonoverlap_windows_qc=len(values)) for tid,values in groups.items()}
    for band in bands:
        bounds=cfg['bands_hz'][band]
        print(f'Pair {pair:02d} {band}: pooling phase differences across nonoverlap windows',flush=True)
        z=continuous_analytic(raw,fs,bounds,order=int(cfg['iir_order']))
        unit=z/np.maximum(np.abs(z),1e-14)
        for tid,chosen in groups.items():
            a,b,ab=pooled_phase_edge_means(unit,chosen,n,step)
            rows[tid].update({f'trialphase_{band}_intra_A_mean':a,
                              f'trialphase_{band}_intra_B_mean':b,
                              f'trialphase_{band}_inter_AB_mean':ab})
        del unit,z
    table=pd.DataFrame([rows[k] for k in sorted(rows)])
    targets=pd.read_csv(conn/'trial_targets.csv')
    if set(table.trial)!=set(targets.trial):raise ValueError('Phase trial IDs disagree with saved targets')
    table.to_csv(dest,index=False)
    done.write_text(json.dumps(dict(source_signature=key,pair=pair,n_trials=len(table),
                  bands=bands,note='Phase-pooled PLV over nonoverlapping clean 4s windows; not mean window PLV'),indent=2))
    return table


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--pair',type=int);g.add_argument('--all',action='store_true')
    p.add_argument('--force',action='store_true')
    args=p.parse_args();root=args.root.resolve()
    pairs=list(PAIRS) if args.all else [args.pair]
    if any(k not in PAIRS for k in pairs):p.error('Only default 30 pairs; 02 QC and 05 missing')
    for pair in pairs:extract(root,pair,force=args.force)
    if args.all:
        dest=root/'outputs/modeling/feature_validation_v01'
        tables=[pd.read_csv(dest/f'sub-{pair:02d}/trial_phase_plv_features.csv') for pair in PAIRS]
        combined=pd.concat(tables,ignore_index=True)
        if combined[['pair','trial']].duplicated().any():raise AssertionError('Duplicate keys')
        combined.to_csv(dest/'trial_phase_plv_features_all.csv',index=False)
        print(f'\nSaved {len(combined)} trials to {dest/"trial_phase_plv_features_all.csv"}')
    else:
        print('Single pair complete; run --all to build combined trial feature file.')

if __name__=='__main__':main()
