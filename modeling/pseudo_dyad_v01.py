#!/usr/bin/env python3
"""Cross-pair pseudo-dyad surrogate PLV, with ToneSequence + trial-position matching.

Each REAL A trial from pair P receives B EEG from a DIFFERENT pair Q, playing the
same ToneSequence and the same 1..5 position in that tone block. Retained 4s B
windows match nearest available candidate_window ordinal. Bands are recomputed
from continuous, cleaned FIF just like the saved real PLV; no EEG files modified.

The statistic weights trials equally within pairs and pairs equally across the
sample. This is an *exploratory* pseudo-dyad check, not proof of neural interaction
or an exact null for auditory input (realized sounds/motor actions can differ).
"""
from __future__ import annotations
import argparse
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
import sys

import mne
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'connectivity'))
from neurosync_connectivity.metrics import continuous_analytic

DEFAULT_PAIRS=tuple(p for p in range(1,33) if p not in (2,5))

@dataclass
class PairMeta:
    pair:int
    rows:pd.DataFrame
    channels:list[str]
    fs:float
    duration_samples:int
    actual:dict[str,float]
    actual_windows:dict[str,np.ndarray]
    # Indexed by (tone, position); trial IDs 1..40, eight blocks x five trials.
    group_windows:dict[tuple[int,int],np.ndarray]
    start_samples:np.ndarray


def equal_trial_pair_mean(scores:np.ndarray,trial:np.ndarray):
    if len(scores)==0 or len(scores)!=len(trial):raise ValueError('Empty or misaligned scores')
    return float(np.mean([np.mean(scores[trial==t]) for t in np.unique(trial)]))


def donor_index_for_trial(meta:PairMeta, tone:int, position:int):
    return meta.group_windows.get((int(tone),int(position)),np.array([],dtype=int))


def matched_donor_window(anchor:pd.Series, donor:PairMeta):
    # Pair-level donor is chosen independently at the trial level; window ordinal
    # matching then NEVER uses behavioral rating information.
    ids=donor_index_for_trial(donor,int(anchor.tone_sequence),int(anchor.position))
    if len(ids)==0:
        raise ValueError('No matching ToneSequence/trial-position in donor')
    ords=donor.rows.iloc[ids].candidate_window.to_numpy(int)
    best=np.argmin(np.abs(ords-int(anchor.candidate_window)))
    return int(ids[best]), int(ords[best]!=int(anchor.candidate_window))


def mean_inter_plv(a:np.ndarray,b:np.ndarray):
    """Cross pair 27x27 PLV from analytic unit vectors, shape [27,T]."""
    if a.shape!=b.shape or a.ndim!=2 or a.shape[0]!=27 or a.shape[1]<20:
        raise ValueError(f'Expected equally long 27-electrode windows, got {a.shape} vs {b.shape}')
    val=float(np.abs((a @ b.conj().T)/a.shape[1]).mean())
    if not np.isfinite(val) or val <0 or val>1.001:raise ValueError('Out-of-range PLV')
    return val


def load_pair_meta(root:Path,pair:int,bands:list[str]) -> PairMeta:
    pre=root/f'outputs/preprocessing/sub-{pair:02d}'
    graph=root/f'outputs/connectivity/sub-{pair:02d}'
    m=pd.read_csv(pre/'window_metadata.csv')
    required={'trial','data_index','kept','candidate_window','tone_sequence','start_s','end_s'}
    if not required.issubset(m.columns):raise ValueError(f'Missing metadata: {required-set(m.columns)}')
    w=m.loc[m.kept.astype(str).str.lower().isin(('true','1'))].sort_values('data_index').reset_index(drop=True)
    if len(w)==0 or not np.array_equal(w.data_index.to_numpy(int),np.arange(len(w))):
        raise ValueError(f'Invalid data_index for pair {pair}')
    w['position']=((w.trial.astype(int)-1)%5)+1
    with np.load(graph/'window_plv.npz',allow_pickle=False) as z:
        known=z['band_names'].astype(str).tolist()
        if any(b not in known for b in bands):raise ValueError(f'Unknown band selection for pair {pair}')
        ch=z['channel_names'].astype(str).tolist()
        fs=float(np.asarray(z['sampling_rate_hz']).ravel()[0])
        trials=z['trial'].astype(int)
        starts=z['start_s'].astype(float)
        if not np.array_equal(trials,w.trial.to_numpy(int)) or not np.allclose(starts,w.start_s,atol=1.1/fs):
            raise ValueError(f'Saved PLV misaligned with metadata for pair {pair}')
        graphs=z['plv']
        if graphs.shape!=(len(w),len(known),54,54):raise ValueError('Unexpected PLV graph shape')
        actual_windows={b:graphs[:,known.index(b),:27,27:].mean(axis=(1,2)) for b in bands}
    duration=np.rint((w.end_s-w.start_s).to_numpy(float)*fs).astype(int)
    if len(set(duration))!=1:raise ValueError('Nonuniform epoch duration')
    if len(ch)!=54 or [n[2:] for n in ch[:27]]!=[n[2:] for n in ch[27:]]:
        raise ValueError('A/B channels mismatch')
    # Exact tone sequence for each block and five trial positions (missing windows allowed).
    if w.groupby((w.trial-1)//5).tone_sequence.nunique().max()!=1:
        raise ValueError('ToneSequence changes within a 5-trial block')
    groups={key:np.asarray(indices,dtype=int) for key,indices in w.groupby(['tone_sequence','position']).indices.items()}
    # Usually exactly one trial per tone + ordinal. If not, reject ambiguous pairing.
    for key,ids in groups.items():
        if w.iloc[ids].trial.nunique()!=1:
            raise ValueError(f'Pair {pair}: ambiguous ToneSequence/ordinal {key}')
    actual={b:equal_trial_pair_mean(v,w.trial.to_numpy(int)) for b,v in actual_windows.items()}
    return PairMeta(pair,w,ch,fs,int(duration[0]),actual,actual_windows,groups,
                    np.rint(w.start_s.to_numpy(float)*fs).astype(int))


def phase_windows(root:Path,meta:PairMeta,band:list[float],person:str,step:int):
    filename=root/f'outputs/preprocessing/sub-{meta.pair:02d}/{person}_clean_raw.fif'
    raw=mne.io.read_raw_fif(filename,preload=False,verbose='ERROR')
    try:
        if not np.isclose(raw.info['sfreq'],meta.fs):raise ValueError('Sampling-rate mismatch')
        ch=meta.channels[:27] if person=='A' else meta.channels[27:]
        data=raw.get_data(picks=ch).astype(np.float32)
    finally: raw.close()
    analytic=continuous_analytic(data,meta.fs,band,order=4)
    unit=analytic/np.maximum(np.abs(analytic),1e-14)
    n=int(np.ceil(meta.duration_samples/step))
    result=np.empty((len(meta.rows),27,n),dtype=np.complex64)
    for i,start in enumerate(meta.start_samples):
        if start<0 or start+meta.duration_samples>unit.shape[-1]:raise ValueError('EEG window out of range')
        value=unit[:,start:start+meta.duration_samples:step]
        if value.shape[-1]!=n:raise ValueError('Unexpected phase segment size')
        result[i]=value
    return result


def paired_bootstrap(perpair:np.ndarray,draws:int=2000,seed:int=42):
    a=np.asarray(perpair,float)
    if len(a)<2:return float(a.mean()),np.nan,np.nan
    r=np.random.default_rng(seed)
    boot=a[r.integers(0,len(a),size=(draws,len(a)))].mean(axis=1)
    return float(a.mean()),float(np.quantile(boot,.025)),float(np.quantile(boot,.975))


def generate_donor_plan(anchor:PairMeta,all_meta:dict[int,PairMeta],rng):
    """One randomly assigned DIFFERENT-pair B donor per anchor trial."""
    plans={}; mismatches=0; mapping=np.empty(len(anchor.rows),dtype=int)
    donor_p=np.empty(len(anchor.rows),dtype=int)
    for trial,local_indices in anchor.rows.groupby('trial').indices.items():
        ids=np.asarray(local_indices,dtype=int)
        tone=int(anchor.rows.iloc[ids[0]].tone_sequence)
        pos=int(anchor.rows.iloc[ids[0]].position)
        possible=[p for p,other in all_meta.items() if p!=anchor.pair and len(donor_index_for_trial(other,tone,pos))>0]
        if not possible:
            raise ValueError(f'Pair {anchor.pair} trial {trial}: no cross-pair donor for tone={tone}, position={pos}')
        chosen=int(rng.choice(possible))
        plans[int(trial)]=chosen
        for idx in ids:
            donor=all_meta[chosen]
            k,mismatch=matched_donor_window(anchor.rows.iloc[idx],donor)
            mapping[idx]=k;donor_p[idx]=chosen;mismatches+=mismatch
    if np.any(donor_p==anchor.pair):raise AssertionError('Self-pair donor forbidden')
    return donor_p,mapping,mismatches


def evaluate(root:Path,pairs:list[int],anchor_pairs:list[int],bands:list[str],permutations:int,
             seed:int=42,bootstrap_draws:int=2000):
    cfg=json.loads((root/'connectivity/config.json').read_text())
    step=int(cfg['phase_decimation'])
    if step<1 or int(cfg['iir_order'])!=4:
        raise ValueError('This control currently requires original phase_decimation and IIR order=4')
    meta={p:load_pair_meta(root,p,bands) for p in pairs}
    rates={m.fs for m in meta.values()}
    durations={m.duration_samples for m in meta.values()}
    if len(rates)!=1 or len(durations)!=1:
        raise ValueError('Different pairs have incompatible sampling rates or epoch lengths')
    results=[];perpair_rows=[];null_rows=[]
    rng=np.random.default_rng(seed)
    out=root/'outputs/modeling/feature_validation_v01/pseudo_dyads'
    out.mkdir(parents=True,exist_ok=True)
    for band in bands:
        print(f'\nBand {band}: preparing B phase caches for {len(pairs)} donor pairs ...',flush=True)
        bounds=cfg['bands_hz'][band]
        # Only B phases are cached on disk. Using complex64 avoids phase
        # quantization and allows memory-mapping instead of multi-GB RAM.
        with tempfile.TemporaryDirectory(prefix='phase_',dir=out) as temp:
            files={}; bphase={}
            for p in pairs:
                arr=phase_windows(root,meta[p],bounds,'B',step)
                path=Path(temp)/f'B_{p:02d}.npy'
                np.save(path,arr,allow_pickle=False)
                files[p]=path
                del arr
            for p in pairs:bphase[p]=np.load(files[p],mmap_mode='r',allow_pickle=False)
            null=np.empty((permutations,len(anchor_pairs)),float)
            real=[]
            matches=[]
            for j,p in enumerate(anchor_pairs):
                obj=meta[p]
                aa=phase_windows(root,obj,bounds,'A',step)
                # Real A/B on the SAME pair must reproduce saved true PLV.
                checkids=sorted({0,len(aa)//2,len(aa)-1})
                for ix in checkids:
                    actual=mean_inter_plv(aa[ix],bphase[p][ix])
                    expected=float(obj.actual_windows[band][ix])
                    if abs(actual-expected)>0.0005:
                        raise ValueError(f'Pair {p} {band}: actual recomputed {actual:.6f} vs saved {expected:.6f}; check configuration')
                real.append(obj.actual[band])
                trials=obj.rows.trial.to_numpy(int)
                for draw in range(permutations):
                    donor_pairs,donor_ix,mismatches=generate_donor_plan(obj,meta,rng)
                    scores=np.empty(len(obj.rows),float)
                    for k,(dp,di) in enumerate(zip(donor_pairs,donor_ix)):
                        scores[k]=mean_inter_plv(aa[k],bphase[int(dp)][int(di)])
                    null[draw,j]=equal_trial_pair_mean(scores,trials)
                    matches.append(mismatches/len(obj.rows))
                del aa
                print(f'  anchor pair {p:02d}: actual={obj.actual[band]:.5f}, null={null[:,j].mean():.5f}',flush=True)
            for p,a,col in zip(anchor_pairs,real,null.T):
                perpair_rows.append({'band':band,'pair':p,'n_trials':meta[p].rows.trial.nunique(),
                    'real_inter_plv':a,'pseudo_inter_plv_mean':float(col.mean()),
                    'real_minus_pseudo':float(a-col.mean())})
                for draw,value in enumerate(col):
                    null_rows.append({'band':band,'pair':p,'draw':draw,'pseudo_pair_plv':float(value)})
            diff=np.array(real)-null.mean(axis=0)
            estimate,low,high=paired_bootstrap(diff,bootstrap_draws,seed)
            # Surrogate draw reference only; not an exchangeability-valid
            # population hypothesis test on 30 independent pairs.
            null_global=null.mean(axis=1)
            global_actual=float(np.mean(real))
            results.append(dict(band=band,n_anchor_pairs=len(anchor_pairs),
                n_donor_pairs=len(pairs),n_trials=sum(meta[p].rows.trial.nunique() for p in anchor_pairs),
                actual_mean=global_actual,pseudodyad_mean=float(null_global.mean()),
                actual_minus_pseudodyad=estimate,
                bootstrap_pair_CI95_low=low,bootstrap_pair_CI95_high=high,
                n_pairs_actual_above_pseudodyad=int((diff>0).sum()),
                mismatched_candidate_ordinals_fraction=float(np.mean(matches)),
                n_permutations=permutations,
                surrogate_global_q025=float(np.quantile(null_global,.025)),
                surrogate_global_q975=float(np.quantile(null_global,.975))))
            bphase.clear()
    table=pd.DataFrame(results).sort_values('band')
    label='all' if set(anchor_pairs)==set(pairs) else '_'.join(f'{p:02d}' for p in anchor_pairs)
    table.to_csv(out/f'{label}_summary.csv',index=False)
    pd.DataFrame(perpair_rows).to_csv(out/f'{label}_by_pair.csv',index=False)
    pd.DataFrame(null_rows).to_csv(out/f'{label}_surrogate_draws.csv',index=False)
    (out/f'{label}_methods.json').write_text(json.dumps(dict(
        seed=seed,anchor_pairs=anchor_pairs,donor_pairs=pairs,bands=bands,
        permutations=permutations,bootstrap_draws=bootstrap_draws,
        matching='Different dyads; same ToneSequence and position 1..5 within block; nearest candidate window ordinal',
        statistic='Equal-trial mean PLV within pair, then equal-pair average',
        warnings=['Different sessions and actual sounds are not perfectly matched.',
                  'Phase alignment is relative to 4-second trial window, not absolute cross-session clock time.',
                  'Surrogate draw quantiles are NOT an inferential group p-value.',
                  'Bootstrap interval is exploratory and dyad-clustered.',
                  'Trial-shuffle within dyad is a complementary, distinct null; see earlier output.',
                  'Interbrain PLV alone cannot establish direct social interaction; shared stimuli are confounds.']
    ),indent=2))
    print('\nEXPLORATORY CROSS-PAIR PSEUDO-DYAD CONTROL')
    print(table.round(5).to_string(index=False))
    print('\nSaved to:',out)
    print('No source EEG, graph or model files changed.')
    return table


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--all',action='store_true',help='All 30 pairs as anchors and donors')
    group.add_argument('--pair',type=int,help='Single anchor pair; donors from the other 29 pairs')
    parser.add_argument('--bands',nargs='+',default=['theta','alpha','beta'])
    parser.add_argument('--permutations',type=int,default=20)
    parser.add_argument('--bootstrap-draws',type=int,default=2000)
    parser.add_argument('--seed',type=int,default=42)
    args=parser.parse_args()
    if args.permutations<5:parser.error('--permutations must be >= 5')
    if args.pair is not None and args.pair not in DEFAULT_PAIRS:
        parser.error('Anchor pair must be among included 30 dyads (02 QC, 05 missing EEG)')
    root=args.root.resolve()
    conf=json.loads((root/'connectivity/config.json').read_text())
    if len(args.bands)!=len(set(args.bands)) or any(b not in conf['bands_hz'] for b in args.bands):
        parser.error('Invalid or duplicate bands')
    anchors=list(DEFAULT_PAIRS) if args.all else [args.pair]
    evaluate(root,list(DEFAULT_PAIRS),anchors,args.bands,args.permutations,args.seed,args.bootstrap_draws)

if __name__=='__main__':main()
