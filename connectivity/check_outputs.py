#!/usr/bin/env python3
"""Validate all produced networks before they are used for model training."""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument('--pair', type=int, default=None)
    args = p.parse_args()
    base = args.root / 'outputs/connectivity'
    folders = ([base/f'sub-{args.pair:02d}'] if args.pair is not None
               else sorted(base.glob('sub-[0-9][0-9]')))
    if not folders:
        raise SystemExit('No extracted networks found')
    total_windows=total_trials=0
    for folder in folders:
        if not (folder/'complete.json').exists():
            continue
        with np.load(folder/'window_plv.npz',allow_pickle=False) as w, \
             np.load(folder/'trial_connectivity.npz',allow_pickle=False) as tr:
            plv = w['plv']; tplv=tr['plv']
            assert plv.ndim==4 and plv.shape[-2:]==(54,54),plv.shape
            assert tplv.ndim==4 and tplv.shape[-2:]==(54,54),tplv.shape
            assert plv.shape[1]==tplv.shape[1], 'Band mismatch'
            assert len(w['channel_names'])==54, 'Channel mismatch'
            assert np.isfinite(plv).all(), 'Nonfinite window PLV'
            assert np.isfinite(tplv).all(), 'Nonfinite trial PLV'
            assert -1e-6 <= plv.min() and plv.max() <= 1+1e-6, 'PLV range'
            assert np.allclose(plv, np.swapaxes(plv,-1,-2),atol=1e-5), 'PLV asymmetric'
            assert np.max(np.abs(np.diagonal(plv,axis1=-1,axis2=-2))) < 1e-6, 'PLV self edge'
            assert np.allclose(tr['wpli'],np.swapaxes(tr['wpli'],-1,-2),
                               atol=1e-5,equal_nan=True), 'wPLI asymmetric'
            assert not any(k.startswith('rating_') or k.startswith('label_') for k in w.files), \
                'Window features include targets'
            assert not any(k.startswith('rating_') or k.startswith('label_') for k in tr.files), \
                'Trial matrices include targets'
            feat = pd.read_csv(folder/'trial_features.csv')
            assert not set(('rating_A','rating_B','rating_mean','rating_absdiff','tone_sequence','condition')).intersection(feat.columns), \
                'Label / experimental condition leaked into feature CSV'
            assert feat.trial.tolist()==tr['trial'].tolist(), 'Trial order mismatch'
            target = pd.read_csv(folder/'trial_targets.csv')
            assert target.trial.tolist()==tr['trial'].tolist(), 'Target trial order mismatch'
            nw, nt = plv.shape[0],tplv.shape[0]
            total_windows+=nw;total_trials+=nt
            mean_inter = float(tplv[:,:,:27,27:].mean())
            print(f'{folder.name}: PASS | windows={nw} | trials={nt} | '
                  f'mean PLV inter={mean_inter:.3f} | wPLI available='
                  f'{int(np.isfinite(tr["wpli"]).all(axis=(1,2,3)).sum())}')
    print(f'\nPASS: windows={total_windows}, trials={total_trials} | '
          'Validated shape, order, symmetry, ranges, labels separate from features.')

if __name__ == '__main__':
    main()
