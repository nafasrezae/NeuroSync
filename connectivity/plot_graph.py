#!/usr/bin/env python3
"""Plot three visible blocks of one trial-level multilayer 54x54 adjacency.

Usage: python connectivity/plot_graph.py --pair 1 --trial 1 --band alpha
"""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--pair', type=int, required=True)
    p.add_argument('--trial', type=int, required=True)
    p.add_argument('--band', type=str, default='alpha')
    p.add_argument('--metric', choices=['plv','wpli','wpli2_debiased'], default='plv')
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    args = p.parse_args()
    d = args.root / 'outputs/connectivity' / f'sub-{args.pair:02d}'
    with np.load(d/'trial_connectivity.npz',allow_pickle=False) as data:
        trials = data['trial'].tolist()
        bands = data['band_names'].tolist()
        if args.trial not in trials:
            raise SystemExit(f'Trial {args.trial} not available; available trials: {trials}')
        if args.band not in bands:
            raise SystemExit(f'Band {args.band} not found; bands: {bands}')
        matrix = data[args.metric][trials.index(args.trial), bands.index(args.band)]
        channels = data['channel_names'].astype(str).tolist()
    if not np.isfinite(matrix).all():
        raise SystemExit(f'{args.metric} unavailable for pair {args.pair}, trial {args.trial}; see QC.')
    fig, ax = plt.subplots(figsize=(11, 9), dpi=150)
    vmin, vmax = (0,1) if args.metric != 'wpli2_debiased' else (-1,1)
    im = ax.imshow(matrix,cmap='viridis' if vmin == 0 else 'coolwarm',vmin=vmin,vmax=vmax)
    ax.axhline(26.5,color='white',lw=2)
    ax.axvline(26.5,color='white',lw=2)
    ticks = np.arange(0,54,3)
    ax.set_xticks(ticks)
    ax.set_xticklabels([channels[i] for i in ticks],rotation=90,fontsize=7)
    ax.set_yticks(ticks)
    ax.set_yticklabels([channels[i] for i in ticks],fontsize=7)
    ax.set_title(f'Pair {args.pair:02d} | Trial {args.trial:02d} | {args.band} | {args.metric}\n'
                 'Intra A / Inter A-B / Intra B',fontsize=12)
    ax.text(12,13,'Intra A',ha='center',va='center',fontsize=12,color='white',alpha=.75)
    ax.text(40,13,'Inter A-B',ha='center',va='center',fontsize=12,color='white',alpha=.75)
    ax.text(40,40,'Intra B',ha='center',va='center',fontsize=12,color='white',alpha=.75)
    fig.colorbar(im,ax=ax,shrink=.8,label=args.metric)
    fig.tight_layout()
    dest = d / f'trial_{args.trial:02d}_{args.band}_{args.metric}_matrix.png'
    fig.savefig(dest,bbox_inches='tight')
    plt.close(fig)
    print('SAVED:',dest)

if __name__ == '__main__':
    main()
