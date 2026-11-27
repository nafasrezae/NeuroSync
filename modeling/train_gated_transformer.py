#!/usr/bin/env python3
"""First real two-Transformer + learned gating model, with held-out pair CV.

Run from any working directory:
  python modeling/train_gated_transformer.py --smoke
  python modeling/train_gated_transformer.py --epochs 40 --patience 8
"""
from __future__ import annotations
import argparse
from dataclasses import replace
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(Path(__file__).resolve().parent))
from gated_transformer.data import load_trials, DEFAULT_PAIRS
from gated_transformer.fit import Config, run_cv


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--out',type=Path,default=None)
    p.add_argument('--smoke', action='store_true',help='Only one CV fold, three epochs; not a research result')
    p.add_argument('--epochs',type=int,default=40)
    p.add_argument('--patience',type=int,default=8)
    p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--lr',type=float,default=0.0005)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--device',choices=('cpu','mps','cuda'),default='cpu')
    p.add_argument('--d-model',type=int,default=32)
    p.add_argument('--heads',type=int,default=4)
    p.add_argument('--layers',type=int,default=1)
    p.add_argument('--fold-limit',type=int,default=0)
    p.add_argument('--pairs',nargs='+',type=int,default=list(DEFAULT_PAIRS),
                   help='Only use for controlled experiments; default excludes Pair 02 and 05')
    args=p.parse_args()
    cfg=Config(seed=args.seed, epochs=args.epochs, patience=args.patience,
               batch_size=args.batch_size, lr=args.lr, device=args.device,
               d_model=args.d_model, heads=args.heads, layers=args.layers,
               fold_limit=args.fold_limit)
    if args.smoke:
        cfg=replace(cfg, epochs=3, patience=2, fold_limit=1)
    if cfg.d_model % cfg.heads:
        p.error('--d-model must be divisible by --heads')
    pairs=list(args.pairs)
    if len(set(pairs)) != len(pairs):
        p.error('duplicate pair ID')
    out = args.out or args.root / 'outputs' / 'modeling' / ('gated_transformer_smoke' if args.smoke else 'gated_transformer_v01')
    if not out.is_absolute():
        out = args.root / out
    samples=load_trials(args.root, pairs)
    print(f'Loaded {len(samples)} trials from {len(set(s.pair for s in samples))} independent pairs',flush=True)
    print(f'Graph edge sizes: intra={samples[0].intra.shape[1]}, inter={samples[0].inter.shape[1]}',flush=True)
    print('Conditions and ratings are NOT input features. CV is grouped by pair.', flush=True)
    run_cv(samples,cfg,out)
    if args.smoke:
        print('SMOKE TEST ONLY: This is not full 5-fold CV and is not reportable model performance.')


if __name__=='__main__':
    main()
