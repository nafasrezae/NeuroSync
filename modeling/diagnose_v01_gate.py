#!/usr/bin/env python3
"""Read-only diagnostics of learned gate from v0.1 out-of-fold predictions."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
source=ROOT/'outputs/modeling/gated_transformer_v01/oof_predictions.csv'
if not source.exists():
    raise SystemExit(f'Cannot locate v0.1 output: {source}')
df=pd.read_csv(source)
required={'fold','pair','trial','rating_mean','gate_intra','gate_inter',
          'expert_intra','expert_inter','prediction','condition_baseline'}
missing=required-set(df.columns)
if missing: raise SystemExit(f'Missing columns: {sorted(missing)}')
rows=[]
for fold,d in df.groupby('fold'):
    mae_intra=np.abs(d.expert_intra-d.rating_mean)
    mae_inter=np.abs(d.expert_inter-d.rating_mean)
    # Positive is how much better the Inter expert was on the held-out fold.
    inter_advantage=float((mae_intra-mae_inter).mean())
    rows.append({'fold':int(fold),'n_pairs':int(d.pair.nunique()),
                 'gate_intra_mean':float(d.gate_intra.mean()),
                 'gate_intra_std_within_fold':float(d.gate_intra.std()),
                 'gate_intra_min':float(d.gate_intra.min()),
                 'gate_intra_max':float(d.gate_intra.max()),
                 'inter_MAE_advantage_on_outer_test':inter_advantage,
                 'gated_MAE':float(np.abs(d.prediction-d.rating_mean).mean()),
                 'condition_MAE':float(np.abs(d.condition_baseline-d.rating_mean).mean())})
out=pd.DataFrame(rows)
pd.set_option('display.max_columns',None)
print(out.round(4).to_string(index=False))
print('\nNOTE: Inter-MAE advantage is computed on held-out test dyads ONLY as a')
print('retrospective diagnostic; do not use it to select a model or gate weight.')
