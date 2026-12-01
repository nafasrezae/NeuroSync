#!/usr/bin/env python3
"""MAPE scenarios on NeuroSync's held-out individual OOF predictions.

Usage (from ~/NeuroSync):
    python /path/to/neurosync_mape_scenarios.py
    python /path/to/neurosync_mape_scenarios.py --csv outputs/modeling/cbramod_spatial_v03/oof_individual_predictions.csv

Outputs a CSV beside the input CSV by default.
MAPE is valid for strictly positive *ratings* (1..7), NOT for A-B differences.
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

DEFAULT_CSV = Path('outputs/modeling/cbramod_spatial_v03/oof_individual_predictions.csv')
PREFERRED_MODELS = (
    'condition_only', 'condition_behavior', 'prior_riemannian',
    'prior_cbramod_global', 'condition_spatial_roi', 'behavior_spatial_roi',
)


def metric_row(df, model, scenario, actual, predicted):
    """Compute trial/person micro MAPE and equal-dyad macro MAPE."""
    if df.empty:
        return None
    y = df[actual].to_numpy(dtype=float)
    yhat = df[predicted].to_numpy(dtype=float)
    if not np.all(np.isfinite(y)) or not np.all(np.isfinite(yhat)):
        raise ValueError(f'NaN/inf for {model} in {scenario}')
    if np.any(y <= 0):
        raise ValueError(f'MAPE undefined for zero/negative true target in {scenario}')
    ape = 100.0 * np.abs(y - yhat) / np.abs(y)
    pair_means = pd.DataFrame({'pair': df['pair'].to_numpy(), 'ape': ape}).groupby('pair')['ape'].mean()
    return {
        'scenario': scenario, 'model': model, 'n_ratings': len(df),
        'n_pairs': int(df.pair.nunique()),
        'MAPE_percent': round(float(ape.mean()), 4),
        'pair_macro_MAPE_percent': round(float(pair_means.mean()), 4),
        'MAE': round(float(np.abs(y - yhat).mean()), 4),
    }


def calculate(input_csv):
    df = pd.read_csv(input_csv)
    required = {'pair', 'trial', 'rating_A', 'rating_B', 'condition'}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f'Missing columns: {sorted(missing)}\nAvailable: {df.columns.tolist()}')
    if df[['pair', 'trial']].isna().any().any() or df.duplicated(['pair', 'trial']).any():
        raise ValueError('Missing/duplicate pair/trial keys in OOF predictions')
    if not (df['rating_A'].between(1, 7).all() and df['rating_B'].between(1, 7).all()):
        raise ValueError('Unexpected rating outside 1..7 or missing')

    models = [m for m in PREFERRED_MODELS if {f'{m}_A', f'{m}_B'} <= set(df.columns)]
    if not models:
        raise ValueError('No recognized paired prediction columns (*_A and *_B)')

    # Long form: one row per person per trial. Distinct from EEG windows.
    observations = []
    for side in ('A', 'B'):
        keep = ['pair', 'trial', 'condition', f'rating_{side}']
        part = df[keep].rename(columns={f'rating_{side}': 'y_true'}).copy()
        part['person'] = side
        for m in models:
            part[f'{m}_pred'] = df[f'{m}_{side}'].to_numpy(dtype=float)
        observations.append(part)
    long = pd.concat(observations, ignore_index=True)

    rows = []
    for m in models:
        pred = f'{m}_pred'
        scenarios = [
            ('all_individual_ratings', long),
            ('person_A', long.loc[long.person.eq('A')]),
            ('person_B', long.loc[long.person.eq('B')]),
            ('low_ratings_1_to_3', long.loc[long.y_true.le(3)]),
            ('high_ratings_4_to_7', long.loc[long.y_true.ge(4)]),
        ]
        scenarios += [
            (f'condition_{condition}', long.loc[long.condition.eq(condition)])
            for condition in sorted(long.condition.dropna().unique(), key=str)
        ]
        for name, part in scenarios:
            result = metric_row(part, m, name, 'y_true', pred)
            if result:
                rows.append(result)

        # Mean rating scenario: average of the two predicted individual ratings.
        # NOT a separately trained model for mean rating.
        avg = df[['pair', 'trial', 'rating_A', 'rating_B']].copy()
        avg['actual_mean'] = (avg.rating_A + avg.rating_B) / 2
        avg['predicted_mean'] = (df[f'{m}_A'] + df[f'{m}_B']) / 2
        rows.append(metric_row(avg, m, 'mean_of_individual_predictions',
                               'actual_mean', 'predicted_mean'))

    out = pd.DataFrame(rows)
    order = [
        'all_individual_ratings', 'person_A', 'person_B',
        'low_ratings_1_to_3', 'high_ratings_4_to_7',
        'mean_of_individual_predictions',
    ]
    order += sorted(s for s in out.scenario.unique() if s.startswith('condition_'))
    out['sort_order'] = out.scenario.map({s:i for i,s in enumerate(order)})
    out = out.sort_values(['sort_order', 'MAPE_percent', 'model']).drop(columns='sort_order').reset_index(drop=True)
    return df, models, out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', type=Path, default=DEFAULT_CSV)
    parser.add_argument('--out', type=Path, default=None)
    args = parser.parse_args()
    if not args.csv.is_file():
        raise SystemExit(f'File not found: {args.csv}\nRun: python modeling/cbramod_spatial_v03.py --evaluate')
    df, models, results = calculate(args.csv)
    dest = args.out or args.csv.with_name('mape_scenarios.csv')
    dest.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(dest, index=False)
    print(f'Loaded {len(df)} held-out trials / {2 * len(df)} individual ratings / {df.pair.nunique()} dyads')
    print(f'Models: {", ".join(models)}')
    for scenario in results.scenario.unique():
        section = results.loc[results.scenario.eq(scenario),
                              ['model', 'n_ratings', 'MAPE_percent', 'pair_macro_MAPE_percent', 'MAE']]
        print(f'\n=== {scenario} ===')
        print(section.to_string(index=False))
    print(f'\nSaved: {dest.resolve()}')
    print('NOTE: MAPE is sensitive to small target ratings. Do not apply it to A-B differences (can be 0).')


if __name__ == '__main__':
    main()
