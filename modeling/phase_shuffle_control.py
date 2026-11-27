#!/usr/bin/env python3
"""NeuroSync within-dyad, tone-sequence-matched trial-shuffle PLV control.

For each *real* A/B window, pair A EEG with B EEG from a DIFFERENT trial of
THE SAME dyad AND SAME ToneSequence. Candidate-window ordinal is matched
exactly if possible, or to nearest retained ordinal. Repeats are randomized
at the trial level, avoiding incorrectly independent window permutations.

This is an exploratory, matched-trial null for stimulus-associated synchrony,
NOT a cross-pair pseudo-dyad control or proof of interpersonal coupling.
Read-only for all preprocessed and saved connectivity inputs.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import mne

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'connectivity'))
from neurosync_connectivity.metrics import continuous_analytic  # noqa E402

DEFAULT_PAIRS = tuple(p for p in range(1, 33) if p not in (2, 5))


def retained_windows(preprocessing_dir: Path, graph_dir: Path):
    w = pd.read_csv(preprocessing_dir / 'window_metadata.csv')
    t = pd.read_csv(preprocessing_dir / 'trial_metadata.csv')
    required = {'trial', 'data_index', 'kept', 'candidate_window', 'start_s', 'tone_sequence'}
    if not required.issubset(w.columns):
        raise ValueError(f'Missing window fields: {required - set(w.columns)}')
    kept = w['kept'].astype(str).str.lower().isin(('true', '1'))
    w = w.loc[kept].sort_values('data_index').reset_index(drop=True)
    if len(w) == 0 or not np.array_equal(w.data_index.to_numpy(dtype=int), np.arange(len(w))):
        raise ValueError('Kept windows/data_index are not consistent')
    if t['trial'].duplicated().any():
        raise ValueError('Duplicate trial IDs')
    tones = t.set_index('trial').tone_sequence
    if not np.array_equal(w.tone_sequence.astype(int).to_numpy(),
                          tones.loc[w.trial.to_numpy()].to_numpy(dtype=int)):
        raise ValueError('Tone sequence mismatch between trial and window metadata')
    with np.load(graph_dir / 'window_plv.npz', allow_pickle=False) as f:
        plv = f['plv']
        band_names = f['band_names'].astype(str).tolist()
        fs = float(f['sampling_rate_hz'])
        sample_times = f['start_s']
        graph_trials = f['trial']
        channel_names = f['channel_names'].astype(str).tolist()
    if plv.shape != (len(w), len(band_names), 54, 54):
        raise ValueError('Unexpected PLV graph dimensions')
    if not np.array_equal(w.trial.astype(int), graph_trials.astype(int)):
        raise ValueError('Trial numbers disagree between NPZ and window metadata')
    if not np.allclose(w.start_s, sample_times, atol=1.1/fs, rtol=0):
        raise ValueError('Start timestamps disagree between NPZ and CSV')
    return w, t, plv, band_names, fs, channel_names


def donor_plan(windows: pd.DataFrame, rng: np.random.Generator):
    """Return other-trial donor row index for each A-window. Match tone and ordinal.

    A *single donor trial* is drawn for each recipient trial per permutation,
    so overlapping windows are never assumed to be independent draws.
    """
    grouped = {int(t): g.index.to_numpy(dtype=int) for t, g in windows.groupby('trial', sort=False)}
    tone_of_trial = {int(t): int(windows.loc[idx[0], 'tone_sequence']) for t, idx in grouped.items()}
    donors = defaultdict(list)
    for trial, tone in tone_of_trial.items():
        donors[tone].append(trial)
    mapping = np.full(len(windows), -1, dtype=int)
    for t, rows in grouped.items():
        candidates = [d for d in donors[tone_of_trial[t]] if d != t]
        if not candidates:
            raise ValueError(f'Trial {t} has no retained alternative trial with the same ToneSequence')
        other = int(rng.choice(candidates))
        donor_rows = grouped[other]
        donor_ordinals = windows.loc[donor_rows, 'candidate_window'].to_numpy(dtype=int)
        ordinals = windows.loc[rows, 'candidate_window'].to_numpy(dtype=int)
        for row_idx, ordinal in zip(rows, ordinals):
            # argmin selects exact ordinal when available, otherwise closest
            best = int(np.argmin(abs(donor_ordinals - ordinal)))
            mapping[row_idx] = int(donor_rows[best])
    if (mapping < 0).any():
        raise AssertionError('Missing donor assignment')
    if not np.all(windows.trial.to_numpy() != windows.trial.to_numpy()[mapping]):
        raise AssertionError('A window was matched to B from its own trial')
    if not np.all(windows.tone_sequence.to_numpy() == windows.tone_sequence.to_numpy()[mapping]):
        raise AssertionError('Donor tone sequence mismatch')
    return mapping


def between_brain_plv_mean(phase_a: np.ndarray, phase_b: np.ndarray):
    """Mean of 27×27 PLV magnitudes; input shape [27,T] complex unit phase."""
    a = np.asarray(phase_a)
    b = np.asarray(phase_b)
    if a.shape != b.shape or a.ndim != 2 or a.shape[0] != 27 or a.shape[1] < 20:
        raise ValueError(f'Phase arrays must have identical [27,T] shape; got {a.shape} vs {b.shape}')
    return float(np.abs((a @ b.conj().T) / a.shape[1]).mean())


def _pair_statistic(window_scores: np.ndarray, trial_ids: np.ndarray):
    """Each trial has equal weight regardless of 4-s window count."""
    grouped = defaultdict(list)
    for val, tid in zip(window_scores, trial_ids):
        grouped[int(tid)].append(float(val))
    return float(np.mean([np.mean(scores) for scores in grouped.values()]))


def evaluate_pair(root: Path, pair: int, bands: list[str], permutations: int,
                  seed: int, phase_decimation: int):
    pre = root / 'outputs/preprocessing' / f'sub-{pair:02d}'
    graph = root / 'outputs/connectivity' / f'sub-{pair:02d}'
    w, _, plv, known, fs, channel_names = retained_windows(pre, graph)
    config = json.loads((root / 'connectivity/config.json').read_text())
    if any(b not in known or b not in config['bands_hz'] for b in bands):
        raise ValueError(f'Unknown frequency band in {bands}')
    if not np.isclose(config['phase_decimation'], phase_decimation):
        raise ValueError('Use the same phase_decimation as the original connectivity analysis')
    raw_a = mne.io.read_raw_fif(pre / 'A_clean_raw.fif', preload=False, verbose='ERROR')
    raw_b = mne.io.read_raw_fif(pre / 'B_clean_raw.fif', preload=False, verbose='ERROR')
    try:
        if not np.isclose(raw_a.info['sfreq'], fs) or not np.isclose(raw_b.info['sfreq'], fs):
            raise ValueError('FIF sampling rate differs from graph inputs')
        if raw_a.n_times != raw_b.n_times:
            raise ValueError('A and B continuous EEG lengths differ')
        names_a, names_b = channel_names[:27], channel_names[27:]
        continuous = np.vstack([raw_a.get_data(picks=names_a),
                                raw_b.get_data(picks=names_b)]).astype(np.float32)
    finally:
        raw_a.close(); raw_b.close()
    duration = pd.read_csv(pre / 'window_metadata.csv')
    duration = duration['end_s'] - duration['start_s']
    if not np.allclose(duration.to_numpy(), duration.iloc[0], atol=1.1/fs):
        raise ValueError('Variable window durations are unsupported')
    n_samples = int(round(float(duration.iloc[0]) * fs))
    starts = np.rint(w.start_s.to_numpy(float) * fs).astype(int)
    if np.any(starts < 0) or np.any(starts + n_samples > continuous.shape[1]):
        raise ValueError('Window outside continuous EEG')
    trials = w.trial.to_numpy(dtype=int)
    # Same randomized donor plans across bands (paired multi-band comparison).
    rng = np.random.default_rng(seed + pair * 104729)
    mapping = np.stack([donor_plan(w, rng) for _ in range(permutations)])
    ordinals = w.candidate_window.to_numpy(dtype=int)
    donor_mismatch_fraction = float(np.mean(ordinals[None, :] != ordinals[mapping]))
    rows=[]
    for band in bands:
        index = known.index(band)
        # Diagonal 27x27 blocks are *intra*; upper-right block is inter.
        true_scores = plv[:, index, :27, 27:].mean(axis=(1, 2))
        true_stat = _pair_statistic(true_scores, trials)
        z = continuous_analytic(continuous, fs, config['bands_hz'][band],
                                order=int(config['iir_order']))
        mag = np.abs(z)
        phase = (z / np.maximum(mag, 1e-14)).astype(np.complex64, copy=False)
        del z, mag
        a_chunks=[]; b_chunks=[]
        for start in starts:
            sl = slice(start, start + n_samples, phase_decimation)
            a_chunks.append(phase[:27, sl])
            b_chunks.append(phase[27:, sl])
        # Verify the recomputed true interbrain PLV matches saved connectivity.
        # This catches incorrect band settings, FIF/NPZ mismatch or indexing drift.
        reference_check = between_brain_plv_mean(a_chunks[0], b_chunks[0])
        if abs(reference_check - float(true_scores[0])) > 5e-4:
            raise ValueError(f'Pair {pair}, {band}: recomputed and saved PLV disagree: '
                             f'{reference_check:.6f} vs {true_scores[0]:.6f}')
        null = np.empty(permutations, dtype=float)
        for k, donors in enumerate(mapping):
            scores = np.empty(len(w), dtype=float)
            for ix, donor in enumerate(donors):
                scores[ix] = between_brain_plv_mean(a_chunks[ix], b_chunks[donor])
            null[k] = _pair_statistic(scores, trials)
        rows.append(({
            'pair': pair, 'band': band, 'n_trials': len(np.unique(trials)),
            'n_windows': len(w), 'n_permutations': permutations,
            'actual_inter_plv': true_stat, 'null_inter_plv_mean': float(null.mean()),
            'excess_actual_minus_null': float(true_stat - null.mean()),
            'pair_permutation_p_one_sided': float((1 + np.sum(null >= true_stat))/(1 + permutations)),
            'donor_candidate_ordinal_mismatch_fraction': donor_mismatch_fraction,
            'trial_mismatch_note': 'B from another same-tone trial; nearest available 2-s ordinal',
        }, null))
        del phase, a_chunks, b_chunks
    return rows


def summarize(rows):
    bypair = pd.DataFrame([r for r, _ in rows])
    group=[]; null_long=[]
    for band, indices in bypair.groupby('band').groups.items():
        indices = list(indices)
        p = bypair.loc[indices]
        null = np.stack([rows[ix][1] for ix in indices])  # [pairs,permutations]
        null_global = null.mean(axis=0)
        actual_global = float(p.actual_inter_plv.mean())
        obs_diff = actual_global - float(null_global.mean())
        group.append({
            'band': band, 'pairs': len(p), 'trials': int(p.n_trials.sum()),
            'actual_inter_plv_pair_mean': actual_global,
            'null_inter_plv_pair_mean': float(null_global.mean()),
            'actual_minus_null': obs_diff,
            'null_q025': float(np.quantile(null_global, 0.025)),
            'null_q975': float(np.quantile(null_global, 0.975)),
            'null_permutation_p_one_sided': float((1 + np.sum(null_global >= actual_global))/(1 + null.shape[1])),
            'pairs_actual_greater_null_mean': int((p.excess_actual_minus_null > 0).sum()),
            'donor_ordinal_mismatch_fraction_pair_mean': float(p.donor_candidate_ordinal_mismatch_fraction.mean()),
            'permutations': int(null.shape[1]),
        })
        for ix in indices:
            trial = bypair.loc[ix]
            for draw, val in enumerate(rows[ix][1]):
                null_long.append({'pair': int(trial.pair), 'band': band, 'draw': draw,
                                  'null_pair_mean': float(val)})
    return bypair, pd.DataFrame(group).sort_values('band'), pd.DataFrame(null_long)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=ROOT)
    selected = p.add_mutually_exclusive_group(required=True)
    selected.add_argument('--pair', type=int)
    selected.add_argument('--all', action='store_true')
    p.add_argument('--bands', nargs='+', default=['alpha', 'theta', 'beta'])
    p.add_argument('--permutations', type=int, default=20)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    if args.permutations < 5:
        p.error('permutations must be >=5 (increase to >=199 for a meaningful p-value resolution)')
    pairs = DEFAULT_PAIRS if args.all else (args.pair,)
    if args.pair in (2,5):
        p.error('Pair 02 excluded pending QC, and Pair 05 lacks EEG')
    cfg = json.loads((args.root / 'connectivity/config.json').read_text())
    if len(set(args.bands)) != len(args.bands):
        p.error('Duplicate band selection')
    output_rows=[]
    for pair in pairs:
        print(f'Pair {pair:02d}: {len(args.bands)} bands, {args.permutations} permutations', flush=True)
        output_rows.extend(evaluate_pair(args.root, pair, args.bands, args.permutations,
                                         args.seed, int(cfg['phase_decimation'])))
    bypair, summary, draws = summarize(output_rows)
    output = args.root / 'outputs/connectivity/null_controls' / 'within_dyad_same_tone'
    output.mkdir(parents=True, exist_ok=True)
    label = 'all' if args.all else f'sub-{args.pair:02d}'
    bypair.to_csv(output / f'{label}_by_pair.csv', index=False)
    summary.to_csv(output / f'{label}_summary.csv', index=False)
    draws.to_csv(output / f'{label}_permutation_draws.csv', index=False)
    (output / f'{label}_run_info.json').write_text(json.dumps({
        'pairs': list(pairs), 'bands': args.bands, 'seed': args.seed,
        'n_permutations': args.permutations,
        'method': 'Within-dyad different-trial B shuffling, exact ToneSequence, closest candidate_window ordinal',
        'statistic': 'Equal-weight per-trial mean interbrain 27x27 PLV, then equal-weight per-pair mean',
        'limitations': [
            'Not a cross-pair pseudo-dyad control',
            'Shuffling may alter behavioral state, adaptation and trial order',
            'Common-stimulus responses may remain in matched-trial B',
            'Permutation p-values conditional on donor choices, not formal evidence of population effect',
            'Multiple tested frequency bands require multiplicity control',
            'Do not use shuffled B as ground truth for agency labels',
        ],
    }, indent=2))
    print('\nEXPLORATORY MATCHED-TRIAL CONTROL (actual minus shuffled B)')
    print(summary.round(5).to_string(index=False))
    print('\nSaved to:', output)
    print('No EEG, connectivity or model files changed.')


if __name__ == '__main__':
    main()
