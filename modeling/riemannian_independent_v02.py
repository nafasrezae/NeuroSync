#!/usr/bin/env python3
"""NeuroSync v0.2: independently estimated 27-channel within-person SPD covariance.

Compare train-only CV of independent-A/B OAS SPD to v0.1 joint-OAS intra/full.
Inputs read-only, outputs separately versioned. This is an exploratory ablation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import mne
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from sklearn.covariance import OAS

import riemannian_v01 as v1

VERSION = '2.0.0'
DEFAULT_PAIRS = v1.DEFAULT_PAIRS
BANDS = v1.BANDS
OUT_SUBDIR = 'outputs/modeling/riemannian_independent_v02'


def estimate_spd(x_uv: np.ndarray) -> np.ndarray:
    """Per-person 27-channel shrinkage covariance. Independent of other person."""
    x = np.asarray(x_uv, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 100 or x.shape[1] != 27 or not np.isfinite(x).all():
        raise ValueError(f'Need finite [samples>=100,27] EEG, got {x.shape}')
    cov = np.asarray(OAS(assume_centered=False).fit(x).covariance_, dtype=np.float64)
    cov = .5 * (cov + cov.T)
    scale = float(np.trace(cov) / 27)
    if not np.isfinite(scale) or scale <= 0.:
        raise ValueError('Nonpositive EEG variance')
    cov += np.eye(27) * (v1.EXTRA_EIGEN_RIDGE * scale)
    if np.linalg.eigvalsh(cov)[0] <= 0:
        raise ValueError('Non-positive eigenvalue after shrinkage')
    return cov


def encode_independent(covs: np.ndarray) -> np.ndarray:
    """[trial,band,person,27,27] -> log-Euclidean intra vectors [trial, bands*756]."""
    cs = np.asarray(covs, dtype=np.float64)
    if cs.ndim != 5 or cs.shape[2:] != (2, 27, 27):
        raise ValueError(f'Unexpected independent covariance shape {cs.shape}')
    return np.stack([
        np.concatenate([
            v1.vech_scaled(v1.symmetric_log_spd(cs[t, b, side]))
            for b in range(cs.shape[1]) for side in (0, 1)
        ]) for t in range(cs.shape[0])
    ]).astype(np.float64, copy=False)


def _source_signature(paths: list[Path], metadata: dict) -> str:
    state = [[str(p), p.stat().st_size, p.stat().st_mtime_ns] for p in paths]
    state.append(metadata)
    return hashlib.sha256(json.dumps(state, sort_keys=True, default=str).encode()).hexdigest()


def extract_pair(root: Path, pair: int, *, force=False) -> None:
    """Use the exact accepted v0.1 trial/window boundaries; re-estimate OAS independently."""
    if pair not in DEFAULT_PAIRS:
        raise ValueError('Only 30 QC-accepted pairs. Pair 02 excluded (QC); 05 unavailable.')
    pre = root / f'outputs/preprocessing/sub-{pair:02d}'
    prior = root / f'outputs/modeling/riemannian_v01/sub-{pair:02d}'
    files = [pre / 'A_clean_raw.fif', pre / 'B_clean_raw.fif',
             pre / 'window_metadata.csv', prior / 'trial_covariances.npz',
             prior / 'complete.json', Path(v1.__file__), Path(__file__)]
    for p in files:
        if not p.is_file():
            raise FileNotFoundError(p)
    meta = {'version': VERSION, 'bands': BANDS,
            'trim_s': v1.SAMPLES_TO_TRIM_S, 'ridge': v1.EXTRA_EIGEN_RIDGE}
    signature = _source_signature(files, meta)
    folder = root / OUT_SUBDIR / f'sub-{pair:02d}'
    dst = folder / 'independent_covariances.npz'
    manifest = folder / 'complete.json'
    if dst.exists() and manifest.exists() and not force:
        if json.loads(manifest.read_text()).get('source_signature') == signature:
            print(f'Pair {pair:02d}: independent covariances already current, skipping', flush=True)
            return

    with np.load(prior / 'trial_covariances.npz', allow_pickle=False) as z:
        tids = z['trial'].astype(int)
        reference_bands = z['band_names'].astype(str).tolist()
        common = z['common_channels'].astype(str).tolist()
        reference_n = z['n_nonoverlap'].astype(int)
        fs = float(np.asarray(z['sampling_rate_hz']).reshape(-1)[0])
    if len(common) != 27 or len(set(common)) != 27 or reference_bands != list(BANDS):
        raise ValueError('v0.1 covariance cache channels/bands do not match current configuration')

    kept_all = pd.read_csv(pre / 'window_metadata.csv')
    kept = kept_all.loc[v1._bool_kept(kept_all['kept'])].copy()
    if not np.isfinite(kept[['start_s', 'end_s']].to_numpy(float)).all():
        raise ValueError('Invalid window timing')
    kept['trial'] = kept['trial'].astype(int)
    kept = kept.sort_values(['trial', 'start_s'])
    if sorted(kept.trial.unique()) != sorted(tids.tolist()):
        raise ValueError('Target trials changed relative to version 0.1')
    span = (kept.end_s-kept.start_s).to_numpy(dtype=float)
    if not np.allclose(span, 4., atol=1.1/fs):
        raise ValueError('Expected 4-second accepted EEG windows')
    win_samples = int(round(span[0] * fs))
    selected = v1._nonoverlap_starts(kept, fs, win_samples)
    if not np.array_equal([len(selected[int(t)]) for t in tids], reference_n):
        raise ValueError('Selected non-overlap windows differ from v0.1; refuse silent misalignment')
    trim = int(round(v1.SAMPLES_TO_TRIM_S * fs))
    if 2*trim >= win_samples - int(fs):
        raise ValueError('Insufficient samples remaining after edge trimming')

    raw_arrays = []
    for label in ('A', 'B'):
        p = pre / f'{label}_clean_raw.fif'
        raw = mne.io.read_raw_fif(p, preload=False, verbose='ERROR')
        try:
            if not np.isclose(raw.info['sfreq'], fs):
                raise ValueError(f'Pair {pair} {label}: sampling frequency changed')
            expected = [f'{label}_{ch}' for ch in common]
            if not set(expected).issubset(raw.ch_names):
                raise ValueError(f'Pair {pair} {label}: unexpected channel layout')
            data = raw.get_data(picks=expected)
            if data.shape[0] != 27:
                raise ValueError('Expected exactly 27 EEG channels')
            raw_arrays.append(data)
        finally:
            raw.close()
    if raw_arrays[0].shape[1] != raw_arrays[1].shape[1]:
        raise ValueError('EEG clocks A/B do not match')
    n_total = raw_arrays[0].shape[1]
    if any(st < 0 or st + win_samples > n_total for starts in selected.values() for st in starts):
        raise ValueError('Selected window outside EEG recording')

    covs = np.empty((len(tids), len(BANDS), 2, 27, 27), dtype=np.float64)
    for bi, (band, (lo, hi)) in enumerate(BANDS.items()):
        print(f'Pair {pair:02d}: independent OAS A/B for {band}', flush=True)
        sos = butter(4, [lo, hi], btype='bandpass', fs=fs, output='sos')
        for side, raw_data in enumerate(raw_arrays):
            filtered = sosfiltfilt(sos, raw_data, axis=-1) * 1e6
            for ti, trial in enumerate(tids):
                x = np.concatenate([
                    filtered[:, st+trim:st+win_samples-trim]
                    for st in selected[int(trial)]], axis=1)
                covs[ti, bi, side] = estimate_spd(x.T)
            del filtered

    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=folder, prefix='indep_', suffix='.npz', delete=False) as f:
        temp = Path(f.name)
    try:
        np.savez_compressed(temp, covariances=covs, trial=tids.astype(np.int16),
                            band_names=np.asarray(list(BANDS)), common_channels=np.asarray(common),
                            n_nonoverlap=reference_n, sampling_rate_hz=fs)
        os.replace(temp, dst)
    finally:
        temp.unlink(missing_ok=True)
    manifest.write_text(json.dumps({**meta, 'pair': pair, 'source_signature': signature,
        'trials': len(tids), 'method': 'Independent person A/B OAS on same band-filtered nonoverlap segments',
        'n_selected_windows': int(reference_n.sum())}, indent=2))
    print(f'Pair {pair:02d}: SAVED {len(tids)} independent A/B SPD matrices across 3 bands', flush=True)


def load_independent(root: Path, ordered: pd.DataFrame, common_expected: list[str]) -> np.ndarray:
    rows = []
    keys = []
    for pair in DEFAULT_PAIRS:
        path = root / OUT_SUBDIR / f'sub-{pair:02d}' / 'independent_covariances.npz'
        if not path.exists():
            raise FileNotFoundError(f'{path}; run --all to extract independent covariances')
        with np.load(path, allow_pickle=False) as z:
            c = z['covariances']
            tids = z['trial'].astype(int)
            bands = z['band_names'].astype(str).tolist()
            channels = z['common_channels'].astype(str).tolist()
        if c.shape != (len(tids), len(BANDS), 2, 27, 27):
            raise ValueError(f'Pair {pair}: unexpected covariance dimensions')
        if channels != common_expected or bands != list(BANDS):
            raise ValueError(f'Pair {pair}: channel/band order mismatch')
        if not np.isfinite(c).all() or not np.allclose(c, c.swapaxes(-1,-2), atol=1e-7):
            raise ValueError(f'Pair {pair}: invalid covariance')
        if np.min(np.linalg.eigvalsh(c)) <= 0:
            raise ValueError(f'Pair {pair}: non-SPD covariance')
        rows.append(c)
        keys.extend((pair, int(t)) for t in tids)
    expected_keys = list(map(tuple, ordered[['pair', 'trial']].to_numpy(int)))
    if keys != expected_keys:
        raise ValueError('Independent and v0.1 trial ordering differs; refuse silent label mismatch')
    return np.concatenate(rows, axis=0)


def evaluate(root: Path, *, bootstrap_draws=2000):
    full_cov, ordered, common = v1.load_all_covariances(root)
    independent = load_independent(root, ordered, common)
    old, _ = v1.build_views(full_cov, common, ('channel_intra', 'channel_full', 'channel_inter'))
    geom = encode_independent(independent)
    designs = {
        'riem_intra_independent_oas': geom,
        'riem_intra_joint_oas_v01': old['channel_intra'],
        'riem_full_joint_oas_v01': old['channel_full'],
        'riem_inter_joint_oas_v01': old['channel_inter'],
    }
    print(f'{len(ordered)} trials, {ordered.pair.nunique()} pairs; feature sizes: '
          + str({k: v.shape[1] for k,v in designs.items()}), flush=True)
    oof, summary, selected = v1.nested_cv(designs, ordered, bootstrap_draws=bootstrap_draws)
    groups = ordered.pair.to_numpy(int)
    y = ordered.rating_mean.to_numpy(float)
    comparisons = []
    for one, two in [
        ('riem_full_joint_oas_v01', 'riem_intra_independent_oas'),
        ('riem_intra_joint_oas_v01', 'riem_intra_independent_oas')
    ]:
        pred_one = oof[f'condition_plus_{one}'].to_numpy(float)
        pred_two = oof[f'condition_plus_{two}'].to_numpy(float)
        diff, low, high, n_better = v1.pair_bootstrap(y, pred_two, pred_one, groups,
                                                      draws=bootstrap_draws)
        comparisons.append({'model_1': one, 'model_2': two,
                            'pair_avg_MAE_1_minus_2': diff, 'CI95_low': low,
                            'CI95_high': high, 'n_pairs_model1_better': n_better})
    folder = root / OUT_SUBDIR
    folder.mkdir(parents=True, exist_ok=True)
    oof.to_csv(folder / 'oof_predictions.csv', index=False)
    summary.to_csv(folder / 'summary.csv', index=False)
    selected.to_csv(folder / 'chosen_parameters.csv', index=False)
    pd.DataFrame(comparisons).to_csv(folder / 'paired_model_comparisons.csv', index=False)
    (folder / 'evaluation_info.json').write_text(json.dumps({
        'version': VERSION, 'purpose': 'Independent intra A/B OAS vs v0.1 joint OAS views',
        'n_pairs': int(ordered.pair.nunique()), 'n_trials': len(ordered),
        'cv': '5 outer GroupKFold / 4 inner GroupKFold by pair',
        'target': 'Joint Agency subjective trial mean',
        'covariance': 'OAS on each person separately, same continuous band filters and nonoverlap trial samples',
        'bands': BANDS, 'models': {k: x.shape[1] for k,x in designs.items()},
        'metric': 'Log-Euclidean SPD, symmetric logarithm, standardized Ridge residual over train-only condition means',
        'warnings': [
            'Results exploratory: repeated analysis on the same 30 pairs creates selection bias.',
            'Within-person spatial covariance does not prove interbrain coupling.',
            'The full model includes musical common-input effects, not necessarily interaction.',
            'The paired comparison is a retrospective cross-validated model comparison, not confirmatory evidence.'
        ]}, indent=2))
    print('\nV02 INDEPENDENT INTRA VS JOINT OAS:', flush=True)
    print(summary.round(5).to_string(index=False), flush=True)
    print('\nPAIRED MODEL COMPARISONS (negative means model_1 better):', flush=True)
    print(pd.DataFrame(comparisons).round(5).to_string(index=False), flush=True)
    print(f'\nSAVED: {folder} | v0.1 files unchanged', flush=True)
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--pair', type=int)
    group.add_argument('--all', action='store_true')
    group.add_argument('--evaluate', action='store_true')
    ap.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--bootstrap-draws', type=int, default=2000)
    args = ap.parse_args(argv)
    root = args.root.expanduser().resolve()
    if args.evaluate:
        evaluate(root, bootstrap_draws=args.bootstrap_draws)
    else:
        for pair in DEFAULT_PAIRS if args.all else [args.pair]:
            extract_pair(root, pair, force=args.force)


if __name__ == '__main__':
    main()
