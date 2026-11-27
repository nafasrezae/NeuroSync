"""Data-validated NeuroSync functional connectivity runner.

Builds window-level and trial-level PLV. Optional trial-level wPLI uses multiple
NON-overlapping 4s epochs and DPSS spectra, and is marked exploratory.
Never modifies preprocessing inputs, never imputes empty trials, and never
mixes pairs/trials when computing features.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import logging
import traceback
from datetime import datetime, timezone
from pathlib import Path

import mne
import numpy as np
import pandas as pd

from .metrics import continuous_analytic, plv_adjacency, greedy_nonoverlap_indices, multitaper_band_wpli
from .features import node_strengths, graph_features

LOG = logging.getLogger('neurosync-connectivity')
VERSION = '0.1.0'
DEFAULT_EXCLUDED = (2, 5)


def config_signature(config, compute_wpli):
    return hashlib.sha256(json.dumps({'config': config, 'compute_wpli': compute_wpli},
                                  sort_keys=True).encode()).hexdigest()


def source_signature(source: Path):
    """Detect a newly preprocessed pair; never silently reuse stale graphs."""
    critical = ['complete.json', 'aligned_windows.npz', 'trial_metadata.csv',
                'window_metadata.csv', 'A_clean_raw.fif', 'B_clean_raw.fif']
    stamps = []
    for name in critical:
        f = source / name
        if not f.is_file():
            raise FileNotFoundError(str(f))
        stat = f.stat()
        stamps.append([name, stat.st_size, stat.st_mtime_ns])
    return hashlib.sha256(json.dumps(stamps).encode()).hexdigest()


def _as_bool(series):
    s = series.astype(str).str.lower()
    if not s.isin(('true', 'false', '1', '0')).all():
        raise ValueError('window_metadata.kept contains unexpected values')
    return s.isin(('true', '1'))


def load_pair_inputs(source: Path):
    """Load exact v0.5 output schema, verify metadata and retained-window mapping."""
    required = ['complete.json', 'trial_metadata.csv', 'window_metadata.csv',
                'aligned_windows.npz', 'A_clean_raw.fif', 'B_clean_raw.fif']
    for filename in required:
        if not (source / filename).is_file():
            raise FileNotFoundError(str(source / filename))
    provenance = json.loads((source / 'complete.json').read_text())
    if provenance.get('ica_skipped', False):
        raise ValueError(f'{source}: preprocessing used --skip-ica; do not use for modeling')
    trial_meta = pd.read_csv(source / 'trial_metadata.csv')
    win_meta = pd.read_csv(source / 'window_metadata.csv')
    if len(trial_meta) != 40 or set(trial_meta.trial.astype(int)) != set(range(1,41)):
        raise ValueError('Expected exactly trials 1..40 in trial_metadata.csv')
    if trial_meta.trial.duplicated().any():
        raise ValueError('Duplicate trial numbers')
    required_window = {'trial','kept','data_index','start_s','end_s','rating_A','rating_B','rating_mean'}
    if not required_window.issubset(win_meta.columns):
        raise ValueError(f'window_metadata missing: {required_window-set(win_meta.columns)}')
    windows_kept = win_meta.loc[_as_bool(win_meta.kept)].copy()
    if len(windows_kept) == 0:
        raise ValueError('No retained EEG windows')
    windows_kept['data_index'] = windows_kept['data_index'].astype(int)
    windows_kept = windows_kept.sort_values('data_index').reset_index(drop=True)
    if not np.array_equal(windows_kept.data_index.to_numpy(), np.arange(len(windows_kept))):
        raise ValueError('Kept data_index must cover exactly 0..N-1')
    if not windows_kept['trial'].isin(trial_meta['trial']).all():
        raise ValueError('Window references unknown trial')
    # No silent tampering with labels or trial mapping.
    label_lookup = trial_meta.set_index('trial')
    for key in ('rating_A','rating_B','rating_mean'):
        expected = label_lookup.loc[windows_kept.trial.astype(int), key].to_numpy(dtype=float)
        observed = windows_kept[key].to_numpy(dtype=float)
        if not np.allclose(expected, observed, atol=1e-6, rtol=0):
            raise ValueError(f'Mismatched {key} in trial vs window CSV')
    with np.load(source / 'aligned_windows.npz', allow_pickle=False) as f:
        eeg = np.asarray(f['eeg'], dtype=np.float32)
        fs = float(f['sampling_rate_hz'].ravel()[0])
        names_a = f['channel_names_A'].astype(str).tolist()
        names_b = f['channel_names_B'].astype(str).tolist()
        common = f['scalp_channel_names'].astype(str).tolist()
    if eeg.ndim != 4 or eeg.shape[:3] != (len(windows_kept), 2, 27):
        raise ValueError(f'Expected EEG [N,2,27,T]; found {eeg.shape}')
    if not np.isfinite(eeg).all() or fs <= 0:
        raise ValueError('Invalid EEG values or sampling rate')
    if len(common) != 27 or len(set(common)) != 27:
        raise ValueError('Invalid canonical EEG channel list')
    if names_a != [f'A_{x}' for x in common] or names_b != [f'B_{x}' for x in common]:
        raise ValueError('Unexpected channel ordering or participant names')
    if not np.allclose(windows_kept.end_s - windows_kept.start_s,
                       eeg.shape[-1] / fs, atol=1.1 / fs):
        raise ValueError('Window duration inconsistent with EEG samples')
    return provenance, trial_meta, windows_kept, eeg, fs, names_a, names_b, common


def run_pair(root, config, pair, *, compute_wpli=True, force=False):
    source = root / config['source_dir'] / f'sub-{pair:02d}'
    out = root / config['output_dir'] / f'sub-{pair:02d}'
    sig = config_signature(config, compute_wpli)
    input_sig = source_signature(source)
    done_file = out / 'complete.json'
    if done_file.exists() and not force:
        previous = json.loads(done_file.read_text())
        if previous.get('config_signature') != sig or previous.get('source_signature') != input_sig:
            raise RuntimeError(f'{out}: input EEG or settings changed. Rerun --force.')
        for filename in ('window_features.csv','trial_features.csv','window_targets.csv',
                         'trial_targets.csv','window_plv.npz','trial_connectivity.npz'):
            if not (out / filename).exists():
                raise RuntimeError(f'{out}: missing {filename}; use --force')
        LOG.info('Pair %02d: connectivity output already complete; skipping', pair)
        return previous

    (out).mkdir(parents=True, exist_ok=True)
    if done_file.exists():
        done_file.unlink()
    provenance, trials, windows, eeg, fs, names_a, names_b, canonical = load_pair_inputs(source)
    bands_names = list(config['bands_hz'])
    bands = [list(map(float, config['bands_hz'][b])) for b in bands_names]
    n_band, n_windows, n_channels = len(bands), len(windows), 54

    raw_a = mne.io.read_raw_fif(source / 'A_clean_raw.fif', preload=False, verbose='ERROR')
    raw_b = mne.io.read_raw_fif(source / 'B_clean_raw.fif', preload=False, verbose='ERROR')
    try:
        if not np.isclose(fs, raw_a.info['sfreq']) or not np.isclose(fs, raw_b.info['sfreq']):
            raise ValueError('Sampling rates disagree across NPZ and FIF')
        if raw_a.n_times != raw_b.n_times:
            raise ValueError('A/B cleaned raw lengths differ')
        if not all(ch in raw_a.ch_names for ch in names_a):
            raise ValueError('A cleaned FIF lacks expected EEG channels')
        if not all(ch in raw_b.ch_names for ch in names_b):
            raise ValueError('B cleaned FIF lacks expected EEG channels')
        continuous = np.vstack((raw_a.get_data(picks=names_a),
                                raw_b.get_data(picks=names_b))).astype(np.float32)
    finally:
        raw_a.close()
        raw_b.close()

    if not np.isfinite(continuous).all():
        raise ValueError('Continuous cleaned FIF contains NaNs/Infs')
    if config.get('validate_original_windows', True):
        test_indices = sorted(set([0, n_windows // 2, n_windows - 1]))
        for ix in test_indices:
            start = int(round(float(windows.loc[ix, 'start_s']) * fs))
            stop = start + eeg.shape[-1]
            if start < 0 or stop > continuous.shape[-1]:
                raise ValueError('Window outside cleaned raw')
            original = eeg[ix].reshape(54, -1)
            delta = np.max(np.abs(original - continuous[:, start:stop]))
            if delta > 2e-7:  # 0.2 uV: accommodates FIF float32 quantization
                raise ValueError(f'FIF/NPZ mismatch: window {ix}, max difference {delta*1e6:.4f} uV')

    win_plv = np.zeros((n_windows, n_band, n_channels, n_channels), dtype=np.float32)
    win_nodes = np.zeros((n_windows, n_band, n_channels, 2), dtype=np.float32)
    # Keep behavioral targets OUT of all feature tables and graph arrays.
    # Otherwise a future model can accidentally learn ratings as inputs.
    win_feature_rows = [dict(pair=pair, data_index=int(r.data_index),
                             trial=int(r.trial), start_s=float(r.start_s))
                        for r in windows.itertuples(index=False)]
    # Filter *continuous EEG* once per band, not each short window.
    for b, (bandname, band) in enumerate(zip(bands_names, bands)):
        LOG.info('Pair %02d: continuous %s %s Hz -> PLV for %d windows',
                 pair, bandname, band, n_windows)
        z = continuous_analytic(continuous, fs, band, order=int(config['iir_order']))
        for ix, r in windows.iterrows():
            start = int(round(float(r['start_s']) * fs))
            stop = start + eeg.shape[-1]
            if start < 0 or stop > z.shape[-1]:
                raise ValueError(f'PLV window {ix} outside continuous recording')
            adj = plv_adjacency(z[:, start:stop], config['phase_decimation'])
            win_plv[ix, b] = adj
            win_nodes[ix, b] = node_strengths(adj, 27)
            win_feature_rows[ix].update(graph_features(adj, canonical, bandname))
        del z
    del continuous
    window_feat = pd.DataFrame(win_feature_rows)

    trial_plv, trial_wpli, trial_dwpli, trial_nodes = [], [], [], []
    trial_feature_rows, trial_ids, n_per_trial, n_nonoverlap = [], [], [], []
    warned = 0
    for r in trials.sort_values('trial').itertuples(index=False):
        tid = int(r.trial)
        relevant = windows[windows.trial.astype(int) == tid]
        indices = relevant.data_index.to_numpy(dtype=int)
        if not len(indices):
            continue   # Preserve absent trials in separate QC report, never invent graphs.
        current = win_plv[indices].mean(axis=0)
        trial_plv.append(current)
        trial_nodes.append(np.stack([node_strengths(current[b], 27) for b in range(n_band)]))
        trial_ids.append(tid)
        n_per_trial.append(len(indices))
        starts = relevant.start_s.to_numpy(dtype=float)
        chosen = greedy_nonoverlap_indices(starts, eeg.shape[-1] / fs)
        n_nonoverlap.append(len(chosen))
        if compute_wpli:
            # [selected,2,27,T] -> [selected,54,T]  
            series = eeg[indices[chosen]].reshape(len(chosen), 54, eeg.shape[-1])
            w, dw, observations = multitaper_band_wpli(
                series, fs, bands,
                nw=config['wpli_dpss_NW'],
                n_tapers=config['wpli_dpss_tapers'],
                min_windows=config['wpli_min_nonoverlap_windows'])
            if len(chosen) < config['wpli_min_nonoverlap_windows']:
                warned += 1
        else:
            w = np.full_like(current, np.nan)
            dw = np.full_like(current, np.nan)
            observations = 0
        trial_wpli.append(w)
        trial_dwpli.append(dw)
        info = dict(pair=pair, trial=tid, n_windows=int(len(indices)),
                    n_nonoverlap_windows=int(len(chosen)),
                    wpli_observations=int(observations),
                    wpli_available=bool(np.isfinite(w).all()))
        for b, bn in enumerate(bands_names):
            info.update(graph_features(current[b], canonical, bn))
            # wPLI is positive, valid for graph summary only if available.
            if np.isfinite(w[b]).all():
                info.update(graph_features(w[b], canonical, bn+'_wpli'))
        trial_feature_rows.append(info)

    assert len(trial_ids) > 0
    trial_plv = np.stack(trial_plv)
    trial_wpli = np.stack(trial_wpli)
    trial_dwpli = np.stack(trial_dwpli)
    trial_nodes = np.stack(trial_nodes)
    trial_feat = pd.DataFrame(trial_feature_rows)
    # Missing wPLI features are NaN, not zero. Behavioral ratings and task
    # conditions are written to SEPARATE target files to prevent leakage.
    trial_feat.to_csv(out / 'trial_features.csv', index=False)
    window_feat.to_csv(out / 'window_features.csv', index=False)
    wtargets = windows[['data_index','trial','rating_A','rating_B','rating_mean']].copy()
    wtargets.insert(0, 'pair', pair)
    wtargets.to_csv(out / 'window_targets.csv', index=False)
    ttargets = trials.loc[trials.trial.astype(int).isin(trial_ids),
        ['trial','rating_A','rating_B','rating_mean','rating_absdiff','condition','tone_sequence']].copy()
    ttargets.insert(0, 'pair', pair)
    ttargets = ttargets.sort_values('trial').reset_index(drop=True)
    ttargets.to_csv(out / 'trial_targets.csv', index=False)
    np.savez_compressed(
        out / 'window_plv.npz',
        plv=win_plv, node_strengths=win_nodes,
        trial=windows.trial.to_numpy(dtype=np.int16),
        data_index=windows.data_index.to_numpy(dtype=np.int32),
        start_s=windows.start_s.to_numpy(dtype=np.float64),
        band_names=np.array(bands_names), band_bounds_hz=np.array(bands),
        channel_names=np.array(names_a+names_b), sampling_rate_hz=np.array(fs))
    np.savez_compressed(
        out / 'trial_connectivity.npz',
        plv=trial_plv,
        wpli=trial_wpli,
        wpli2_debiased=trial_dwpli,
        node_strengths=trial_nodes,
        trial=np.array(trial_ids, dtype=np.int16),
        n_windows=np.array(n_per_trial, dtype=np.int16),
        n_nonoverlap_windows=np.array(n_nonoverlap, dtype=np.int16),
        band_names=np.array(bands_names), band_bounds_hz=np.array(bands),
        channel_names=np.array(names_a+names_b), sampling_rate_hz=np.array(fs))
    missing = sorted(set(range(1,41)) - set(trial_ids))
    interpolated = dict(A=provenance.get('subject_A', {}).get('bad_channels', []),
                        B=provenance.get('subject_B', {}).get('bad_channels', []))
    result = dict(pair=pair, version=VERSION,
                  completed_utc=datetime.now(timezone.utc).isoformat(),
                  config_signature=sig, source_signature=input_sig, bands_hz=config['bands_hz'],
                  n_channels_per_brain=27, n_nodes=54, n_windows=n_windows,
                  n_trials=len(trial_ids), missing_trials=missing,
                  n_trials_wpli_available=int(np.isfinite(trial_wpli).all(axis=(1,2,3)).sum()),
                  n_trials_wpli_unavailable=warned if compute_wpli else len(trial_ids),
                  wpli_computed=compute_wpli,
                  interpolated_channels=interpolated,
                  ica_iteration_flags={p:provenance.get(f'subject_{p}',{}).get('ica',{}).get('max_iter_reached') for p in ('A','B')},
                  warnings=[
                      'Windows from same trial and pair are correlated; use grouped CV by pair.',
                      'Joint agency mean is subjective rating, not an objective collaboration score.',
                      'PLV may reflect common auditory/motor drive and volume conduction.',
                      'Temporal 4s windows are short for delta (1-4 Hz); validate stability.',
                      'Trial wPLI from a few tapered nonoverlapping windows is exploratory, not ground truth.',
                      'Sensor-level networks and interpolated channels need sensitivity checks.',
                      'Visual review of ICA and EEG channel QC is required before publication.'
                  ])
    done_file.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    LOG.info('Pair %02d: SAVED %d windows, %d trials, wPLI available for %d trials',
             pair, n_windows, len(trial_ids), result['n_trials_wpli_available'])
    return result


def export_summary(output_root: Path):
    summaries, frames_trial, frames_window, targets_trial, targets_window = [], [], [], [], []
    for d in sorted(output_root.glob('sub-[0-9][0-9]')):
        done = d / 'complete.json'
        if not done.is_file():
            continue
        summaries.append(json.loads(done.read_text()))
        for kind, dest in (('trial', frames_trial), ('window', frames_window)):
            path = d / f'{kind}_features.csv'
            if path.exists():
                dest.append(pd.read_csv(path))
            target_path = d / f'{kind}_targets.csv'
            if target_path.exists():
                (targets_trial if kind == 'trial' else targets_window).append(pd.read_csv(target_path))
    if summaries:
        fields = ['pair','n_windows','n_trials','n_trials_wpli_available','n_trials_wpli_unavailable','missing_trials','interpolated_channels']
        pd.DataFrame([{k:r.get(k) for k in fields} for r in summaries]).to_csv(output_root / 'summary_by_pair.csv', index=False)
    if frames_trial:
        pd.concat(frames_trial, ignore_index=True).to_csv(output_root / 'trial_features_all.csv', index=False)
    if frames_window:
        pd.concat(frames_window, ignore_index=True).to_csv(output_root / 'window_features_all.csv', index=False)
    if targets_trial:
        pd.concat(targets_trial, ignore_index=True).to_csv(output_root / 'trial_targets_all.csv', index=False)
    if targets_window:
        pd.concat(targets_window, ignore_index=True).to_csv(output_root / 'window_targets_all.csv', index=False)
    return len(summaries)


def main(argv=None):
    parser = argparse.ArgumentParser(description='NeuroSync multilayer EEG PLV + exploratory trial wPLI')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--pair', type=int, help='Pair number 1..32')
    group.add_argument('--all', action='store_true', help='Process 30 pairs, excluding 02(QC) and 05(missing EEG)')
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[2],
                        help='NeuroSync folder containing preprocessing/ and outputs/')
    parser.add_argument('--config', type=Path, default=Path(__file__).resolve().parents[1]/'config.json')
    parser.add_argument('--include-pair-02', action='store_true', help='Explicitly opt into QC-flagged pair 02')
    parser.add_argument('--no-wpli', action='store_true', help='PLV only; trial wPLI arrays filled with NaN')
    parser.add_argument('--force', action='store_true', help='Recompute existing outputs')
    args = parser.parse_args(argv)
    if args.pair is not None and not 1 <= args.pair <= 32:
        parser.error('--pair must be in 1..32')
    if args.pair == 2 and not args.include_pair_02:
        parser.error('Pair 02 needs extra QC; pass --include-pair-02 deliberately')
    if args.pair == 5:
        parser.error('Pair 05 is missing EEG; cannot compute connectivity')
    config = json.loads(args.config.read_text())
    root = args.root.expanduser().resolve()
    output = root / config['output_dir']
    output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)s | %(message)s')
    pairs = [i for i in range(1,33) if i not in DEFAULT_EXCLUDED]
    if args.include_pair_02 and args.all:
        pairs.insert(1,2)
    if args.pair is not None:
        pairs = [args.pair]
    errors = []
    LOG.info('Project root=%s | pairs=%s', root, pairs)
    for pair in pairs:
        try:
            run_pair(root, config, pair, compute_wpli=not args.no_wpli, force=args.force)
        except Exception as exc:
            errors.append({'pair':pair, 'exception':repr(exc), 'traceback':traceback.format_exc()})
            LOG.error('Pair %02d failed: %s', pair, exc)
            if args.pair is not None:
                LOG.error(traceback.format_exc())
    n = export_summary(output)
    if errors:
        (output/'errors.json').write_text(json.dumps(errors, indent=2))
        LOG.error('%d pair(s) failed. %d pair(s) have completed outputs.', len(errors), n)
        return 1
    LOG.info('All requested pairs processed. %d total pairs with complete connectivity outputs.', n)
    return 0
