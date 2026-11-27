"""Pairwise synchronized windows; joint rejection prevents trial misalignment."""
from pathlib import Path
import numpy as np
import pandas as pd
import mne
from .sensors import base_name


def extract_windows(raw_a, raw_b, trial_table, cfg, out_dir):
    out_dir = Path(out_dir)
    fs = float(raw_a.info['sfreq'])
    if abs(fs - raw_b.info['sfreq']) > 1e-6 or raw_a.n_times != raw_b.n_times:
        raise ValueError('EEG person A/B do not have the same sample clock / length!')
    n_recorded = int(cfg['expected_eeg_channels_per_person'])
    if len(raw_a.ch_names) != n_recorded or len(raw_b.ch_names) != n_recorded:
        raise ValueError('Unexpected per-person recorded channel count')
    picks_a = mne.pick_types(raw_a.info, eeg=True, exclude=[])
    picks_b = mne.pick_types(raw_b.info, eeg=True, exclude=[])
    names_a = [raw_a.ch_names[i] for i in picks_a]
    names_b = [raw_b.ch_names[i] for i in picks_b]
    canonical_a = [base_name(name) for name in names_a]
    canonical_b = [base_name(name) for name in names_b]
    if canonical_a != canonical_b:
        raise ValueError(f'A/B scalp EEG channel lists disagree: {canonical_a} != {canonical_b}')
    if len(canonical_a) != len(set(canonical_a)):
        raise ValueError('Duplicated scalp EEG channel labels')
    nch = len(names_a)
    if nch == 0:
        raise ValueError('No EEG channels to export')
    expected_scalp = cfg.get('expected_scalp_eeg_channels_per_person')
    if expected_scalp is not None and nch != int(expected_scalp):
        raise ValueError(f'Expected {expected_scalp} scalp EEG channels, found {nch}')
    ns = int(round(cfg['window_seconds'] * fs))
    stride = int(round(cfg['window_stride_seconds'] * fs))
    if ns <= 0 or stride <= 0:
        raise ValueError('Invalid window/stride')
    rows = []
    kept = []
    maxabs = float(cfg['absolute_amplitude_reject_uv']) * 1e-6
    ptp = float(cfg['peak_to_peak_reject_uv']) * 1e-6
    for _, rec in trial_table.iterrows():
        trial = int(rec['trial'])
        begin, end = float(rec['performance_start_s']), float(rec['performance_end_s'])
        if not (np.isfinite(begin) and np.isfinite(end)):
            continue  # Trial-level table retains missing timing reason.
        start = int(np.ceil(begin * fs))
        stop = int(np.floor(end * fs))
        if stop > raw_a.n_times or start < 0:
            raise ValueError(f'Trial {trial} outside EEG duration; event clock mismatch')
        candidate = 0
        for s in range(start, stop - ns + 1, stride):
            data_a = raw_a.get_data(picks=picks_a, start=s, stop=s + ns)
            data_b = raw_b.get_data(picks=picks_b, start=s, stop=s + ns)
            stacked = np.stack((data_a, data_b)).astype('float32')
            candidate += 1
            reason = 'OK'
            if not np.isfinite(stacked).all():
                reason = 'NONFINITE'
            elif np.abs(stacked).max() > maxabs:
                reason = 'ABS_AMPLITUDE'
            elif np.ptp(stacked, axis=-1).max() > ptp:
                reason = 'PEAK_TO_PEAK'
            ix = len(kept) if reason == 'OK' else -1
            if reason == 'OK':
                kept.append(stacked)
            rows.append(dict(trial=trial, candidate_window=candidate,
                             start_s=round(s / fs, 5), end_s=round((s + ns)/fs, 5),
                             kept=bool(reason == 'OK'), drop_reason=reason,
                             data_index=ix,
                             rating_A=float(rec['rating_A']),
                             rating_B=float(rec['rating_B']),
                             rating_mean=float(rec['rating_mean']),
                             rating_absdiff=float(rec['rating_absdiff']),
                             block=int(rec['block']), condition=int(rec['condition']),
                             tone_sequence=int(rec['tone_sequence'])))
    meta = pd.DataFrame(rows, columns=[
        'trial', 'candidate_window', 'start_s', 'end_s', 'kept', 'drop_reason',
        'data_index', 'rating_A', 'rating_B', 'rating_mean', 'rating_absdiff',
        'block', 'condition', 'tone_sequence'
    ])
    meta.to_csv(out_dir / 'window_metadata.csv', index=False)
    if kept:
        data = np.stack(kept, axis=0)
    else:
        data = np.empty((0, 2, nch, ns), dtype=np.float32)
    np.savez_compressed(out_dir / 'aligned_windows.npz', eeg=data,
                        sampling_rate_hz=np.array([fs]),
                        channel_names_A=np.asarray(names_a),
                        channel_names_B=np.asarray(names_b),
                        scalp_channel_names=np.asarray(canonical_a))
    counts = meta.groupby('trial')['kept'].agg(['sum','count']) if len(meta) else pd.DataFrame()
    trial_out = trial_table.copy()
    trial_out['windows_kept'] = [int(counts.loc[t, 'sum']) if t in counts.index else 0
                                 for t in trial_out['trial']]
    trial_out['windows_candidate'] = [int(counts.loc[t, 'count']) if t in counts.index else 0
                                     for t in trial_out['trial']]
    trial_out.to_csv(out_dir / 'trial_metadata.csv', index=False)
    return {'n_scalp_channels_per_person': nch,
            'windows_kept': len(kept), 'windows_candidate': len(rows),
            'trials_with_windows': int((trial_out.windows_kept > 0).sum()),
            'trials_with_valid_timing': int(np.isfinite(trial_out.performance_start_s).mul(
                np.isfinite(trial_out.performance_end_s)).sum()),
            'data_shape': list(data.shape)}
