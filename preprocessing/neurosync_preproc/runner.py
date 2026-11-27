"""Dataset inspection and reproducible per-pair pipeline orchestration."""
import argparse
import json
import logging
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import mne
from .settings import load_config, paths_from_config
from .metadata import load_behavior, load_events, build_trial_timing, event_block_audit, sidecar_info
from .processing import process_person
from .windows import extract_windows

LOG = logging.getLogger('neurosync')


def locate(dataset, pair):
    stem = f'sub-{pair:02d}_task-jointaction'
    subject = dataset / f'sub-{pair:02d}'
    return {'eeg': subject / 'eeg' / f'{stem}_eeg.vhdr',
            'events': subject / 'eeg' / f'{stem}_events.tsv',
            'eeg_json': subject / 'eeg' / f'{stem}_eeg.json',
            'beh': subject / 'beh' / f'{stem}_beh.tsv'}


def read_timing(files, cfg, raw):
    events, events_source = load_events(files['events'], raw)
    labels = load_behavior(files['beh'], pair=int(files['beh'].parent.parent.name[-2:]),
                           expected_trials=cfg['expected_trials'])
    times, marker = build_trial_timing(
        events, cfg['expected_trials'], cfg['performance_start_offset_seconds'], behavior=labels)
    result = labels.merge(times, on='trial', validate='one_to_one')
    if len(result) != cfg['expected_trials']:
        raise ValueError('Behavior/event count mismatch')
    # Never overwrite the original experimental condition without an audit
    # trail. Pair 02 has a release-specific inversion; require exact agreement
    # between the EEG block markers and musical/constant-pitch ToneSequence.
    result['condition_original'] = result['condition'].astype(int)
    result['condition_corrected'] = result['condition_override_eeg_validated'].astype(bool)
    n_corrected = int(result['condition_corrected'].sum())
    if n_corrected:
        if n_corrected != cfg['expected_trials'] or int(result['pair'].iloc[0]) != 2:
            raise ValueError('Unexpected partial experimental-condition correction')
        from_events = result['event_condition_marker'].map({'S10': 1, 'S11': 0})
        if from_events.isna().any():
            raise ValueError('Cannot correct condition without EEG block markers')
        result['condition'] = from_events.astype(int)
        LOG.warning('Pair 02: corrected 40 condition labels using EEG + ToneSequence. '
                    'Original values preserved in condition_original; ratings unchanged.')
    # Events are in seconds from EEG recording start. If electrodes are originally
    # clock-shifted, we cannot establish a valid multi-brain alignment here.
    if (result['event_S105_s'] > raw.times[-1]).any():
        raise ValueError('Events exceed EEG duration: incompatible clocks')
    if 'event_S105_s' in result and result['event_S105_s'].duplicated().any():
        raise ValueError('Repeated start-of-trial event; manual review required')
    return result, dict(events_source=events_source, test_marker_S1_s=marker,
                        n_events=len(events),
                        n_condition_corrections=n_corrected,
                        condition_correction=('pair02_full_inversion_eeg_and_tone_validated'
                                              if n_corrected else 'none'))


def inspect_pair(dataset, output, cfg, pair):
    files = locate(dataset, pair)
    for key in ('eeg', 'beh'):
        if not files[key].exists():
            raise FileNotFoundError(str(files[key]))
    raw = mne.io.read_raw_brainvision(str(files['eeg']), preload=False, verbose='ERROR')
    sidecar = sidecar_info(files['eeg_json'])
    record = dict(pair=pair, eeg_file=str(files['eeg']), n_raw_channels=len(raw.ch_names),
                  duration_seconds=round(float(raw.times[-1]), 2),
                  sfreq_hz=float(raw.info['sfreq']),
                  sidecar_sfreq_hz=sidecar.get('SamplingFrequency'),
                  sidecar_line_hz=sidecar.get('PowerLineFrequency'),
                  first_32_channels=raw.ch_names[:32],
                  second_32_channels=raw.ch_names[32:64])
    if len(raw.ch_names) < 64:
        raise ValueError(f'Expected 64-channel hyperscanning EEG, got {len(raw.ch_names)}')
    if 'SamplingFrequency' in sidecar and not np.isclose(
            float(sidecar['SamplingFrequency']), float(raw.info['sfreq'])):
        raise ValueError('Sampling rate in sidecar does not match BrainVision header')
    if 'PowerLineFrequency' in sidecar and not np.isclose(
            float(sidecar['PowerLineFrequency']), cfg['line_frequency_hz']):
        raise ValueError('60Hz line frequency setting disagrees with dataset EEG sidecar')
    # Save the complete event classification even if subsequent alignment
    # validation fails. No EEG samples are loaded at this stage.
    event_df, _ = load_events(files['events'], raw)
    inspection_dir = output / 'inspection'
    inspection_dir.mkdir(parents=True, exist_ok=True)
    event_audit, _ = event_block_audit(event_df, cfg['expected_trials'])
    event_audit.to_csv(inspection_dir / f'sub-{pair:02d}_event_audit.csv', index=False)
    times, note = read_timing(files, cfg, raw)
    record.update(note)
    record.update(n_behavior_trials=len(times),
                  n_timing_usable=int((np.isfinite(times.performance_start_s) &
                                       np.isfinite(times.performance_end_s)).sum()),
                  timing_note_counts=times.timing_note.value_counts().to_dict(),
                  estimated_windows_before_QC=int(sum(
                      max(0, 1 + int(np.floor((end - begin - cfg['window_seconds']) /
                                                cfg['window_stride_seconds'])))
                      for begin, end in zip(times.performance_start_s,
                                            times.performance_end_s)
                      if np.isfinite(begin) and np.isfinite(end))))
    return record


def run_pair(dataset, output, cfg, pair, force=False, skip_ica=False):
    dest = output / f'sub-{pair:02d}'
    dest.mkdir(parents=True, exist_ok=True)
    marker = dest / 'complete.json'
    if marker.exists() and not force:
        old = json.loads(marker.read_text())
        if bool(old.get('ica_skipped', False)) == bool(skip_ica):
            LOG.info('Pair %02d: complete.json already exists. Skipping; use --force to rerun.', pair)
            return old
        LOG.info('Pair %02d: ICA mode changed; reprocessing rather than trusting debug output.', pair)
    if marker.exists():
        marker.unlink()
    inspection = inspect_pair(dataset, output, cfg, pair)
    files = locate(dataset, pair)
    raw_headers = mne.io.read_raw_brainvision(str(files['eeg']), preload=False, verbose='ERROR')
    trials, event_qc = read_timing(files, cfg, raw_headers)
    del raw_headers
    trials.to_csv(dest / 'trial_metadata_before_QC.csv', index=False)
    LOG.info('Pair %02d: cleaning person A', pair)
    a, qc_a = process_person(files['eeg'], 'A', cfg, dest, skip_ica=skip_ica)
    LOG.info('Pair %02d: cleaning person B', pair)
    b, qc_b = process_person(files['eeg'], 'B', cfg, dest, skip_ica=skip_ica)
    LOG.info('Pair %02d: extracting synchronized A/B windows', pair)
    window_qc = extract_windows(a, b, trials, cfg, dest)
    if window_qc['windows_kept'] == 0:
        raise RuntimeError('No windows survived QC; review event timing, filter and thresholds')
    summary = {
        'pair': pair, 'completed_utc': datetime.now(timezone.utc).isoformat(),
        'pipeline': 'NeuroSync_preprocessing_v0.4.0', 'ica_skipped': bool(skip_ica),
        'inspection': inspection, 'event_alignment': event_qc,
        'subject_A': qc_a, 'subject_B': qc_b,
        'windows': window_qc,
        'configuration': {k: str(v) if isinstance(v, Path) else v
                          for k, v in cfg.items()},
        'warnings': [
            'Temporal windows are correlated within trial/pair; split train/test by pair.',
            'Mean rating is subjective joint-agency, not objectively measured cooperation.',
            'Bilateral brain synchrony may reflect shared music/audio/movement; use surrogate controls.',
            'ICA component classifications and bad-channel detection require human QC.'
        ]
    }
    marker.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    if not skip_ica and (qc_a['ica']['max_iter_reached'] or qc_b['ica']['max_iter_reached']):
        LOG.warning('Pair %02d: ICA reached iteration limit in at least one participant; QC review required', pair)
    LOG.info('Pair %02d: DONE, %d/%d windows survived, %d/%d trials represented',
             pair, window_qc['windows_kept'], window_qc['windows_candidate'],
             window_qc['trials_with_windows'], cfg['expected_trials'])
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='NeuroSync EEG hyperscanning inspection + complete preprocessing')
    parser.add_argument('command', choices=['inspect', 'preprocess'])
    parser.add_argument('--pair', type=int, help='Pair number 1..32 (e.g., --pair 1)')
    parser.add_argument('--all', action='store_true', help='Process all pairs sequentially')
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[2],
                        help='NeuroSync project root (defaults to parent of preprocessing/)')
    parser.add_argument('--config', type=Path,
                        default=Path(__file__).resolve().parents[1] / 'config.yaml')
    parser.add_argument('--force', action='store_true', help='Redo completed pair')
    parser.add_argument('--skip-ica', action='store_true',
                        help='Debug only: skip ICA and ICLabel, not intended for final PLV')
    args = parser.parse_args(argv)
    if args.all == (args.pair is not None):
        parser.error('Specify exactly one of --pair N or --all')
    if args.pair is not None and not 1 <= args.pair <= 32:
        parser.error('--pair must be in 1..32')
    cfg = load_config(args.config)
    dataset, output = paths_from_config(cfg, args.root)
    if not dataset.is_dir():
        parser.error(f'Dataset not found: {dataset}')
    output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)s | %(message)s',
                        handlers=[logging.StreamHandler(sys.stdout)], force=True)
    LOG.info('DATASET=%s', dataset)
    LOG.info('OUTPUT =%s', output)
    pairs = range(1, 33) if args.all else [args.pair]
    summaries = []
    failed = []
    for pair in pairs:
        try:
            if args.command == 'inspect':
                record = inspect_pair(dataset, output, cfg, pair)
                inspection_dir = output / 'inspection'
                inspection_dir.mkdir(exist_ok=True)
                (inspection_dir / f'sub-{pair:02d}.json').write_text(
                    json.dumps(record, indent=2, ensure_ascii=False))
                LOG.info('Pair %02d: %d chans, %.0f Hz, %d/%d usable trials',
                         pair, record['n_raw_channels'], record['sfreq_hz'],
                         record['n_timing_usable'], cfg['expected_trials'])
            else:
                record = run_pair(dataset, output, cfg, pair,
                                  force=args.force, skip_ica=args.skip_ica)
            summaries.append(record)
        except Exception as err:
            LOG.error('Pair %02d failed: %s', pair, err)
            failed.append({'pair': pair, 'error': str(err),
                           'traceback': traceback.format_exc()})
            if not args.all:
                traceback.print_exc()
    pd.DataFrame([dict(pair=d.get('pair'),
                       sfreq_hz=d.get('sfreq_hz', d.get('inspection',{}).get('sfreq_hz')),
                       n_timing_usable=d.get('n_timing_usable',
                                             d.get('inspection',{}).get('n_timing_usable')),
                       windows_kept=d.get('windows',{}).get('windows_kept'))
                  for d in summaries]).to_csv(output / f'{args.command}_summary.csv', index=False)
    if failed:
        (output / f'{args.command}_errors.json').write_text(
            json.dumps(failed, indent=2))
        LOG.error('%s finished with %d failures. See errors JSON.', args.command, len(failed))
        return 1
    LOG.info('%s finished successfully for %d pair(s)', args.command, len(summaries))
    return 0
