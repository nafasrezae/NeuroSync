"""Behavioral labels and validated EEG event alignment for the Joint Agency dataset.

Do NOT infer rated trial identity from the last five S105 triggers: recordings
may contain interrupted starts, extra performances, or missing S1/solo triggers.
Only accept an unambiguous sequence of five completed, dual-performer,
S106-terminated trials per each of eight consecutive S107-delimited blocks.
"""
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd


def _table(path):
    if not Path(path).exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path, sep=r'\s+', engine='python', encoding='utf-8-sig')


def load_behavior(path, pair, expected_trials=40):
    df = _table(path)
    cols = {'PairNumber', 'ParticipantNumber', 'TrialNumber', 'JointAgencyRatings',
            'BlockNumber', 'ExperimentalCondition', 'ToneSequence', 'PartPerformed'}
    if not cols.issubset(df.columns):
        raise ValueError(f'{path}: missing behavior columns {sorted(cols - set(df.columns))}')
    df = df.copy()
    df['person'] = pd.to_numeric(df['ParticipantNumber'], errors='raise').astype(int) % 10
    if not df['person'].isin([1, 2]).all():
        raise ValueError(f'{path}: participants must end in 1 or 2')
    if not (df['PairNumber'].astype(int) == pair).all():
        raise ValueError(f'{path}: mismatched PairNumber')
    df['TrialNumber'] = df['TrialNumber'].astype(int)
    df['JointAgencyRatings'] = pd.to_numeric(df['JointAgencyRatings'], errors='raise')
    if not df['JointAgencyRatings'].between(1, 7).all():
        raise ValueError(f'{path}: ratings out of 1..7')
    if df.duplicated(['TrialNumber', 'person']).any():
        raise ValueError(f'{path}: duplicated trial / person')
    wanted = set(range(1, expected_trials + 1))
    for person in [1, 2]:
        actual = set(df.loc[df.person == person, 'TrialNumber'])
        if actual != wanted:
            raise ValueError(f'{path}: missing/extra trials for person {person}: {sorted(wanted ^ actual)}')
    common = ['BlockNumber', 'ExperimentalCondition', 'ToneSequence']
    for c in common:
        if (df.groupby('TrialNumber')[c].nunique() != 1).any():
            raise ValueError(f'{path}: inconsistent {c} between partners')
    a = df[df.person == 1].set_index('TrialNumber').sort_index()
    b = df[df.person == 2].set_index('TrialNumber').sort_index()
    result = pd.DataFrame({
        'pair': int(pair),
        'trial': a.index,
        'block': a.BlockNumber.to_numpy(dtype=int),
        'condition': a.ExperimentalCondition.to_numpy(dtype=int),
        'tone_sequence': a.ToneSequence.to_numpy(dtype=int),
        'part_A': a.PartPerformed.to_numpy(dtype=int),
        'part_B': b.PartPerformed.to_numpy(dtype=int),
        'rating_A': a.JointAgencyRatings.to_numpy(dtype=float),
        'rating_B': b.JointAgencyRatings.to_numpy(dtype=float),
    })
    result['rating_mean'] = (result.rating_A + result.rating_B) / 2
    result['rating_absdiff'] = abs(result.rating_A - result.rating_B)
    for name in ('MeanSynchronizationPerformance', 'SDSynchronizationPerformance'):
        if name in a:
            result[name] = pd.to_numeric(a[name], errors='coerce').to_numpy(dtype=float)
    return result


def canon_event(value):
    v = str(value).strip().upper()
    if v == 'BOUNDARY':
        return 'BOUNDARY'
    m = re.search(r'\bS\s*0*(\d+)\b', v)
    return 'S' + str(int(m.group(1))) if m else v


def load_events(events_path, raw=None):
    if Path(events_path).exists():
        table = pd.read_csv(events_path, sep='\t')
        if not {'onset', 'trial_type'}.issubset(table.columns):
            raise ValueError(f'{events_path}: expected onset and trial_type')
        df = table[['onset', 'trial_type']].copy()
        df['onset'] = pd.to_numeric(df['onset'], errors='coerce')
        df['code'] = df['trial_type'].map(canon_event)
        df = df.loc[np.isfinite(df.onset) & (df.onset >= 0)]
        df = df.sort_values('onset', kind='stable').reset_index(drop=True)
        return df[['onset', 'code']], 'events.tsv'
    if raw is None:
        raise FileNotFoundError(f'Missing {events_path}; raw must be available for annotations fallback')
    rows = [{'onset': float(a['onset']), 'code': canon_event(a['description'])}
            for a in raw.annotations]
    return pd.DataFrame(rows).sort_values('onset').reset_index(drop=True), 'raw BrainVision annotations'


def _audit_between(events, left, right, block_id):
    block = events.loc[(events.onset > left) & (events.onset < right)].copy()
    starts = block.loc[block.code == 'S105', 'onset'].to_numpy(dtype=float)
    records = []
    for pos, onset in enumerate(starts):
        limit = float(starts[pos + 1]) if pos + 1 < len(starts) else float(right)
        during = block.loc[(block.onset > onset) & (block.onset < limit)]
        previous = block.loc[(block.onset < onset) & block.code.isin(['S10', 'S11']), 'code']
        condition = str(previous.iloc[-1]) if len(previous) else ''
        n2 = int((during.code == 'S2').sum())
        n3 = int((during.code == 'S3').sum())
        n4 = int((during.code == 'S4').sum())
        n128 = int((during.code == 'S128').sum())
        n106 = int((during.code == 'S106').sum())
        # >5 S128 indicates signals beyond five metronome triggers from
        # the left performer. S4 identifies right-performer note onsets.
        # A completed test joint performance should have both plus rating end.
        # Conservative thresholds (6 S4, 10 S128) reject stray triggers,
        # but may miss an atypical real trial -> manual audit in that case.
        dual_notes = 10 <= n128 <= 35 and 6 <= n4 <= 25
        rated_joint = bool(dual_notes and n106 == 1 and (n2 + n3) >= 1)
        if rated_joint:
            signature = 'COMPLETE_DUAL_RATED'
        elif dual_notes and n106:
            signature = 'DUAL_RATED_MISSING_END'
        elif dual_notes:
            signature = 'DUAL_UNRATED_OR_INTERRUPTED'
        elif n4 >= 6:
            signature = 'RIGHT_ACTIVITY_ONLY'
        elif n128 >= 10:
            signature = 'LEFT_ACTIVITY_ONLY'
        else:
            signature = 'INCOMPLETE_OR_UNCLASSIFIED'
        records.append(dict(
            event_block=block_id, start_position=pos + 1,
            n_starts_in_block=len(starts), event_S105_s=float(onset),
            next_S105_or_S107_s=limit,
            condition_marker=condition,
            n_S2=n2, n_S3=n3, n_S4=n4, n_S128=n128,
            n_S106=n106, signature=signature,
            rated_joint_candidate=rated_joint,
        ))
    return records


def _block_segments(events):
    stops = np.sort(events.loc[events.code == 'S107', 'onset'].to_numpy(dtype=float))
    s1 = np.sort(events.loc[events.code == 'S1', 'onset'].to_numpy(dtype=float))
    if len(s1) > 1:
        raise ValueError(f'Multiple formal S1 markers: {s1.tolist()}')
    marker = float(s1[0]) if len(s1) else None
    # If S1 exists, test S107 starts after S1; otherwise include practice
    # blocks in audit and allow behavior-validated, unique eight-block search.
    if marker is not None:
        stops = stops[stops > marker]
        left = marker
    else:
        left = -1.0
    segments = []
    for idx, right in enumerate(stops):
        segments.append((idx + 1, float(left), float(right)))
        left = float(right)
    return segments, marker


def event_block_audit(events, expected=40):
    """All detectable S107-delimited blocks; saves rows even if mapping fails."""
    segments, marker = _block_segments(events)
    records = []
    for block_id, left, right in segments:
        records.extend(_audit_between(events, left, right, block_id))
    return pd.DataFrame(records, columns=[
        'event_block', 'start_position', 'n_starts_in_block',
        'event_S105_s', 'next_S105_or_S107_s', 'condition_marker',
        'n_S2', 'n_S3', 'n_S4', 'n_S128', 'n_S106', 'signature',
        'rated_joint_candidate',
    ]), marker


def _match_blocks(audit, block_ids, behavior=None):
    chosen = []
    counts = []
    for new_block, old_block in enumerate(block_ids, start=1):
        rec = audit.loc[audit.event_block == old_block]
        j = rec.loc[rec.rated_joint_candidate].sort_values('event_S105_s')
        counts.append(len(j))
        if len(j) != 5:
            return None, f'blocks rated-joint counts={counts}; require exactly five per block'
        if (j.condition_marker == '').any() or j.condition_marker.nunique() != 1:
            return None, f'block {new_block} has missing or inconsistent S10/S11 markers'
        for _, item in j.iterrows():
            chosen.append(dict(
                trial=len(chosen) + 1, onset=float(item.event_S105_s),
                event_block=new_block,
                event_condition_marker=item.condition_marker,
                start_position=int(item.start_position),
                alignment_evidence='DUAL_NOTE_STREAMS_PLUS_S106',
            ))
    output = pd.DataFrame(chosen)
    if behavior is not None:
        b = behavior.sort_values('trial').reset_index(drop=True)
        if len(b) != 40 or not np.array_equal(output.event_block.to_numpy(), b.block.to_numpy()):
            return None, 'event blocks disagree with behavioral BlockNumber'
        cond = output.event_condition_marker.map({'S10': 1, 'S11': 0})
        if cond.isna().any():
            return None, 'S10/S11 event conditions missing/unknown'
        event_cond = cond.to_numpy(dtype=int)
        original_cond = b.condition.to_numpy(dtype=int)
        output['condition_override_eeg_validated'] = False
        if not np.array_equal(event_cond, original_cond):
            # Public Joint Agency BIDS release: pair 02 has ExperimentalCondition
            # entirely inverted relative to both ToneSequence and EEG block codes.
            # Allow correction ONLY for that exact, fully independently verified
            # situation. Never relax the condition check for arbitrary pairs.
            same_pair_02 = ('pair' in b and b['pair'].nunique() == 1
                            and int(b['pair'].iloc[0]) == 2)
            tones_valid = ('tone_sequence' in b and
                           b.tone_sequence.isin(range(1, 9)).all())
            if not (same_pair_02 and tones_valid):
                return None, 'S10/S11 event conditions disagree with behavioral ExperimentalCondition'
            tones = b.tone_sequence.to_numpy(dtype=int)
            expected_from_tones = np.where(tones <= 4, 1, 0)
            is_complete_inversion = np.array_equal(original_cond, 1 - expected_from_tones)
            eeg_matches_tones = np.array_equal(event_cond, expected_from_tones)
            if not (is_complete_inversion and eeg_matches_tones):
                return None, ('S10/S11 event conditions disagree with behavioral '
                              'ExperimentalCondition and cannot be independently corrected')
            output['condition_override_eeg_validated'] = True
    else:
        output['condition_override_eeg_validated'] = False
    return output, 'OK'


def pick_test_trial_starts(events, expected=40, behavior=None):
    if expected != 40:
        starts = events.loc[events.code == 'S105', ['onset']]
        s1 = events.loc[events.code == 'S1', 'onset'].to_numpy()
        if len(s1) == 1:
            after = starts.loc[starts.onset > s1[0]].reset_index(drop=True)
            if len(after) == expected:
                after.insert(0, 'trial', np.arange(1, expected + 1))
                return after, float(s1[0])
        raise ValueError(f'Could not align {expected} synthetic trials after S1')

    audit, marker = event_block_audit(events, expected)
    segments, _ = _block_segments(events)
    if len(segments) < 8:
        raise ValueError(f'Could not align: found only {len(segments)} S107-delimited blocks after S1 (or across recording if S1 missing); expected eight test blocks')
    if marker is not None and len(segments) != 8:
        raise ValueError(f'Found {len(segments)} blocks after S1, expected exactly 8; manual review')
    candidates = []
    reasons = []
    offsets = [0] if marker is not None else range(len(segments) - 8 + 1)
    for pos in offsets:
        ids = [s[0] for s in segments[pos:pos + 8]]
        possible, reason = _match_blocks(audit, ids, behavior=behavior)
        if possible is not None:
            candidates.append((possible, ids))
        else:
            reasons.append(f'block-window {ids[0]}..{ids[-1]}: {reason}')
    if len(candidates) == 0:
        raise ValueError('No uniquely validated 8-block trial mapping; ' +
                         ' | '.join(reasons[:6]) + '. Review event audit (n_S4/n_S128/n_S106).')
    if len(candidates) > 1:
        raise ValueError(f'Ambiguous formal test: {len(candidates)} distinct 8-block event mappings satisfy criteria; manual review')
    chosen, ids = candidates[0]
    # For a missing S1, return None, never fabricate a formal start marker.
    return chosen, marker


def build_trial_timing(events, expected, start_offset=0.0, behavior=None):
    """Performance timing starts after fifth metronome and ends at first S2/S3."""
    starts, s1 = pick_test_trial_starts(events, expected, behavior=behavior)
    data = []
    raw_all_starts = np.sort(events.loc[events.code == 'S105', 'onset'].to_numpy(dtype=float))
    raw_all_stops = np.sort(events.loc[events.code == 'S107', 'onset'].to_numpy(dtype=float))
    for _, st in starts.iterrows():
        trial = int(st.trial)
        onset = float(st.onset)
        later_starts = raw_all_starts[raw_all_starts > onset]
        later_stops = raw_all_stops[raw_all_stops > onset]
        next_start = float(later_starts[0]) if len(later_starts) else float('inf')
        next_stop = float(later_stops[0]) if len(later_stops) else float('inf')
        end_bound = min(next_start, next_stop)
        future = events[(events.onset > onset) & (events.onset < end_bound)]
        metronome = future.loc[future.code == 'S128', 'onset'].to_numpy()
        finishes = future.loc[future.code.isin(['S2', 'S3']), 'onset'].to_numpy()
        s106 = future.loc[future.code == 'S106', 'onset'].to_numpy()
        note = ''
        if len(metronome) < 5:
            begin = np.nan
            note = f'LESS_THAN_FIVE_S128({len(metronome)})'
        else:
            begin = float(metronome[4] + start_offset)
        if len(finishes) == 0:
            end = np.nan
            note = (note + ';' if note else '') + 'MISSING_S2_S3'
        else:
            end = float(np.min(finishes))
            if len(finishes) == 1:
                note = (note + ';' if note else '') + 'ONLY_ONE_END_MARKER'
        if len(s106) and np.isfinite(end) and end >= min(s106):
            note = (note + ';' if note else '') + 'END_AFTER_S106'
            end = np.nan
        if np.isfinite(begin) and np.isfinite(end) and end <= begin:
            note = (note + ';' if note else '') + 'INVALID_DURATION'
            end = np.nan
        entry = dict(trial=trial, event_S105_s=onset,
                     performance_start_s=begin, performance_end_s=end,
                     n_S128=int(len(metronome)), n_S2_S3=int(len(finishes)),
                     timing_note=note or 'OK')
        if 'event_block' in st:
            entry['event_block'] = int(st.event_block)
            entry['event_condition_marker'] = st.event_condition_marker
            entry['event_start_position'] = int(st.start_position)
            entry['alignment_evidence'] = str(st.alignment_evidence)
            entry['condition_override_eeg_validated'] = bool(st.condition_override_eeg_validated)
        data.append(entry)
    return pd.DataFrame(data), s1


def sidecar_info(path):
    if Path(path).exists():
        with open(path, encoding='utf8') as f:
            return json.load(f)
    return {}
