"""Synthetic structural tests: real file recordings may have aborted starts."""
import sys
import unittest
import tempfile
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neurosync_preproc.metadata import event_block_audit, pick_test_trial_starts, build_trial_timing
from neurosync_preproc.runner import read_timing


def fixture(extra_unrated=False, extra_rated=False, missing_s1=False,
            missing_solos=False, wrong_condition=False, practice=True):
    events = [(1., 'S105')]
    clock = 10.
    if practice:
        events.extend([(2., 'S10'), (4., 'S107')])
    if not missing_s1:
        events.append((5., 'S1'))
    behavior = []

    def perform(when, who, rated=False, both_end=False):
        events.append((when, 'S105'))
        if who in ('left', 'joint'):
            events.extend((when + 1 + t*.45, 'S128') for t in range(20))
        else:
            events.extend((when + 1 + t*.45, 'S128') for t in range(5))
        if who in ('right', 'joint'):
            events.extend((when + 3 + t*.4, 'S4') for t in range(14))
        if who in ('left', 'joint') or both_end:
            events.append((when + 11., 'S2'))
        if who in ('right', 'joint') or both_end:
            events.append((when + 12., 'S3'))
        if rated:
            events.append((when + 14., 'S106'))

    for block in range(1, 9):
        condition = 1 if block % 2 else 0
        marker = 'S10' if condition else 'S11'
        events.append((clock, marker))
        clock += 1.
        if not (missing_solos and block == 4):
            perform(clock, 'left')
            clock += 18.
            perform(clock, 'right', rated=True)  # S106 can occur in solo!
            clock += 18.
        for j in range(5):
            perform(clock, 'joint', rated=True)
            trial = (block - 1)*5 + j + 1
            behavior.append(dict(trial=trial, block=block, condition=condition))
            clock += 18.
            if block == 2 and j == 0 and extra_unrated:
                # Recorded a complete-looking joint episode but no rating-end.
                perform(clock, 'joint', rated=False)
                clock += 18.
            if block == 2 and j == 0 and extra_rated:
                # An extra *completed rated* joint -> mapping must fail.
                perform(clock, 'joint', rated=True)
                clock += 18.
        events.append((clock, 'S107'))
        clock += 30.
    if wrong_condition:
        behavior[0]['condition'] = 0
    e = pd.DataFrame(events, columns=['onset','code']).sort_values('onset', kind='stable').reset_index(drop=True)
    return e, pd.DataFrame(behavior)


class TestEventAlignment(unittest.TestCase):
    def test_56_starts_40_joint_labels(self):
        e, b = fixture()
        starts, marker = pick_test_trial_starts(e, behavior=b)
        self.assertEqual(marker, 5.)
        self.assertEqual(len(starts), 40)
        self.assertEqual(starts.event_block.value_counts().sort_index().tolist(), [5]*8)
        self.assertEqual(starts.trial.tolist(), list(range(1, 41)))
        timing, _ = build_trial_timing(e, 40, behavior=b)
        self.assertEqual(len(timing), 40)
        self.assertTrue((timing.timing_note == 'OK').all())
        self.assertTrue((timing.performance_end_s > timing.performance_start_s).all())

    def test_extra_unrated_joint_start_does_not_shift_ratings(self):
        e, b = fixture(extra_unrated=True)
        audit, _ = event_block_audit(e)
        self.assertEqual(int((audit.signature == 'DUAL_UNRATED_OR_INTERRUPTED').sum()), 1)
        starts, _ = pick_test_trial_starts(e, behavior=b)
        self.assertEqual(len(starts), 40)
        self.assertEqual(starts.loc[starts.trial == 6, 'start_position'].iloc[0], 3)
        self.assertEqual(starts.loc[starts.trial == 7, 'start_position'].iloc[0], 5)

    def test_extra_completed_joint_is_ambiguous(self):
        e, b = fixture(extra_rated=True)
        with self.assertRaisesRegex(ValueError, 'No uniquely validated'):
            pick_test_trial_starts(e, behavior=b)

    def test_five_joint_starts_without_solo_markers(self):
        e, b = fixture(missing_solos=True)
        starts, _ = pick_test_trial_starts(e, behavior=b)
        self.assertEqual(len(starts), 40)

    def test_missing_S1_uses_unique_8_block_run(self):
        e, b = fixture(missing_s1=True, practice=True)
        starts, marker = pick_test_trial_starts(e, behavior=b)
        self.assertIsNone(marker)
        self.assertEqual(len(starts), 40)
        self.assertEqual(starts.trial.tolist(), list(range(1, 41)))

    def test_condition_mismatch_rejected(self):
        e, b = fixture(wrong_condition=True)
        with self.assertRaisesRegex(ValueError, 'disagree'):
            pick_test_trial_starts(e, behavior=b)

    def test_pair02_full_condition_inversion_eeg_tones_validated(self):
        e, b = fixture()
        b['pair'] = 2
        b['tone_sequence'] = np.where(b.condition == 1, 1, 5)
        b['condition'] = 1 - b['condition']
        mapped, _ = pick_test_trial_starts(e, behavior=b)
        self.assertEqual(len(mapped), 40)
        self.assertTrue(mapped.condition_override_eeg_validated.all())
        timing, _ = build_trial_timing(e, 40, behavior=b)
        self.assertTrue(timing.condition_override_eeg_validated.all())

    def test_read_timing_pair02_corrects_only_condition_not_ratings(self):
        e, b = fixture()
        original = b.condition.to_numpy(dtype=int).copy()
        tones = np.where(original == 1, 1, 5)
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp) / 'sub-02'
            (base / 'beh').mkdir(parents=True)
            (base / 'eeg').mkdir()
            path_beh = base / 'beh' / 'sub-02_task-jointaction_beh.tsv'
            path_event = base / 'eeg' / 'sub-02_task-jointaction_events.tsv'
            rows = []
            for person in (21, 22):
                for index, item in b.iterrows():
                    rows.append(dict(PairNumber=2, ParticipantNumber=person,
                                     BlockNumber=int(item['block']),
                                     TrialNumber=int(item['trial']),
                                     ExperimentalCondition=1-int(item['condition']),
                                     PartPerformed=int(person == 22),
                                     ToneSequence=int(tones[index]),
                                     JointAgencyRatings=5 if person == 21 else 6))
            pd.DataFrame(rows).to_csv(path_beh, sep='\t', index=False)
            e.rename(columns={'code':'trial_type'}).assign(duration=0).to_csv(
                path_event, sep='\t', index=False)
            times, qc = read_timing(
                {'beh':path_beh, 'events':path_event},
                {'expected_trials':40, 'performance_start_offset_seconds':0.0},
                SimpleNamespace(times=np.array([0.0, 2000.0])))
            self.assertEqual(qc['n_condition_corrections'], 40)
            self.assertTrue(times.condition_corrected.all())
            self.assertTrue(np.array_equal(times.condition_original.to_numpy(), 1-original))
            self.assertTrue(np.array_equal(times.condition.to_numpy(), original))
            self.assertTrue((times.rating_A == 5).all())
            self.assertTrue((times.rating_B == 6).all())
            self.assertTrue((times.rating_mean == 5.5).all())

    def test_pair02_inversion_without_tone_evidence_rejected(self):
        e, b = fixture()
        b['pair'] = 2
        b['tone_sequence'] = 5  # invalid for the musical S10 blocks
        b['condition'] = 1 - b['condition']
        with self.assertRaisesRegex(ValueError, 'No uniquely validated'):
            pick_test_trial_starts(e, behavior=b)

    def test_full_inversion_other_pairs_rejected(self):
        e, b = fixture()
        b['pair'] = 3
        b['tone_sequence'] = np.where(b.condition == 1, 1, 5)
        b['condition'] = 1 - b['condition']
        with self.assertRaisesRegex(ValueError, 'No uniquely validated'):
            pick_test_trial_starts(e, behavior=b)

    def test_pair02_partial_mismatch_rejected(self):
        e, b = fixture()
        b['pair'] = 2
        b['tone_sequence'] = np.where(b.condition == 1, 1, 5)
        b.loc[0, 'condition'] = 0
        with self.assertRaisesRegex(ValueError, 'No uniquely validated'):
            pick_test_trial_starts(e, behavior=b)

    def test_missing_block_end_rejected(self):
        e, b = fixture()
        e = e.drop(e.index[(e.code == 'S107')][-1])
        with self.assertRaisesRegex(ValueError, 'blocks after S1'):
            pick_test_trial_starts(e, behavior=b)

    def test_lone_s106_does_not_imply_joint(self):
        e, b = fixture()
        a, _ = event_block_audit(e)
        solo_with_rating = a[(a.n_S106 > 0) & (a.n_S4 > 0) & (a.n_S128 < 10)]
        self.assertEqual(len(solo_with_rating), 8)
        self.assertFalse(solo_with_rating.rated_joint_candidate.any())

if __name__ == '__main__':
    unittest.main()
