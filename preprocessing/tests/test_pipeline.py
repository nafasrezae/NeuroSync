import tempfile
import unittest
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import mne
from neurosync_preproc.metadata import canon_event, load_behavior, pick_test_trial_starts, build_trial_timing
from neurosync_preproc.windows import extract_windows


class TestDataIntegrity(unittest.TestCase):
    def test_code_normalization(self):
        self.assertEqual(canon_event('Stimulus/S  2'), 'S2')
        self.assertEqual(canon_event('S105'), 'S105')
        self.assertEqual(canon_event('S 10'), 'S10')

    def test_event_alignment_only_test_not_practice(self):
        # One practice S105 before S1, four formal trials afterward.
        rec = [(0., 'S105'), (10., 'S1')]
        for t in range(4):
            begin = 20 + 20*t
            rec.append((begin, 'S105'))
            rec += [(begin + 1 + .5*i, 'S128') for i in range(5)]
            rec += [(begin + 9, 'S2'), (begin + 10, 'S3')]
        events = pd.DataFrame(rec, columns=['onset', 'code'])
        start, marker = pick_test_trial_starts(events, expected=4)
        self.assertEqual(marker, 10)
        self.assertEqual(list(start['trial']), [1,2,3,4])
        frame, marker = build_trial_timing(events, expected=4)
        self.assertEqual(len(frame), 4)
        self.assertEqual(frame.iloc[0].performance_start_s, 23)
        self.assertEqual(frame.iloc[0].performance_end_s, 29)

    def test_missing_events_refuses_label_guessing(self):
        events = pd.DataFrame([(0, 'S1'), (10, 'S105')], columns=['onset','code'])
        with self.assertRaisesRegex(ValueError, 'Could not align'):
            pick_test_trial_starts(events, expected=40)

    def test_behavior_ratings_paired(self):
        with tempfile.TemporaryDirectory() as tmp:
            filename = Path(tmp) / 'sample.tsv'
            records = []
            for p in (11, 12):
                for trial in range(1, 5):
                    records.append(dict(PairNumber=1, ParticipantNumber=p,
                                        BlockNumber=1, TrialNumber=trial,
                                        ExperimentalCondition=1, ToneSequence=1,
                                        PartPerformed=int(p == 12),
                                        JointAgencyRatings=6 if p==11 else 4))
            pd.DataFrame(records).to_csv(filename, sep='\t', index=False)
            d = load_behavior(filename, 1, expected_trials=4)
            self.assertEqual(len(d), 4)
            self.assertTrue(np.all(d.rating_mean == 5.))
            self.assertTrue(np.all(d.rating_absdiff == 2.))

    def test_windows_A_B_aligned_and_joint_rejection(self):
        fs = 100.
        names = [f'F{i}' for i in range(32)]
        info = mne.create_info(names, fs, ch_types='eeg')
        # 4s window at start 1s. Both participants share exact same sample times.
        a = mne.io.RawArray(np.zeros((32, 1000)), info, verbose='ERROR')
        b = mne.io.RawArray(np.zeros((32, 1000)), info, verbose='ERROR')
        b._data[0, 150] = 150e-6  # Bad event in B should reject A too.
        trials = pd.DataFrame([{'trial':1,'performance_start_s':1.,
                                'performance_end_s':9.,'rating_A':5.,'rating_B':6.,
                                'rating_mean':5.5,'rating_absdiff':1.,
                                'block':1,'condition':1,'tone_sequence':1}])
        cfg = dict(window_seconds=4., window_stride_seconds=4.,
                   expected_eeg_channels_per_person=32,
                   absolute_amplitude_reject_uv=120.,peak_to_peak_reject_uv=200.)
        with tempfile.TemporaryDirectory() as tmp:
            result = extract_windows(a, b, trials, cfg, tmp)
            self.assertEqual(result['windows_kept'], 1)
            data = np.load(Path(tmp) / 'aligned_windows.npz')['eeg']
            self.assertEqual(data.shape, (1,2,32,400))
            meta = pd.read_csv(Path(tmp) / 'window_metadata.csv')
            self.assertEqual(list(meta.kept), [False, True])

if __name__ == '__main__':
    unittest.main()
