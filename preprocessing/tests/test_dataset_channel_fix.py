"""Regression tests for ds007471 BrainVision labels and 27-channel export."""
import tempfile
import unittest
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import mne
import pandas as pd
from neurosync_preproc.sensors import base_name, select_person, attach_montage, detect_bads
from neurosync_preproc.windows import extract_windows

SCALP = ('F7 F3 Fz F4 F8 FC5 FC1 FC2 FC6 T7 C3 Cz C4 T8 '
         'CP5 CP1 CP2 CP6 P7 P3 Pz P4 P8 O1 FCz O2 CPz').split()
AUX = ['VEOG_b', 'VEOG_a', 'HEOG_l', 'HEOG_r', 'ref_lm']
ORDERED = ['VEOG_b', 'VEOG_a', 'F7', 'F3', 'Fz', 'F4', 'F8',
           'FC5', 'FC1', 'FC2', 'FC6', 'T7', 'C3', 'Cz', 'C4', 'T8',
           'HEOG_l', 'CP5', 'CP1', 'CP2', 'CP6', 'HEOG_r',
           'P7', 'P3', 'Pz', 'P4', 'P8', 'ref_lm', 'O1', 'FCz', 'O2', 'CPz']


def make_two_person_recording(duration=10., sfreq=100.):
    names = [f'{who}_{ch}_R' for who in 'AB' for ch in ORDERED]
    info = mne.create_info(names, sfreq, ch_types='eeg')
    rng = np.random.default_rng(4)
    samples = int(duration * sfreq)
    # 5-10 microvolts plus periodic EEG to avoid flat channels
    data = rng.normal(size=(64, samples)) * 5e-6
    for i in range(64):
        data[i] += 3e-6 * np.sin(2 * np.pi * 8 * np.arange(samples)/sfreq + .1*i)
    return mne.io.RawArray(data, info, verbose='ERROR')


class TestRealDatasetChannelLayout(unittest.TestCase):
    def test_names_and_channel_classes(self):
        self.assertEqual(base_name('A_F7_R'), 'F7')
        self.assertEqual(base_name('B_CPz_L'), 'CPz')
        self.assertEqual(base_name('A_HEOG_l_R'), 'HEOG_l')
        raw = make_two_person_recording()
        a = select_person(raw, 'A', 32)
        b = select_person(raw, 'B', 32)
        for x in (a, b):
            self.assertEqual(len(x.ch_names), 32)
            self.assertEqual(x.get_channel_types().count('eeg'), 27)
            self.assertEqual(x.get_channel_types().count('eog'), 4)
            self.assertEqual(x.get_channel_types().count('misc'), 1)
            montage = attach_montage(x, 1.0)
            self.assertEqual(montage['coverage'], 1.)
            self.assertEqual(montage['n_eeg'], 27)
            self.assertEqual(len(montage['unmatched']), 0)
            cfg = dict(bad_channel_std_low_uv=0.1, bad_channel_noise_ratio=5.,
                       max_bad_channels_per_person=8)
            qc = detect_bads(x, cfg)
            self.assertEqual(len(qc), 32)
            self.assertEqual(len([r for r in qc if r['channel_type'] == 'eeg']), 27)
            self.assertEqual(x.info['bads'], [])

    def test_export_includes_only_27_scalp_eeg(self):
        raw = make_two_person_recording()
        a = select_person(raw, 'A', 32)
        b = select_person(raw, 'B', 32)
        attach_montage(a, 1.0)
        attach_montage(b, 1.0)
        trials = pd.DataFrame([{'trial': 1, 'performance_start_s': 1.,
                                'performance_end_s': 9., 'rating_A': 4.,
                                'rating_B': 5., 'rating_mean': 4.5,
                                'rating_absdiff': 1., 'block': 1,
                                'condition': 1, 'tone_sequence': 1}])
        cfg = {'expected_eeg_channels_per_person': 32,
               'expected_scalp_eeg_channels_per_person': 27,
               'window_seconds': 4., 'window_stride_seconds': 4.,
               'absolute_amplitude_reject_uv': 120., 'peak_to_peak_reject_uv': 200.}
        with tempfile.TemporaryDirectory() as tmp:
            record = extract_windows(a, b, trials, cfg, tmp)
            with np.load(Path(tmp) / 'aligned_windows.npz') as data:
                self.assertEqual(data['eeg'].shape, (2, 2, 27, 400))
                self.assertEqual(data['scalp_channel_names'].tolist(), SCALP)
                self.assertEqual(len(data['channel_names_A']), 27)
                self.assertTrue(all('EOG' not in ch for ch in data['channel_names_A']))
            self.assertEqual(record['n_scalp_channels_per_person'], 27)

    def test_wrong_participant_prefix_rejected(self):
        raw = make_two_person_recording()
        names = {raw.ch_names[0]: 'B_VEOG_EXTRA_R'}
        raw.rename_channels(names)
        with self.assertRaisesRegex(ValueError, 'opposite-person'):
            select_person(raw, 'A', 32)

    def test_unknown_sensor_does_not_get_invented_position(self):
        raw = make_two_person_recording()
        raw.rename_channels({raw.ch_names[2]: 'A_MagicSensor_R'})
        with self.assertRaisesRegex(ValueError, 'Unrecognized channel'):
            select_person(raw, 'A', 32)

if __name__ == '__main__':
    unittest.main()
