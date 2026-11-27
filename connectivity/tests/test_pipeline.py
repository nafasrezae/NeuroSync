import json
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
import mne

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neurosync_connectivity.runner import run_pair, load_pair_inputs

SCALP = ['F7','F3','Fz','F4','F8','FC5','FC1','FC2','FC6','T7','C3','Cz','C4',
         'T8','CP5','CP1','CP2','CP6','P7','P3','Pz','P4','P8','O1','FCz','O2','CPz']
EOG = ['VEOG_b','VEOG_a','HEOG_l','HEOG_r','ref_lm']


class ConnectivityInputTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.src = self.root / 'outputs/preprocessing/sub-01'
        self.src.mkdir(parents=True)
        fs=250
        n=int(20*fs)
        rng = np.random.default_rng(7)
        t=np.arange(n)/fs
        eeg = (1e-5*rng.standard_normal((54,n))).astype(np.float32)
        eeg += (3e-6*np.sin(2*np.pi*10*t)).astype(np.float32)[None,:]
        a = np.vstack((eeg[:27], np.zeros((5,n),dtype=np.float32)))
        b = np.vstack((eeg[27:], np.zeros((5,n),dtype=np.float32)))
        for person, x in [('A',a),('B',b)]:
            raw = mne.io.RawArray(x, mne.create_info(
                [f'{person}_{c}' for c in SCALP+EOG], fs,
                ['eeg']*27+['eog']*4+['misc']), verbose='ERROR')
            raw.save(self.src / f'{person}_clean_raw.fif', overwrite=True, verbose='ERROR')
        starts=[2.,4.,6.]
        window_eeg = np.stack([
            np.stack((a[:27,round(s*fs):round((s+4)*fs)],
                      b[:27,round(s*fs):round((s+4)*fs)]))
            for s in starts], axis=0).astype(np.float32)
        np.savez_compressed(self.src/'aligned_windows.npz', eeg=window_eeg,
             sampling_rate_hz=np.array([fs]),
             channel_names_A=np.array(['A_'+c for c in SCALP]),
             channel_names_B=np.array(['B_'+c for c in SCALP]),
             scalp_channel_names=np.array(SCALP))
        trial_rows = []
        for trial in range(1,41):
            trial_rows.append(dict(trial=trial, rating_A=4.,rating_B=5.,
                                   rating_mean=4.5,rating_absdiff=1.,
                                   condition=0, tone_sequence=5))
        pd.DataFrame(trial_rows).to_csv(self.src/'trial_metadata.csv', index=False)
        pd.DataFrame([
            dict(trial=1, candidate_window=i+1, start_s=s, end_s=s+4,
                 kept=True, drop_reason='OK', data_index=i,
                 rating_A=4.,rating_B=5.,rating_mean=4.5,
                 rating_absdiff=1.,condition=0,tone_sequence=5)
            for i,s in enumerate(starts)]).to_csv(self.src/'window_metadata.csv',index=False)
        (self.src/'complete.json').write_text(json.dumps({'ica_skipped':False,
             'subject_A':{'bad_channels': [],'ica':{'max_iter_reached':False}},
             'subject_B':{'bad_channels': [],'ica':{'max_iter_reached':False}}}))
        self.cfg = dict(source_dir='outputs/preprocessing',output_dir='outputs/connectivity',
             bands_hz={'delta':[1,4],'theta':[4,8],'alpha':[8,13],
                       'beta':[13,30],'low_gamma':[30,40]},
             iir_order=4,phase_decimation=2,
             wpli_dpss_NW=2.5, wpli_dpss_tapers=4,
             wpli_min_nonoverlap_windows=2,
             validate_original_windows=True)

    def tearDown(self):
        self.temp.cleanup()

    def test_exact_output_shapes_and_labels(self):
        result = run_pair(self.root,self.cfg,1,compute_wpli=True,force=True)
        self.assertEqual(result['n_trials'],1)
        self.assertEqual(result['n_windows'],3)
        self.assertEqual(result['missing_trials'],list(range(2,41)))
        self.assertEqual(result['n_trials_wpli_available'],1)
        out = self.root/'outputs/connectivity/sub-01'
        with np.load(out/'window_plv.npz') as w:
            self.assertEqual(w['plv'].shape,(3,5,54,54))
            self.assertEqual(w['node_strengths'].shape,(3,5,54,2))
            self.assertEqual(w['trial'].tolist(),[1,1,1])
            self.assertNotIn('label_mean', w.files)
            self.assertTrue(np.allclose(w['plv'],np.swapaxes(w['plv'],-1,-2)))
        with np.load(out/'trial_connectivity.npz') as tr:
            self.assertEqual(tr['plv'].shape,(1,5,54,54))
            self.assertEqual(tr['wpli'].shape,(1,5,54,54))
            self.assertEqual(tr['wpli2_debiased'].shape,(1,5,54,54))
            self.assertEqual(tr['n_nonoverlap_windows'].tolist(),[2])
            self.assertEqual(tr['trial'].tolist(),[1])
            self.assertNotIn('label_mean', tr.files)
        trial_csv = pd.read_csv(out/'trial_features.csv')
        self.assertEqual(len(trial_csv),1)
        self.assertNotIn('rating_mean', trial_csv.columns)
        self.assertIn('delta_inter_F_P_mean',trial_csv.columns)
        target = pd.read_csv(out/'trial_targets.csv')
        self.assertEqual(float(target.loc[0,'rating_mean']),4.5)

    def test_reject_mismatched_labels(self):
        meta = pd.read_csv(self.src/'window_metadata.csv')
        meta.loc[0,'rating_mean']=6.5
        meta.to_csv(self.src/'window_metadata.csv',index=False)
        with self.assertRaisesRegex(ValueError,'Mismatched rating_mean'):
            load_pair_inputs(self.src)

if __name__ == '__main__':
    unittest.main()
