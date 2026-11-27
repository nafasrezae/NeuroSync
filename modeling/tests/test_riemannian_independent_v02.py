"""Execute from ~/NeuroSync: python -m unittest discover -s modeling/tests -p test_riemannian_independent_v02.py -v"""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import mne
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import riemannian_v01 as v1
import riemannian_independent_v02 as v2

COMMON = ('Fp1','Fp2','F7','F3','Fz','F4','F8','FC5','FC1','FC2','FC6','T7',
          'C3','Cz','C4','T8','CP5','CP1','CP2','CP6','P7','P3','Pz','P4','P8','O1','O2')


class IndependentGeometryTests(unittest.TestCase):
    def test_independent_oas_spd_after_average_reference(self):
        rng = np.random.default_rng(23)
        x = rng.normal(size=(1200, 27))
        x -= x.mean(axis=1, keepdims=True)
        c = v2.estimate_spd(x)
        self.assertEqual(c.shape, (27,27))
        self.assertGreater(np.linalg.eigvalsh(c)[0], 0)
        self.assertTrue(np.isfinite(v1.symmetric_log_spd(c)).all())

    def test_A_covariance_independent_of_B(self):
        rng = np.random.default_rng(25)
        a = rng.normal(size=(1500,27))
        b = rng.normal(size=(1500,27))
        b2 = a * 0.8 + rng.normal(size=(1500,27)) * 0.2
        a_ind1 = v2.estimate_spd(a)
        a_ind2 = v2.estimate_spd(a)
        self.assertTrue(np.array_equal(a_ind1, a_ind2))
        joint1 = v1.make_spd_from_samples(np.concatenate([a,b],axis=1))
        joint2 = v1.make_spd_from_samples(np.concatenate([a,b2],axis=1))
        # The old 54ch OAS shrinkage of A's block can depend on B.
        self.assertGreater(np.linalg.norm(joint1[:27,:27] - joint2[:27,:27]), 1e-5)

    def test_features_have_expected_dimensions_and_do_not_mutate(self):
        rng=np.random.default_rng(26)
        cov=np.empty((3,3,2,27,27))
        for t in range(3):
            for b in range(3):
                for side in range(2):
                    x=rng.normal(size=(150,27))
                    cov[t,b,side]=v2.estimate_spd(x)
        before=cov.copy()
        x=v2.encode_independent(cov)
        self.assertEqual(x.shape,(3,2268))
        self.assertTrue(np.isfinite(x).all())
        self.assertTrue(np.array_equal(cov,before))

    def test_grouped_cv_reports_same_pair_folds_and_baseline(self):
        rng = np.random.default_rng(28)
        pair=np.repeat(np.arange(1,11),4)
        tr=np.tile(np.arange(1,5),10)
        condition=np.tile([0,1,0,1],10)
        rating=3+condition+0.2*rng.normal(size=len(pair))
        frame=pd.DataFrame(dict(pair=pair,trial=tr,condition=condition,rating_mean=rating))
        x=np.column_stack([rating+0.1*rng.normal(size=len(pair)),rng.normal(size=len(pair))])
        pred,summary,chosen=v1.nested_cv({'independent':x},frame,outer=5,inner=3,
                       alphas=(1.,10.),gammas=(0.,1.),bootstrap_draws=100)
        self.assertEqual(len(pred),40)
        self.assertTrue((pred.groupby('pair').fold.nunique()==1).all())
        self.assertIn('condition_baseline',set(summary.model))
        self.assertEqual(len(chosen),5)


class IntegrationTests(unittest.TestCase):
    def test_one_pair_uses_exact_v01_trial_order_and_caches(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            pre=root/'outputs/preprocessing/sub-01'
            conn=root/'outputs/connectivity/sub-01'
            pre.mkdir(parents=True);conn.mkdir(parents=True)
            rng=np.random.default_rng(31)
            fs=250.;n=4250;t=np.arange(n)/fs
            signal=[]
            for label in ('A','B'):
                dat=(rng.normal(size=(27,n))*2e-7 + (2e-6 if label=='A' else 3e-6)*
                     np.sin(2*np.pi*10*t)[None])
                raw=mne.io.RawArray(dat,mne.create_info([f'{label}_{ch}' for ch in COMMON],
                                  sfreq=fs,ch_types='eeg'),verbose='ERROR')
                raw.save(pre/f'{label}_clean_raw.fif',overwrite=True,verbose='ERROR')
                signal.append(dat)
            starts=[250,1500,3000]
            eeg=np.stack([np.stack([arr[:,s:s+1000] for arr in signal]) for s in starts])
            np.savez_compressed(pre/'aligned_windows.npz',eeg=eeg.astype(np.float32),
                sampling_rate_hz=np.asarray([fs]),
                channel_names_A=np.asarray([f'A_{c}' for c in COMMON]),
                channel_names_B=np.asarray([f'B_{c}' for c in COMMON]),
                scalp_channel_names=np.asarray(COMMON))
            pd.DataFrame({'trial':[1,2,3],'start_s':[1.,6.,12.],
                         'end_s':[5.,10.,16.],'kept':[True]*3,
                         'data_index':[0,1,2],'rating_A':[3.,4.,5.],
                         'rating_B':[3.,4.,5.], 'rating_mean':[3.,4.,5.]})\
              .to_csv(pre/'window_metadata.csv',index=False)
            pd.DataFrame({'pair':[1]*3,'trial':[1,2,3],'rating_A':[3.,4.,5.],
                         'rating_B':[3.,4.,5.], 'rating_mean':[3.,4.,5.],
                         'condition':[0,1,0]})\
              .to_csv(conn/'trial_targets.csv',index=False)
            (pre/'complete.json').write_text(json.dumps({'ica_skipped':False}))
            (conn/'complete.json').write_text('{}')
            v1.extract_pair(root,1)
            v2.extract_pair(root,1)
            path=root/v2.OUT_SUBDIR/'sub-01/independent_covariances.npz'
            self.assertTrue(path.exists())
            with np.load(path) as z:
                cs=z['covariances']
                self.assertEqual(cs.shape,(3,3,2,27,27))
                self.assertEqual(z['trial'].tolist(),[1,2,3])
                self.assertTrue(np.all(np.linalg.eigvalsh(cs)>0))
            mtime=path.stat().st_mtime_ns
            v2.extract_pair(root,1)
            self.assertEqual(mtime,path.stat().st_mtime_ns)


if __name__ == '__main__':
    unittest.main()
