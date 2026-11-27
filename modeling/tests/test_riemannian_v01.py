"""Run: python -m unittest discover -s modeling/tests -p test_riemannian_v01.py -v"""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import mne
import numpy as np
import pandas as pd

MODULE = Path(__file__).resolve().parents[1] / 'riemannian_v01.py'
spec = importlib.util.spec_from_file_location('neurosync_riem', MODULE)
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)

COMMON = ('Fp1','Fp2','F7','F3','Fz','F4','F8','FC5','FC1','FC2','FC6','T7',
          'C3','Cz','C4','T8','CP5','CP1','CP2','CP6','P7','P3','Pz','P4','P8','O1','O2')


class GeometryTests(unittest.TestCase):
    def test_oas_covariance_is_spd_after_average_reference(self):
        rng=np.random.default_rng(8)
        x=rng.normal(size=(750,54))
        x[:,:27]-=x[:,:27].mean(axis=1,keepdims=True)
        x[:,27:]-=x[:,27:].mean(axis=1,keepdims=True)
        c=r.make_spd_from_samples(x)
        self.assertEqual(c.shape,(54,54))
        self.assertGreater(np.linalg.eigvalsh(c)[0],0)
        self.assertTrue(np.isfinite(r.symmetric_log_spd(c)).all())

    def test_log_exp_round_trip_spd(self):
        from scipy.linalg import expm
        rng=np.random.default_rng(11)
        a=rng.normal(size=(6,6))
        c=a@a.T + np.eye(6)*.4
        recon=expm(r.symmetric_log_spd(c))
        self.assertTrue(np.allclose(recon,c,atol=1e-9,rtol=1e-9))

    def test_regions_own_scales_and_excluded_cross(self):
        p,groups=r.projection_for_rois(list(COMMON))
        self.assertTrue(set(('frontal','central','parietal','temporal','occipital'))<=set(groups))
        self.assertEqual(p.shape,(10,54))
        self.assertTrue(np.allclose(p.sum(axis=1),1.))
        self.assertTrue(np.all(p[:5,27:]==0) and np.all(p[5:,:27]==0))

    def test_intra_unchanged_but_inter_changes_on_cross_cov(self):
        c0=np.eye(54)*5.
        c1=c0.copy()
        for j in range(27):
            c1[j,27+j]=c1[27+j,j]=1.5
        view0,_=r.build_views(c0[None,None],list(COMMON),('roi_intra','roi_full','channel_inter'))
        view1,_=r.build_views(c1[None,None],list(COMMON),('roi_intra','roi_full','channel_inter'))
        self.assertTrue(np.allclose(view0['roi_intra'],view1['roi_intra'],atol=1e-10))
        self.assertGreater(np.linalg.norm(view0['roi_full']-view1['roi_full']),.01)
        self.assertGreater(np.linalg.norm(view1['channel_inter']),.01)
        self.assertTrue(np.allclose(view0['channel_inter'],0.,atol=1e-10))

    def test_train_only_reference_not_affected_by_new_test_data(self):
        xtr=np.array([[1.,2.],[2.,5.],[3.,8.],[4.,3.],[5.,9.],[6.,11.]])
        ytr=np.array([3.,5.,3.,5.,3.,5.]); ctr=np.array([0,1]*3)
        xte=np.array([[2.,4.],[3.,7.]])
        cte=np.array([0,1])
        b,p=r._residual_fit_predict(xtr,ytr,ctr,xte,cte,100.)
        b2,p2=r._residual_fit_predict(xtr,ytr,ctr,np.vstack([xte,[10000.,-123.]]),np.r_[cte,0],100.)
        self.assertTrue(np.allclose(b,b2[:2]))
        self.assertTrue(np.allclose(p,p2[:2]))

    def test_grouped_nested_cv_and_baseline(self):
        rng=np.random.default_rng(6)
        pairs=np.repeat(np.arange(1,11),4)
        trials=np.tile(np.arange(1,5),10)
        cond=np.tile([0,0,1,1],10)
        target=3.+2.*cond + rng.normal(0,.1,len(pairs))
        frame=pd.DataFrame(dict(pair=pairs,trial=trials,condition=cond,rating_mean=target))
        features=np.column_stack((target+0.02*rng.normal(size=len(pairs)),rng.normal(size=len(pairs))))
        oof,summary,chosen=r.nested_cv({'test_logcov':features},frame,outer=5,inner=3,
                       alphas=(1.,100.),gammas=(0.,.5,1.),bootstrap_draws=100)
        self.assertTrue(np.isfinite(oof[['condition_baseline','condition_plus_test_logcov']]).all().all())
        self.assertEqual(len(oof),40)
        self.assertEqual(len(chosen),5)
        self.assertTrue((oof.groupby('pair').fold.nunique()==1).all())
        self.assertLess(summary.iloc[0].MAE,.25)
        self.assertTrue(set(chosen.gamma).issubset({0.,.5,1.}))


class InputIntegration(unittest.TestCase):
    def test_extract_one_pair_and_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            pre=root/'outputs/preprocessing/sub-01';conn=root/'outputs/connectivity/sub-01'
            pre.mkdir(parents=True);conn.mkdir(parents=True)
            fs=250.;ns=1000;n=3000
            rng=np.random.default_rng(3)
            t=np.arange(n)/fs
            a=rng.normal(size=(27,n))*1.e-6 + 5.e-6*np.sin(2*np.pi*10*t)[None]
            b=rng.normal(size=(27,n))*1.e-6 + 4.e-6*np.sin(2*np.pi*10*t)[None]
            for side,arr in (('A',a),('B',b)):
                info=mne.create_info([f'{side}_{ch}' for ch in COMMON],sfreq=fs,ch_types='eeg')
                raw=mne.io.RawArray(arr,info,verbose='ERROR')
                raw.save(pre/f'{side}_clean_raw.fif',overwrite=True,verbose='ERROR')
            windows=np.stack([np.stack([a[:,250:1250],b[:,250:1250]]),
                              np.stack([a[:,1750:2750],b[:,1750:2750]])]).astype(np.float32)
            np.savez_compressed(pre/'aligned_windows.npz',eeg=windows,
                     sampling_rate_hz=np.asarray([fs]),
                     channel_names_A=np.asarray([f'A_{ch}' for ch in COMMON]),
                     channel_names_B=np.asarray([f'B_{ch}' for ch in COMMON]),
                     scalp_channel_names=np.asarray(COMMON))
            pd.DataFrame({'trial':[1,2],'start_s':[1.,7.],'end_s':[5.,11.],
                          'kept':[True,True],'data_index':[0,1],
                          'rating_A':[3.,5.],'rating_B':[3.,5.],
                          'rating_mean':[3.,5.]}).to_csv(pre/'window_metadata.csv',index=False)
            pd.DataFrame({'pair':[1,1],'trial':[1,2], 'rating_A':[3.,5.],
                          'rating_B':[3.,5.],'rating_mean':[3.,5.],
                          'condition':[0,1]}).to_csv(conn/'trial_targets.csv',index=False)
            (pre/'complete.json').write_text(json.dumps({'ica_skipped':False}))
            (conn/'complete.json').write_text('{}')
            r.extract_pair(root,1,bands={'alpha':(8.,13.)})
            output=root/'outputs/modeling/riemannian_v01/sub-01/trial_covariances.npz'
            self.assertTrue(output.is_file())
            with np.load(output) as z:
                c=z['covariances']
                self.assertEqual(c.shape,(2,1,54,54))
                self.assertTrue(np.all(np.linalg.eigvalsh(c)>0))
                self.assertEqual(z['n_nonoverlap'].tolist(),[1,1])
            r.extract_pair(root,1,bands={'alpha':(8.,13.)})  # cached second run


if __name__=='__main__':unittest.main()
