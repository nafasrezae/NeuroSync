"""No real EEG or external checkpoints in tests; full extraction/CV on synthetic data."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cbramod_spatial_v03 as m
import cbramod_frozen_v01 as frozen

CHANNELS = tuple(ch for values in m.ROIS.values() for ch in values)
# Independent, observed 27-channel order printed by real NeuroSync sub-01
# --pair 1 extraction (not built from ROIS, so it detects montage regressions).
REAL_SUB01_CHANNELS = (
    'F7', 'F3', 'Fz', 'F4', 'F8', 'FC5', 'FC1', 'FC2', 'FC6',
    'T7', 'C3', 'Cz', 'C4', 'T8', 'CP5', 'CP1', 'CP2', 'CP6',
    'P7', 'P3', 'Pz', 'P4', 'P8', 'O1', 'FCz', 'O2', 'CPz',
)


def synthetic(n_pairs=10,n_trials=5,seed=17):
    rng=np.random.default_rng(seed)
    n=n_pairs*n_trials
    a=rng.normal(size=(n,m.FEATURES))
    b=rng.normal(size=(n,m.FEATURES))
    behavior=rng.normal(size=n)
    cond=np.tile([0,1]*((n_trials+1)//2),n_pairs)[:n]
    # Spatial-specific personal neural information; person-level target is NOT the mean.
    ya=np.clip(4+.2*cond+.3*behavior+.5*a[:,200]+rng.normal(0,.03,n),1,7)
    yb=np.clip(4+.2*cond+.3*behavior+.5*b[:,200]+rng.normal(0,.03,n),1,7)
    frame=pd.DataFrame({'pair':np.repeat(np.arange(1,n_pairs+1),n_trials),
        'trial':np.tile(np.arange(1,n_trials+1),n_pairs),'condition':cond,
        'mean_synchronization_performance':behavior,'rating_A':ya,'rating_B':yb,
        'rating_mean':(ya+yb)/2})
    return frame,a,b


class ROITests(unittest.TestCase):
    def test_real_sub01_montage_exactly_accepted_and_partitioned(self):
        idx = m.roi_indices(REAL_SUB01_CHANNELS)
        self.assertEqual(len(REAL_SUB01_CHANNELS), 27)
        self.assertEqual([len(i) for i in idx], [5, 8, 7, 7])
        self.assertEqual(set(REAL_SUB01_CHANNELS), set(CHANNELS))
        np.testing.assert_array_equal(np.sort(np.concatenate(idx)), np.arange(27))
        self.assertIn('FCz', m.ROIS['frontocentral'])
        self.assertIn('CPz', m.ROIS['centrotemporal'])
        self.assertNotIn('Fp1', set(CHANNELS))
        self.assertNotIn('Fp2', set(CHANNELS))

    def test_original_incorrect_fp_montage_is_rejected(self):
        incorrect = list(REAL_SUB01_CHANNELS)
        incorrect[incorrect.index('FCz')] = 'Fp1'
        incorrect[incorrect.index('CPz')] = 'Fp2'
        with self.assertRaisesRegex(ValueError, 'montage mismatch'):
            m.roi_indices(incorrect)

    def test_all_channels_unique_exact_partition(self):
        self.assertEqual(len(CHANNELS),27)
        idx=m.roi_indices(CHANNELS)
        self.assertEqual([len(x) for x in idx],[5,8,7,7])
        np.testing.assert_array_equal(np.sort(np.concatenate(idx)),np.arange(27))

    def test_channel_permutation_is_safe(self):
        rng=np.random.default_rng(9)
        x=rng.normal(size=(3,27,4,200)).astype(np.float32)
        order=rng.permutation(27)
        a=m.roi_pool(x,m.roi_indices(CHANNELS))
        b=m.roi_pool(x[:,order],m.roi_indices([CHANNELS[i] for i in order]))
        np.testing.assert_allclose(a,b,atol=3e-6)

    def test_missing_unknown_duplicate_montage_are_fatal(self):
        for bad in (CHANNELS[:-1], CHANNELS[:-1]+('CP7',),CHANNELS[:-1]+(CHANNELS[0],)):
            with self.assertRaisesRegex(ValueError,'montage mismatch'):
                m.roi_indices(bad)

    def test_weighted_roi_reconstructs_global(self):
        rng=np.random.default_rng(19)
        x=rng.normal(size=(4,27,4,200)).astype(np.float32)
        idx=m.roi_indices(CHANNELS)
        roi=m.roi_pool(x,idx)
        self.assertEqual(roi.shape,(4,4,200))
        np.testing.assert_allclose(m.weighted_global(roi,idx),x.mean(axis=(1,2)),atol=5e-7)

    def test_detect_invalid_prepool_and_indices(self):
        idx=m.roi_indices(CHANNELS)
        wrong=np.ones((2,27,3,200),dtype=np.float32)
        with self.assertRaisesRegex(ValueError,'activations'):
            m.roi_pool(wrong,idx)
        wrong=np.ones((2,27,4,200),dtype=np.float32)
        wrong[0,0,0,0]=np.nan
        with self.assertRaisesRegex(ValueError,'finite'):
            m.roi_pool(wrong,idx)
        with self.assertRaisesRegex(ValueError,'partition'):
            m.roi_pool(np.ones((2,27,4,200)),idx[:-1]+(idx[-2],))

    def test_single_sensor_effect_survives_roi_but_not_global(self):
        idx=m.roi_indices(CHANNELS)
        x=np.zeros((2,27,4,200),np.float32)
        x[0,0,:,0]=1.
        x[0,11,:,0]=-1.
        self.assertAlmostEqual(float(x[0].mean(axis=(0,1))[0]),0,places=7)
        z=m.roi_pool(x,idx)
        self.assertGreater(float(np.linalg.norm(z[0,:,0])),.05)

    def test_self_person_order_swaps(self):
        rng=np.random.default_rng(123)
        a=rng.normal(size=(4,m.FEATURES));b=rng.normal(size=(4,m.FEATURES))
        own=m.make_self_design(a,b)
        swap=m.make_self_design(b,a)
        np.testing.assert_array_equal(own.reshape(4,2,-1)[:,::-1],swap.reshape(4,2,-1))
        self.assertEqual(own.shape,(8,800))

    def test_roi_alignment_reorders_no_silent_drop(self):
        f,a,b=synthetic(n_pairs=2,n_trials=3)
        keys=f[['pair','trial']].iloc[::-1].reset_index(drop=True)
        ea,eb=m.align_roi(f,keys,a[::-1],b[::-1])
        np.testing.assert_array_equal(ea,a)
        np.testing.assert_array_equal(eb,b)
        bad=keys.copy();bad.loc[0,'trial']=77
        with self.assertRaisesRegex(ValueError,'key mismatch'):
            m.align_roi(f,bad,a,b)

    def test_gpu_free_encoder_retains_prepool_dimensions(self):
        import torch
        class Fake(torch.nn.Module):
            def forward(self,x):return x.mean(dim=-1,keepdim=True).expand(-1,-1,-1,200)
        rng=np.random.default_rng(8)
        x=rng.standard_normal((5,27,4,200)).astype(np.float32)
        z=m.encode_roi(Fake(),torch.device('cpu'),x,m.roi_indices(CHANNELS),batch_size=2)
        self.assertEqual(z.shape,(5,4,200))
        np.testing.assert_allclose(m.weighted_global(z,m.roi_indices(CHANNELS)),x.mean(axis=(1,2,3))[:,None]*np.ones((5,200)),atol=1e-6)


class IntegrationTests(unittest.TestCase):
    def _make_mock_pair(self,root):
        import torch
        class Fake(torch.nn.Module):
            def forward(self,x):
                # deterministic and nontrivial, identical for frozen global and spatial passes
                return (x.mean(dim=-1,keepdim=True)+x[...,0:1]*.001).expand(-1,-1,-1,200)
        pair=1
        pre=root/'outputs/preprocessing/sub-01';pre.mkdir(parents=True)
        conn=root/'outputs/connectivity/sub-01';conn.mkdir(parents=True)
        ckpt=root/'external/CBraMod/pretrained_weights';ckpt.mkdir(parents=True)
        (ckpt/'pretrained_weights.pth').write_bytes(b'synthetic checkpoint is not real')
        eeg=np.zeros((4,2,27,1000),np.float32)
        for w in range(4):
            for ch in range(27):
                eeg[w,0,ch,:]=(ch+3+w)*.8e-6
                eeg[w,1,ch,:]=(ch+6+w)*1e-6
        np.savez_compressed(pre/'aligned_windows.npz', eeg=eeg,
            sampling_rate_hz=np.array(250),scalp_channel_names=np.array(REAL_SUB01_CHANNELS),
            channel_names_A=np.array(['A_'+c for c in REAL_SUB01_CHANNELS]),
            channel_names_B=np.array(['B_'+c for c in REAL_SUB01_CHANNELS]))
        meta=pd.DataFrame({'trial':[1,1,1,2],'start_s':[1,3,5,12],
                           'end_s':[5,7,9,16],'kept':['True']*4,'data_index':[0,1,2,3]})
        meta.to_csv(pre/'window_metadata.csv',index=False)
        pd.DataFrame({'pair':[1,1],'trial':[1,2], 'rating_A':[3,4],
                      'rating_B':[4,5]}).to_csv(conn/'trial_targets.csv',index=False)
        sha=frozen.sha256(ckpt/'pretrained_weights.pth')
        return Fake(),torch.device('cpu'),sha

    def test_pair_extraction_crosscheck_provenance_cache_and_persons(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            mocked=self._make_mock_pair(root)
            with patch.object(frozen,'load_frozen_encoder',return_value=mocked):
                frozen.extract_pair(root,1,batch_size=2)
                m.extract_pair(root,1,batch_size=2)
            file=root/m.BASE/'sub-01/roi_embeddings.npz'
            with np.load(file,allow_pickle=False) as z:
                self.assertEqual(z['embedding_A'].shape,(2,800))
                self.assertGreater(float(np.max(abs(z['embedding_A']-z['embedding_B']))),0)
                self.assertEqual(z['n_nonoverlap'].tolist(),[2,1])
            with patch.object(frozen,'load_frozen_encoder',side_effect=RuntimeError('should not run')):
                m.extract_pair(root,1,batch_size=2)
            file_path=root/'outputs/preprocessing/sub-01/window_metadata.csv'
            file_path.touch()
            with self.assertRaisesRegex(ValueError,'stale'):
                m.extract_pair(root,1,batch_size=2)

    def test_historic_provenance_corruption_fatal(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            mocked=self._make_mock_pair(root)
            with patch.object(frozen,'load_frozen_encoder',return_value=mocked):
                frozen.extract_pair(root,1,batch_size=2)
            p=root/frozen.BASE/'sub-01/complete.json'
            import json
            info=json.loads(p.read_text());info['checkpoint_sha256']='wrong';p.write_text(json.dumps(info))
            with self.assertRaisesRegex(ValueError,'stale'):
                m.extract_pair(root,1,batch_size=2)

    def test_shared_person_nested_pair_cv_on_synthetic(self):
        frame,a,b=synthetic(n_pairs=10,n_trials=5)
        s,c,o=m.evaluate(frame,a,b,outer=5,inner=3,alphas_b=(1.,10.),
                         alphas_e=(1.,10.,100.),gammas=(0.,1.),draws=60,require_history=False)
        self.assertEqual(len(o),50)
        self.assertTrue((o.groupby('pair').fold.nunique()==1).all())
        self.assertTrue({'behavior_spatial_roi_A','behavior_spatial_roi_B'}.issubset(o.columns))
        scores=s.set_index(['model','target'])
        self.assertLess(scores.loc[('behavior_spatial_roi','pooled'),'MAE'],
                        scores.loc[('condition_behavior','pooled'),'MAE'])
        self.assertTrue(((c.model_1=='behavior_spatial_roi') &
                         (c.model_2=='condition_behavior') &
                         (c.target=='difference_A_minus_B')).any())

    def test_heldout_labels_do_not_affect_predictions(self):
        frame,a,b=synthetic(n_pairs=8,n_trials=3)
        k=dict(smoke=True,outer=4,inner=2,alphas_b=(1.,),alphas_e=(1.,10.),
               gammas=(0.,1.),draws=20,require_history=False)
        _,_,first=m.evaluate(frame,a,b,**k)
        changed=frame.copy()
        chosen=set(first.pair)
        mask=changed.pair.isin(chosen)
        changed.loc[mask,'rating_A']=1.;changed.loc[mask,'rating_B']=7.
        changed['rating_mean']=(changed.rating_A+changed.rating_B)/2
        _,_,second=m.evaluate(changed,a,b,**k)
        for col in ('behavior_spatial_roi_A','behavior_spatial_roi_B',
                    'condition_spatial_roi_A','condition_spatial_roi_B'):
            np.testing.assert_allclose(first[col],second[col],rtol=0,atol=1e-11)

    def test_gamma_zero_recovers_exact_behavior_baseline(self):
        frame,a,b=synthetic(n_pairs=8,n_trials=3)
        _,_,o=m.evaluate(frame,a,b,smoke=True,outer=4,inner=2,alphas_b=(1.,),
                         alphas_e=(1.,),gammas=(0.,),draws=20,require_history=False)
        for person in ('A','B'):
            np.testing.assert_array_equal(o['behavior_spatial_roi_'+person],o['condition_behavior_'+person])

    def test_prior_historical_oof_comparisons_not_used_in_training(self):
        frame,a,b=synthetic(n_pairs=8,n_trials=3)
        k=dict(outer=4,inner=2,alphas_b=(1.,),alphas_e=(1.,),gammas=(0.,1.),draws=20,
               require_history=False)
        _,_,baseline=m.evaluate(frame,a,b,**k)
        # The same OOF folds and baselines; arbitrary historical personal predictor values.
        old=baseline.copy()
        old['behavior_self_A']=np.clip(baseline.behavior_spatial_roi_A+.2,1,7)
        old['behavior_self_B']=np.clip(baseline.behavior_spatial_roi_B-.2,1,7)
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'old.csv';old.to_csv(p,index=False)
            summ,paired,oof=m.evaluate(frame,a,b,**(k|{'require_history':True}),
                                      prior_riem=p,prior_global=p)
            np.testing.assert_allclose(baseline.behavior_spatial_roi_A,oof.behavior_spatial_roi_A)
            self.assertIn('prior_riemannian',set(summ.model))
            self.assertIn('prior_cbramod_global',set(summ.model))
            self.assertTrue(((paired.model_1=='behavior_spatial_roi') &
                             (paired.model_2=='prior_cbramod_global')).any())
            wrong=old.copy();wrong.loc[0,'condition_behavior_A']+=.2;wrong.to_csv(p,index=False)
            with self.assertRaisesRegex(ValueError,'baseline'):
                m.evaluate(frame,a,b,**(k|{'require_history':True}),prior_riem=p,prior_global=p)


if __name__=='__main__':
    unittest.main()
