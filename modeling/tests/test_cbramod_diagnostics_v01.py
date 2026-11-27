"""Offline synthetic quality checks; do NOT measure real NeuroSync performance."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cbramod_diagnostics_v01 as mod
import cbramod_frozen_v01 as frozen


class DiagnosticTests(unittest.TestCase):
    @staticmethod
    def make_root(tmp,*,pairs=(1,3)):
        root=Path(tmp)
        checkpoint=root/'external/CBraMod/pretrained_weights/pretrained_weights.pth'
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(b'fake-offline-test-checkpoint')
        digest=frozen.sha256(checkpoint)
        rng=np.random.default_rng(9)
        for pair in pairs:
            b=root/frozen.BASE/f'sub-{pair:02d}'
            b.mkdir(parents=True)
            raw=root/f'outputs/preprocessing/sub-{pair:02d}'
            raw.mkdir(parents=True)
            source=raw/'aligned_windows.npz'; source.write_bytes(b'stub-source-for-signature')
            meta=raw/'window_metadata.csv'; meta.write_text('kept,trial\ntrue,1\n')
            z=rng.normal(0,.15,(3,200))
            A=z+pair*.015
            B=z+.04+rng.normal(0,.03,(3,200))
            counts=np.array([1,2,3])
            np.savez_compressed(b/'embeddings.npz',pair=np.full(3,pair),trial=np.array([1,2,3]),
                                embedding_A=A,embedding_B=B,n_nonoverlap=counts,
                                channel_names=np.array([f'C{i}' for i in range(27)]),
                                pretrained_checkpoint_sha256=np.array(digest))
            done={'pair':pair,'n_trials':3,'n_nonoverlap_windows':6,
                  'windows_above_100uv_pre_resampling':1,'checkpoint_sha256':digest,
                  'source_signature':frozen._signature(source,meta,digest,code=Path(frozen.__file__))}
            (b/'complete.json').write_text(json.dumps(done))
        return root

    def test_exact_anova_decomposition(self):
        rng=np.random.default_rng(1)
        x=rng.normal(size=(5,27,4,200))
        d=mod.decompose_prepooling(x)
        self.assertTrue(np.allclose(d[['spatial_fraction','temporal_fraction',
           'spatial_temporal_interaction_fraction']].sum(axis=1),1,atol=1e-9))
        self.assertTrue((d.total_energy_per_channel_patch>0).all())

    def test_spatial_only_energy(self):
        rng=np.random.default_rng(4)
        x=np.broadcast_to(rng.normal(size=(1,27,1,200)),(1,27,4,200))
        d=mod.decompose_prepooling(x).iloc[0]
        self.assertAlmostEqual(d.spatial_fraction,1,places=9)
        self.assertAlmostEqual(d.temporal_fraction,0,places=9)
        self.assertAlmostEqual(d.spatial_temporal_interaction_fraction,0,places=9)

    def test_temporal_only_energy(self):
        rng=np.random.default_rng(6)
        x=np.broadcast_to(rng.normal(size=(1,1,4,200)),(1,27,4,200))
        d=mod.decompose_prepooling(x).iloc[0]
        self.assertAlmostEqual(d.temporal_fraction,1,places=9)

    def test_constant_activation_no_division_by_zero(self):
        x=np.ones((2,27,4,200))*2
        d=mod.decompose_prepooling(x)
        self.assertTrue(np.allclose(d.total_energy_per_channel_patch,0))
        self.assertTrue(np.isfinite(d.to_numpy(float)).all())

    def test_reject_wrong_prepool_shape_and_nan(self):
        with self.assertRaises(ValueError):mod.decompose_prepooling(np.zeros((2,27,4,199)))
        bad=np.zeros((2,27,4,200));bad[0,1,2,3]=np.nan
        with self.assertRaises(ValueError):mod.decompose_prepooling(bad)

    def test_cache_alignment_counts_and_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            root=self.make_root(d)
            keys,a,b,sha=mod.load_caches(root,pairs=(1,3))
            self.assertEqual((len(keys),a.shape,b.shape),(6,(6,200),(6,200)))
            self.assertEqual(set(keys.pair),{1,3})
            self.assertEqual(sha,frozen.sha256(root/'external/CBraMod/pretrained_weights/pretrained_weights.pth'))
            self.assertEqual(keys.n_windows.sum(),12)

    def test_stale_source_signature_fails(self):
        with tempfile.TemporaryDirectory() as d:
            root=self.make_root(d)
            (root/'outputs/preprocessing/sub-01/window_metadata.csv').write_text('changed')
            with self.assertRaisesRegex(ValueError,'Stale embedding cache'):
                mod.load_caches(root,pairs=(1,3))

    def test_unauthorized_checkpoint_change_fails(self):
        with tempfile.TemporaryDirectory() as d:
            root=self.make_root(d)
            (root/'external/CBraMod/pretrained_weights/pretrained_weights.pth').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'checkpoint hash does not match'):
                mod.load_caches(root,pairs=(1,3))

    def test_mismatched_provenance_window_count_fails(self):
        with tempfile.TemporaryDirectory() as d:
            root=self.make_root(d)
            file=root/frozen.BASE/'sub-01/complete.json'
            old=json.loads(file.read_text());old['n_nonoverlap_windows']=7
            file.write_text(json.dumps(old))
            with self.assertRaisesRegex(ValueError,'windows count'):
                mod.load_caches(root,pairs=(1,3))

    def test_pair_shift_controls_not_cross_dyad(self):
        keys=pd.DataFrame({'pair':[1]*5+[3]*5,'trial':list(range(1,6))*2})
        rng=np.random.default_rng(55)
        z=rng.normal(size=(10,200))
        # Highly trial-specific A/B for same time, shuffled B much less similar
        result=mod.pair_control(keys,z,z+0.01*rng.normal(size=z.shape))
        self.assertEqual(len(result),2)
        self.assertTrue((result.delta_actual_minus_shifted>0.5).all())

    def test_history_key_guard(self):
        keys=pd.DataFrame({'pair':[1,1,3,3],'trial':[1,2,1,2]})
        old=keys.copy()
        old['rating_A']=[4]*4;old['rating_B']=[5]*4
        old['behavior_self_A']=[4]*4;old['behavior_self_B']=[5]*4
        old['condition_behavior_A']=[4]*4;old['condition_behavior_B']=[5]*4
        self.assertEqual(len(mod.validate_oof_alignment(keys,old)),4)
        old.loc[0,'trial']=99
        with self.assertRaisesRegex(ValueError,'trial keys differ'):
            mod.validate_oof_alignment(keys,old)

    def test_audit_does_not_train_or_require_eeg_reextraction(self):
        with tempfile.TemporaryDirectory() as d:
            root=self.make_root(d)
            output=root/'new_diagnostics'
            with patch.object(frozen,'load_frozen_encoder',side_effect=AssertionError('should not load encoder')):
                tr,q,sim,geom=mod.audit(root,output,pairs=(1,3),require_history=False)
            self.assertEqual(len(tr),6)
            self.assertEqual(q.total_windows.sum(),12)
            self.assertEqual(len(sim),2)
            for file in ('REPORT.md','embedding_geometry.json','pair_quality_diagnostics.csv',
                         'same_trial_vs_shifted_similarity.csv','top_embedding_outliers.csv'):
                self.assertTrue((output/file).is_file(),file)
            self.assertGreater(geom['effective_rank_entropy'],1)

    def test_structure_reencodes_only_sampled_windows_with_fake_encoder(self):
        import torch
        class FakeFrozen:
            def __call__(self,x):
                # A valid 27x4x200 tensor with channel and patch variation.
                c=torch.arange(27,dtype=x.dtype,device=x.device)[None,:,None,None]/10
                t=torch.arange(4,dtype=x.dtype,device=x.device)[None,None,:,None]/10
                return x.mean(dim=-1,keepdim=True).expand(-1,-1,-1,200) + c + t
        with tempfile.TemporaryDirectory() as d:
            root=self.make_root(d,pairs=(1,))
            raw=root/'outputs/preprocessing/sub-01'
            source=raw/'aligned_windows.npz'
            meta=raw/'window_metadata.csv'
            target=root/'outputs/connectivity/sub-01/trial_targets.csv'
            target.parent.mkdir(parents=True,exist_ok=True)
            pd.DataFrame({'pair':[1]*3,'trial':[1,2,3]}).to_csv(target,index=False)
            rng=np.random.default_rng(5)
            eeg=rng.normal(0,15e-6,size=(6,2,27,1000)).astype(np.float32)
            np.savez_compressed(source,eeg=eeg,sampling_rate_hz=np.array(250),
               scalp_channel_names=np.array([f'C{i}' for i in range(27)]),
               channel_names_A=np.array([f'A_C{i}' for i in range(27)]),
               channel_names_B=np.array([f'B_C{i}' for i in range(27)]))
            pd.DataFrame([{'trial':t,'start_s':i*4,'end_s':(i+1)*4,
              'data_index':(t-1)*2+i,'kept':True} for t in range(1,4)
              for i in range(2)]).to_csv(meta,index=False)
            done=root/frozen.BASE/'sub-01/complete.json'
            old=json.loads(done.read_text())
            old['source_signature']=frozen._signature(source,meta,old['checkpoint_sha256'],
                code=Path(frozen.__file__))
            done.write_text(json.dumps(old))
            with patch.object(frozen,'load_frozen_encoder',return_value=(FakeFrozen(),torch.device('cpu'),old['checkpoint_sha256'])):
                raw_stats,summary=mod.structure(root,root/'new_structure',pairs=(1,),
                                                  max_windows_per_pair=2,device='cpu',batch_size=2)
            self.assertEqual(len(raw_stats),4)
            self.assertEqual(set(raw_stats.person),{'A','B'})
            self.assertTrue((raw_stats.spatial_fraction>0).all())
            self.assertTrue((raw_stats.temporal_fraction>0).all())
            self.assertTrue((root/'new_structure/STRUCTURE_REPORT.md').is_file())

    def test_error_join_without_future_train(self):
        with tempfile.TemporaryDirectory() as d:
            root=self.make_root(d)
            keys,a,b,digest=mod.load_caches(root,pairs=(1,3))
            old=keys[['pair','trial']].copy()
            old['rating_A']=4;old['rating_B']=5
            old['behavior_self_A']=4.1;old['behavior_self_B']=4.9
            old['condition_behavior_A']=3.8;old['condition_behavior_B']=5.2
            old['fold']=[1]*3+[2]*3
            path=root/'history.csv';old.to_csv(path,index=False)
            qc=mod.summarize_pairs(mod.per_trial_stats(keys,a,b))
            errors,corrs=mod.explorative_errors(keys,path,pair_qc=qc)
            self.assertEqual(errors.shape[0],2)
            self.assertTrue(np.allclose(errors.MAE_riemannian_self,.1))
            self.assertTrue((corrs.n_pairs==2).all())

if __name__=='__main__':unittest.main()
