"""Tests do not download the 20-MB external checkpoint or read user EEG."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cbramod_frozen_v01 as m


class InputTests(unittest.TestCase):
    def _meta(self):
        return pd.DataFrame({'trial':[1,1,1,2], 'start_s':[1.,3.,5.,12.],
                             'end_s':[5.,7.,9.,16.], 'data_index':[0,1,2,3],
                             'kept':['True']*4})

    def test_nonoverlapping_windows(self):
        selected=m.selected_indices(self._meta(),4,250,1000)
        self.assertEqual(selected,{1:[0,2],2:[3]})

    def test_missing_trial_fatal(self):
        dummy={'eeg':np.ones((4,2,27,1000),np.float32)*1e-6,
               'sampling_rate_hz':np.array(250.),
               'channel_names_A':np.array(['A_'+str(j) for j in range(27)]),
               'channel_names_B':np.array(['B_'+str(j) for j in range(27)]),
               'scalp_channel_names':np.array([str(j) for j in range(27)])}
        self.assertRaisesRegex(ValueError,'Trial IDs mismatch',m.validate_eeg_metadata,
                               dummy,self._meta(),[1,2,3])

    def test_person_channel_swap_fatal(self):
        dummy={'eeg':np.zeros((4,2,27,1000)), 'sampling_rate_hz':np.array(250.),
               'channel_names_A':np.array(['B_'+str(j) for j in range(27)]),
               'channel_names_B':np.array(['A_'+str(j) for j in range(27)]),
               'scalp_channel_names':np.array([str(j) for j in range(27)])}
        self.assertRaisesRegex(ValueError,'channel order mismatch',m.validate_eeg_metadata,
                               dummy,self._meta(),[1,2])

    def test_resampling_and_amplitude_scale(self):
        x=np.ones((2,2,27,1000),np.float32)*100e-6
        y=m.prep_batch(x,250.)
        self.assertEqual(y.shape,(4,27,4,200))
        self.assertAlmostEqual(float(y[0,0,2,100]),1.,places=3)

    def test_nans_fatal(self):
        x=np.ones((1,2,27,1000),np.float32)
        x[0,1,0,0]=np.nan
        self.assertRaisesRegex(ValueError,'Non-finite',m.prep_batch,x,250)

    def test_fake_frozen_encoder_output(self):
        import torch
        class FakeModel(torch.nn.Module):
            def forward(self,x):
                return x[...,0].unsqueeze(-1).expand(-1,-1,-1,200)
        x=np.ones((3,27,4,200),np.float32)
        out=m.encode_frozen(FakeModel(),torch.device('cpu'),x,batch_size=2)
        self.assertEqual(out.shape,(3,200))
        self.assertTrue(np.allclose(out,1))

    def test_synthetic_pair_extraction_writes_person_order_and_cache(self):
        import torch
        class FakeModel(torch.nn.Module):
            def forward(self, x):
                return x.mean(dim=-1,keepdim=True).expand(-1,-1,-1,200)
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            pre=root/'outputs/preprocessing/sub-01'
            pre.mkdir(parents=True)
            conn=root/'outputs/connectivity/sub-01'
            conn.mkdir(parents=True)
            repo=root/'external/CBraMod/pretrained_weights'
            repo.mkdir(parents=True)
            ckpt=repo/'pretrained_weights.pth'
            ckpt.write_bytes(b'fake_pretrained_checkpoint_test_only')
            data=np.zeros((4,2,27,1000),np.float32)
            data[:,0]=10e-6
            data[:,1]=30e-6
            channels=np.array(['F'+str(j) for j in range(27)])
            np.savez_compressed(pre/'aligned_windows.npz',eeg=data,
                sampling_rate_hz=np.array(250.),scalp_channel_names=channels,
                channel_names_A=np.array(['A_'+x for x in channels]),
                channel_names_B=np.array(['B_'+x for x in channels]))
            meta=self._meta()
            meta['rating_A']=[3,3,3,4]
            meta['rating_B']=[4,4,4,5]
            meta.to_csv(pre/'window_metadata.csv',index=False)
            pd.DataFrame({'pair':[1,1],'trial':[1,2],
                'rating_A':[3,4],'rating_B':[4,5]}).to_csv(
                    conn/'trial_targets.csv',index=False)
            with patch.object(m,'load_frozen_encoder',return_value=(
                FakeModel(),torch.device('cpu'),m.sha256(ckpt))):
                m.extract_pair(root,1,batch_size=2)
            file=root/m.BASE/'sub-01/embeddings.npz'
            with np.load(file) as z:
                self.assertEqual(z['embedding_A'].shape,(2,200))
                self.assertTrue(np.all(z['embedding_B']>z['embedding_A']))
                self.assertEqual(z['trial'].tolist(),[1,2])
                self.assertEqual(z['n_nonoverlap'].tolist(),[2,1])
            # Valid cache must not reload any weights (or transform data twice).
            with patch.object(m,'load_frozen_encoder',side_effect=RuntimeError('should cache')):
                m.extract_pair(root,1,batch_size=2)

    def test_directional_difference_changes_sign(self):
        rng=np.random.default_rng(5)
        a=rng.standard_normal((40,200));b=rng.standard_normal((40,200))
        x=a-b
        y=x[:,0]*.6-x[:,1]*.3
        out=m.fit_diff(x,y,x,10)
        swapped=m.fit_diff(x,y,-x,10)
        self.assertTrue(np.allclose(out,-swapped))
        self.assertLess(np.mean((out-y)**2),np.mean(y*y))

    def test_pair_bootstrap_uses_pairs(self):
        pairs=np.repeat(np.arange(4),5)
        yy=np.zeros(20)
        p1=np.zeros(20)
        p2=np.ones(20)
        d,lo,hi,n=m.bootstrap(yy,p1,p2,pairs,draws=100)
        self.assertEqual((d,lo,hi,n),(-1.,-1.,-1.,4))


class PipelineTests(unittest.TestCase):
    def test_synthetic_oof_two_heads_preserve_paired_folds(self):
        rng=np.random.default_rng(12)
        n_pairs=10
        n_trials=4
        n=n_pairs*n_trials
        pair=np.repeat(np.arange(1,n_pairs+1),n_trials)
        trial=np.tile(np.arange(1,n_trials+1),n_pairs)
        cond=trial%2
        behavior=rng.normal(size=n)
        a=rng.normal(size=(n,200))
        b=rng.normal(size=(n,200))
        ym=np.clip(4+0.2*cond+0.7*behavior,1,7)
        yd=np.clip(0.7*(a[:,0]-b[:,0]),-2,2)
        # no clipping of individual labels needed for this synthetic range
        frame=pd.DataFrame({'pair':pair,'trial':trial,'condition':cond,
                            'mean_synchronization_performance':behavior,
                            'rating_mean':ym,'rating_A':ym+yd/2,'rating_B':ym-yd/2})
        with tempfile.TemporaryDirectory() as td:
            s,comp,oof=m.assess(frame,a,b,outer=5,inner=4,
                                alpha_e=(1.,100.),gamma_e=(0.,1.),save_dir=Path(td),
                                require_history=False)
            self.assertEqual(len(oof),n)
            self.assertEqual(oof.fold.nunique(),5)
            self.assertTrue((oof.groupby('pair').fold.nunique()==1).all())
            self.assertTrue(np.allclose(oof.behavior_zero_A,oof.behavior_zero_B))
            self.assertTrue(np.allclose(oof.behavior_both_eeg_mean,
                               (oof.behavior_both_eeg_A+oof.behavior_both_eeg_B)/2))
            self.assertTrue(np.allclose(oof.behavior_both_eeg_difference_A_minus_B,
                                oof.behavior_both_eeg_A-oof.behavior_both_eeg_B))
            self.assertIn('difference_A_minus_B',set(s.target))
            self.assertEqual(len(comp),7)
            self.assertTrue((Path(td)/'summary.csv').is_file())

    def test_test_labels_cannot_change_predictions_for_same_fold(self):
        rng=np.random.default_rng(7)
        pairs=np.repeat(np.arange(1,11),3)
        n=len(pairs)
        a=rng.normal(size=(n,200))
        b=rng.normal(size=(n,200))
        frame=pd.DataFrame({'pair':pairs,'trial':np.tile([1,2,3],10),
                            'condition':np.tile([0,1,0],10),
                            'mean_synchronization_performance':rng.normal(size=n),
                            'rating_mean':rng.uniform(2.5,5.5,n),
                            'rating_A':rng.uniform(2.5,5.5,n),
                            'rating_B':rng.uniform(2.5,5.5,n)})
        frame['rating_mean']=(frame.rating_A+frame.rating_B)/2
        _,_,out1=m.assess(frame,a,b,smoke=True,outer=5,inner=4,alpha_e=(1.,),gamma_e=(0.,1.))
        perturbed=frame.copy()
        mask=perturbed.pair.isin(out1.pair.unique())
        perturbed.loc[mask,'rating_A']=1.
        perturbed.loc[mask,'rating_B']=7.
        perturbed['rating_mean']=(perturbed.rating_A+perturbed.rating_B)/2
        _,_,out2=m.assess(perturbed,a,b,smoke=True,outer=5,inner=4,alpha_e=(1.,),gamma_e=(0.,1.))
        columns=[col for col in out1 if col.endswith(('_A','_B','_mean','_difference_A_minus_B')) and
                 col not in ('rating_A','rating_B','rating_mean')]
        self.assertEqual(out1[['pair','trial']].values.tolist(),out2[['pair','trial']].values.tolist())
        for col in columns:
            self.assertTrue(np.allclose(out1[col],out2[col]),col)


if __name__=='__main__':
    unittest.main()
