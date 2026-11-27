"""Tests for independent Transformer-expert ablations (no EEG required)."""
from __future__ import annotations
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train_ablation_v02 import (baselines, choose_fixed_weight,
                                choose_residual_scale, run_cv)
from gated_transformer.data import Trial, INTRA_DIM, INTER_DIM


class TestAblation(unittest.TestCase):
    def test_fixed_weight_prefers_better_inner_validation_expert(self):
        y=np.array([4.,6.,3.,5.])
        excellent=np.array([4.,6.,3.,5.])
        poor=np.full(4,3.)
        w,_=choose_fixed_weight(y, excellent, poor)
        self.assertEqual(w, 1.)
        w,_=choose_fixed_weight(y, poor, excellent)
        self.assertEqual(w, 0.)

    def test_residual_shrinkage_can_select_exact_baseline(self):
        y=np.array([3.,4.,5.])
        base=np.array([3.,4.,5.])
        wrong=np.array([2.,2.,2.])
        self.assertEqual(choose_residual_scale(y, base, wrong),0.)
        self.assertEqual(choose_residual_scale(y, base, y),0.)

    def test_condition_baseline_train_only(self):
        rng=np.random.default_rng(1)
        dummy=Trial(1,1,1,5.,rng.random((1,INTRA_DIM),dtype=np.float32),
                    rng.random((1,INTER_DIM),dtype=np.float32))
        t0=Trial(1,2,0,3.,dummy.intra,dummy.inter)
        test=Trial(99,1,1,1.,dummy.intra,dummy.inter)
        a,_,_=baselines([dummy,t0],[test])
        test.y=7.
        b,_,_=baselines([dummy,t0],[test])
        np.testing.assert_array_equal(a,b)
        self.assertEqual(a[0],5.)

    def test_full_synthetic_one_fold_pipeline(self):
        rng=np.random.default_rng(10)
        samples=[]
        for pair in range(1,11):
            for trial in range(1,4):
                x=rng.uniform(.05,.6,(2,INTRA_DIM)).astype(np.float32)
                z=rng.uniform(.05,.6,(2,INTER_DIM)).astype(np.float32)
                samples.append(Trial(pair,trial,trial%2,4+float(trial%2),x,z))
        params=Namespace(seed=7,folds=5,epochs=1,patience=1,batch_size=16,
                         lr=.0005, weight_decay=.01,residual_penalty=.1,
                         d_model=8,heads=2,layers=1,dropout=0.,device='cpu',smoke=True)
        with tempfile.TemporaryDirectory() as tmp:
            df,summary=run_cv(samples,params,Path(tmp))
            self.assertEqual(df.pair.nunique(),2)
            self.assertEqual(df.shape[0],6)
            self.assertEqual(summary.shape[0],7)
            self.assertTrue((Path(tmp)/'summary.csv').exists())
            self.assertTrue(np.isfinite(df['condition_plus_inter_residual']).all())

if __name__=='__main__': unittest.main()
