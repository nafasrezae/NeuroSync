"""Synthetic tests for the genuine gated two-transformer implementation."""
from __future__ import annotations
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from gated_transformer.data import (BANDS, DEFAULT_PAIRS, INTRA_DIM, INTER_DIM,
                                    Trial, invariant_graph_features, load_trials, collate)
from gated_transformer.net import GatedTwoTransformer
from gated_transformer.fit import Config, group_split_indices, run_cv, _condition_baseline


def fake_graphs(n=3, seed=1):
    rng = np.random.default_rng(seed)
    g = rng.uniform(0,0.7,size=(n,5,54,54)).astype(np.float32)
    g = 0.5*(g+g.transpose(0,1,3,2))
    for j in range(54): g[:,:,j,j] = 0
    return g


class GatedModelTests(unittest.TestCase):
    def test_swap_participant_invariance_and_shapes(self):
        g = fake_graphs()
        x,z=invariant_graph_features(g)
        swap=np.r_[np.arange(27,54),np.arange(27)]
        swapped = g[:,:][:,:,swap,:][:,:,:,swap]
        x2,z2=invariant_graph_features(swapped)
        self.assertEqual(x.shape,(3,INTRA_DIM))
        self.assertEqual(z.shape,(3,INTER_DIM))
        np.testing.assert_allclose(x,x2,atol=1e-6)
        np.testing.assert_allclose(z,z2,atol=1e-6)

    def test_masked_model_forward_gate(self):
        rng=np.random.default_rng(3)
        samples=[Trial(1,1,0,4.0,rng.random((1,INTRA_DIM)).astype('float32'),
                       rng.random((1,INTER_DIM)).astype('float32')),
                 Trial(1,2,1,5.0,rng.random((4,INTRA_DIM)).astype('float32'),
                       rng.random((4,INTER_DIM)).astype('float32'))]
        b=collate(samples)
        net=GatedTwoTransformer(d_model=16,heads=4,layers=1,dropout=0).eval()
        with torch.no_grad(): out=net(b['intra'],b['inter'],b['mask'])
        self.assertEqual(out['prediction'].shape,(2,))
        self.assertTrue(torch.isfinite(out['prediction']).all())
        np.testing.assert_allclose(out['gate'].sum(dim=-1).numpy(),[1,1],atol=1e-6)

    def test_group_kfold_and_condition_baseline_only_train(self):
        rng=np.random.default_rng(8)
        samples=[Trial(p,t,t%2,float(p)+0.5,
                       rng.random((1,INTRA_DIM)).astype('float32'),
                       rng.random((1,INTER_DIM)).astype('float32'))
                  for p in range(1,11) for t in range(1,4)]
        for _,tr,te in group_split_indices(samples,Config(folds=5)):
            self.assertFalse({samples[i].pair for i in tr}&{samples[i].pair for i in te})
        train=samples[:5]
        test=[Trial(12,1,1,7.0,train[0].intra,train[0].inter)]
        a,_ = _condition_baseline(train,test)
        test[0].y=1.0
        b,_ = _condition_baseline(train,test)
        np.testing.assert_allclose(a,b)

    def test_load_real_npz_schema_from_synthetic_files(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            folder=root/'outputs/connectivity/sub-01'
            folder.mkdir(parents=True)
            (folder/'complete.json').write_text(json.dumps({'n_trials':2}))
            pd.DataFrame({'pair':[1,1],'trial':[1,2], 'condition':[1,0],
                          'rating_mean':[5.0,3.5]}).to_csv(folder/'trial_targets.csv',index=False)
            names=[f'A_C{i}' for i in range(27)]+[f'B_C{i}' for i in range(27)]
            np.savez_compressed(folder/'window_plv.npz',plv=fake_graphs(3),
                                trial=np.array([1,1,2]), data_index=np.arange(3),
                                band_names=np.array(BANDS),channel_names=np.array(names))
            samples=load_trials(root,[1])
            self.assertEqual(len(samples),2)
            self.assertEqual([len(s.intra) for s in samples],[2,1])
            self.assertEqual([s.y for s in samples],[5.0,3.5])

    def test_two_fold_smoke_cv_with_synthetic_trials(self):
        rng=np.random.default_rng(10)
        sample=[]
        for pair in range(1,11):
            for tid in range(1,4):
                sample.append(Trial(pair,tid,tid%2,4.0+float(tid%2),
                                    rng.uniform(0,0.6,size=(2,INTRA_DIM)).astype('float32'),
                                    rng.uniform(0,0.6,size=(2,INTER_DIM)).astype('float32')))
        with tempfile.TemporaryDirectory() as temp:
            config=Config(folds=5,fold_limit=2,epochs=2,patience=1,
                          batch_size=16,d_model=8,heads=2,layers=1,seed=2)
            df,summary=run_cv(sample,config,Path(temp),save_checkpoints=False)
            self.assertEqual(df.fold.nunique(),2)
            self.assertEqual(df.pair.nunique(),4)
            self.assertEqual(len(df),12)
            self.assertFalse(summary['is_full_grouped_cv'])
            self.assertTrue((Path(temp)/'oof_predictions.csv').exists())


if __name__=='__main__':
    unittest.main()
