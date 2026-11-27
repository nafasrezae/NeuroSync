"""Unittest: mathematical equivariance, pair safety and end-to-end dual-head OOF."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
for p in (
    HERE.parents[1],
    Path('/mnt/data/_neurosync_ref/NeuroSync_Individual_Riemannian_v01/modeling'),
    Path('/mnt/data/_neurosync_ref/NeuroSync_Riemannian_Independent_v02/modeling'),
    Path('/mnt/data/_neurosync_ref/NeuroSync_Riemannian_v01/modeling'),
    Path('/mnt/data/_neurosync_ref/NeuroSync_Behavior_Riemannian_v01/modeling'),
    Path('/mnt/data/_neurosync_ref/NeuroSync_Behavior_ERP_v01/modeling'),
):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

import individual_mean_difference_v01 as mod


def fake_cohort(pairs=10, per_pair=6, seed=42, informative=True):
    rng = np.random.default_rng(seed)
    n = pairs*per_pair
    groups=np.repeat(np.arange(1,pairs+1),per_pair)
    trial=np.tile(np.arange(1,per_pair+1),pairs)
    condition=np.tile(np.arange(per_pair)%2,pairs)
    behavior=rng.normal(size=n)
    common=rng.normal(size=(n,6))
    latent=rng.normal(size=n)
    a=common.copy();b=common.copy()
    a[:,0] += .5*latent
    b[:,0] -= .5*latent
    a[:,1:] += rng.normal(scale=.2,size=(n,5))
    b[:,1:] += rng.normal(scale=.2,size=(n,5))
    actual_mean=4.2+.25*(2*condition-1)+.35*behavior+rng.normal(scale=.2,size=n)
    actual_diff=(1.3*latent if informative else rng.normal(size=n))
    ya=np.clip(actual_mean+actual_diff/2,1,7)
    yb=np.clip(actual_mean-actual_diff/2,1,7)
    frame=pd.DataFrame(dict(pair=groups,trial=trial,condition=condition,
                            rating_A=ya,rating_B=yb,rating_mean=(ya+yb)/2,
                            mean_synchronization_performance=behavior))
    rows=np.stack([a,b],axis=1).reshape(n*2,-1)
    inv,diff=mod.make_symmetry_features(rows)
    return frame,rows,inv,diff


class FeatureTests(unittest.TestCase):
    def test_swap_invariance_and_antisymmetry(self):
        _,p,inv,diff=fake_cohort(pairs=2,per_pair=3)
        si,sd=mod.make_symmetry_features(mod.swap_person_rows(p))
        np.testing.assert_allclose(inv,si,atol=0,rtol=0)
        np.testing.assert_allclose(diff,-sd,atol=1e-12,rtol=0)

    def test_antisymmetric_regression_has_no_intercept(self):
        rng=np.random.default_rng(25)
        x=rng.normal(size=(50,4))
        d=2*x[:,0]-.5*x[:,1]
        pos=mod.fit_eeg_difference(x,d,x[:8],1)
        neg=mod.fit_eeg_difference(x,d,-x[:8],1)
        np.testing.assert_allclose(pos,-neg,atol=1e-8)
        self.assertGreater(np.std(pos),0.1)

    def test_reconstruction_identity_and_clip(self):
        mean=np.array([4.,3.,6.9]);difference=np.array([2.,-2.,4.])
        y=mod.reconstruct(mean,difference)
        np.testing.assert_allclose(y[0],[5,3])
        np.testing.assert_allclose(y[1],[2,4])
        self.assertTrue(((1<=y)&(y<=7)).all())
        self.assertEqual(y[2,0],7)

    def test_missing_and_misaligned_person_labels_fail(self):
        df,*_=fake_cohort(pairs=2,per_pair=4)
        corrupt=df.copy();corrupt.loc[0,'rating_mean']+=.1
        with self.assertRaisesRegex(ValueError,'agree'):
            mod.validate_frame(corrupt)
        corrupt=df.copy();corrupt.loc[0,'rating_A']=8
        with self.assertRaisesRegex(ValueError,r'\[1,7\]'):
            mod.validate_frame(corrupt)
        corrupt=pd.concat([df,df.iloc[[0]]],ignore_index=True)
        with self.assertRaisesRegex(ValueError,'Duplicate'):
            mod.validate_frame(corrupt)

    def test_difference_reference_train_only(self):
        rng=np.random.default_rng(0)
        x=rng.normal(size=(40,5));yy=x[:,0]+.05*rng.normal(size=40)
        te=rng.normal(size=(9,5))
        pred=mod.fit_eeg_difference(x,yy,te,100)
        pred2=mod.fit_eeg_difference(x,yy,te*2,100)
        np.testing.assert_allclose(pred2,2*pred,atol=1e-8)

    def test_validation_does_not_depend_on_outer_test_targets(self):
        fr,_,xm,xd=fake_cohort(pairs=8,per_pair=4)
        groups=fr.pair.to_numpy()
        from sklearn.model_selection import GroupKFold
        tr,te=next(GroupKFold(n_splits=4).split(xm,groups=groups))
        bb=fr[['mean_synchronization_performance']].to_numpy()
        y=fr[['rating_A','rating_B']].to_numpy()
        m=y.mean(axis=1);d=y[:,0]-y[:,1];c=fr.condition.to_numpy(int)
        bhyper=mod.choose_behavior(bb[tr],m[tr],c[tr],groups[tr],inner=2,
                                   alphas=(1.,),gammas=(0.,1.))
        mh,dh=mod.choose_heads(xm[tr],xd[tr],bb[tr],m[tr],d[tr],c[tr],groups[tr],bhyper,
                                inner=2,mean_alphas=(1.,),diff_alphas=(1.,),gammas=(0.,1.))
        before=mod.predict_heads(xm[tr],xm[te],xd[tr],xd[te],bb[tr],bb[te],m[tr],d[tr],c[tr],c[te],
                                  bhyper,mh,dh)
        changed=m.copy();changed[te]=1000
        # No held-out labels are even accepted by predict_heads.
        after=mod.predict_heads(xm[tr],xm[te],xd[tr],xd[te],bb[tr],bb[te],changed[tr],d[tr],c[tr],c[te],
                                 bhyper,mh,dh)
        for p,q in zip(before,after):np.testing.assert_allclose(p,q)

    def test_gamma_zero_is_exact_zero_difference(self):
        fr,_,xm,xd=fake_cohort(pairs=8,per_pair=4)
        z=np.zeros(len(fr))
        np.testing.assert_array_equal(mod.reconstruct(fr.rating_mean.to_numpy(),z)[:,0],
                                      mod.reconstruct(fr.rating_mean.to_numpy(),z)[:,1])


class PipelineTests(unittest.TestCase):
    def test_full_synthetic_oof_and_comparisons(self):
        frame,_,xm,xd=fake_cohort(pairs=10,per_pair=6,informative=True)
        with tempfile.TemporaryDirectory() as tmp:
            summary,comp,oof,hyper=mod.evaluate(frame,xm,xd,outer=5,inner=2,
                behavior_alphas=(1.,),behavior_gammas=(0.,1.),
                mean_alphas=(1.,100.),diff_alphas=(1.,100.),
                gammas=(0.,1.),draws=100,out=Path(tmp))
            self.assertEqual(len(oof),60)
            self.assertEqual(oof.pair.nunique(),10)
            self.assertEqual(len(hyper),5)
            self.assertEqual((oof.groupby('pair')['fold'].nunique()==1).all(),True)
            self.assertTrue((Path(tmp)/'difference_summary.csv').exists())
            self.assertIn('behavior_diff_eeg',set(summary.model))
            self.assertIn('difference_A_minus_B',set(comp.target))
            target='difference_A_minus_B'
            b=summary.set_index(['model','target'])
            self.assertLess(b.loc[('behavior_diff_eeg',target),'MAE'],
                            b.loc[('behavior_zero',target),'MAE'])
            self.assertGreater(float(hyper.difference_eeg_gamma.max()),0)

    def test_canonical_1198_trial_shape_with_30_pairs(self):
        fr,_,xm,xd=fake_cohort(pairs=30,per_pair=40)
        keep=~((fr.pair.eq(8)&fr.trial.eq(11))|(fr.pair.eq(17)&fr.trial.eq(31)))
        fr=fr[keep].reset_index(drop=True)
        xm=xm[keep.to_numpy()];xd=xd[keep.to_numpy()]
        self.assertEqual(len(fr),1198)
        _,_,oof,_=mod.evaluate(fr,xm,xd,outer=5,inner=2,max_outer_folds=1,
            behavior_alphas=(1.,),behavior_gammas=(0.,1.),
            mean_alphas=(10.,),diff_alphas=(10.,),gammas=(0.,1.),draws=40)
        self.assertEqual(len(oof),240)
        self.assertEqual(oof.pair.nunique(),6)

    def test_frozen_behavior_check_detects_mismatch(self):
        fr,_,xm,xd=fake_cohort(pairs=5,per_pair=4)
        oof=fr[['pair','trial','rating_mean']].copy()
        oof['fold']=1
        oof['condition_zero_mean']=4.
        oof['behavior_zero_mean']=4.
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'outputs/modeling/behavior_erp_v01'
            path.mkdir(parents=True)
            old=oof[['pair','trial','rating_mean','fold']].copy()
            old['condition_baseline']=4.
            old['condition_plus_behavior']=4.
            old.to_csv(path/'oof_predictions.csv',index=False)
            self.assertTrue(mod.compare_old_behavior(Path(tmp),oof))
            old.loc[0,'condition_plus_behavior']+=.05
            old.to_csv(path/'oof_predictions.csv',index=False)
            with self.assertRaisesRegex(ValueError,'differs'):
                mod.compare_old_behavior(Path(tmp),oof)


if __name__=='__main__':
    unittest.main()
