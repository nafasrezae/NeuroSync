"""Unit/integration checks with synthetic data only; no real EEG or pretrained weight download."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cbramod_individual_v02 as m


def synthetic(*, n_pairs=10, n_trials=8, signal=0.8, seed=123):
    rng=np.random.default_rng(seed)
    n=n_pairs*n_trials
    a=np.zeros((n,200),float)
    b=np.zeros_like(a)
    a[:,0]=rng.normal(size=n)
    b[:,0]=rng.normal(size=n)
    a[:,1]=rng.normal(size=n)
    b[:,1]=rng.normal(size=n)
    cond=np.tile([0,1]*((n_trials+1)//2),n_pairs)[:n]
    beh=rng.normal(size=n)
    base=4+.12*cond+.1*beh
    ya=np.clip(base+signal*a[:,0]+rng.normal(0,.03,n),1,7)
    yb=np.clip(base+signal*b[:,0]+rng.normal(0,.03,n),1,7)
    frame=pd.DataFrame(dict(pair=np.repeat(np.arange(1,n_pairs+1),n_trials),
                trial=np.tile(np.arange(1,n_trials+1),n_pairs),condition=cond,
                mean_synchronization_performance=beh,
                rating_A=ya,rating_B=yb,rating_mean=(ya+yb)/2))
    return frame,a,b


class StructuralTests(unittest.TestCase):
    def test_direct_self_feature_order(self):
        a=np.zeros((3,200)); b=np.ones((3,200))*5
        x=m.make_person_views(a,b)['self']
        self.assertEqual(x.shape,(6,200))
        self.assertTrue(np.all(x[0::2] == 0))
        self.assertTrue(np.all(x[1::2] == 5))

    def test_partner_feature_order_and_swap_equivariance(self):
        rng=np.random.default_rng(11)
        a=rng.normal(size=(5,200)); b=rng.normal(size=(5,200))
        for view in m.VIEWS:
            x=m.make_person_views(a,b,views=(view,))[view]
            y=m.make_person_views(b,a,views=(view,))[view]
            self.assertTrue(np.array_equal(x.reshape(5,2,-1)[:,::-1],y.reshape(5,2,-1)))

    def test_invalid_labels_and_trial_keys_fatal(self):
        frame,a,b=synthetic()
        bad=frame.copy(); bad.loc[0,'rating_mean']=2.0
        with self.assertRaisesRegex(ValueError,'rating_mean'):
            m.validate_canonical_frame(bad)
        bad=frame.copy(); bad.loc[1,'trial']=1
        with self.assertRaisesRegex(ValueError,'Duplicated|duplicated'):
            m.validate_canonical_frame(bad)
        bad=frame.copy(); bad.loc[0,'rating_A']=8
        with self.assertRaisesRegex(ValueError,'ratings'):
            m.validate_canonical_frame(bad)

    def test_feature_errors_and_missing_person(self):
        a=np.zeros((4,200));b=np.zeros((3,200))
        with self.assertRaisesRegex(ValueError,'aligned'):
            m.make_person_views(a,b)
        a[1,3]=np.nan
        with self.assertRaises(ValueError):
            m.make_person_views(a,np.zeros_like(a))
        with self.assertRaises(ValueError):
            m.make_person_views(np.zeros((4,200)),np.zeros((4,200)),views=('garbage',))

    def test_exact_canonical_cohort_check(self):
        frame,a,b=synthetic(n_pairs=30,n_trials=40)
        frame=frame.drop([7,534]).reset_index(drop=True)
        # Synthetic 30 pairs / 1198 canonical rows; real pair set is different,
        # so we only assert generic shape and label invariants here.
        self.assertTrue(m.validate_canonical_frame(frame))
        self.assertEqual(len(frame),1198)
        with self.assertRaisesRegex(ValueError,'canonical'):
            m.validate_canonical_frame(frame,real_cohort=True)

    def test_historic_pair_identity_label_fold_and_baseline_guards(self):
        _,_,oof=m.evaluate(*synthetic(n_pairs=8,n_trials=3),
                    smoke=True,outer=4,inner=2,alphas_e=(1.,),
                    alphas_b=(1.,),gammas=(0.,1.),draws=20)
        old=oof.copy()
        for t in ('A','B'):
            old[f'behavior_self_{t}']=old[f'behavior_self_{t}']
        aligned=m.align_prior(oof,oof,old)
        self.assertEqual(len(aligned),len(oof))
        changed=old.copy();changed.loc[0,'rating_A']+=1
        with self.assertRaisesRegex(ValueError,'target/condition'):
            m.align_prior(oof,oof,changed)
        changed=old.copy();changed.loc[0,'fold']+=1
        with self.assertRaisesRegex(ValueError,'fold'):
            m.align_prior(oof,oof,changed)
        changed=old.copy();changed.loc[0,'condition_only_A']+=.2
        with self.assertRaisesRegex(ValueError,'baseline'):
            m.align_prior(oof,oof,changed)
        changed=old.iloc[:-1].copy()
        with self.assertRaisesRegex(ValueError,'keys'):
            m.align_prior(oof,oof,changed)


class PipelineTests(unittest.TestCase):
    def test_direct_individual_signal_is_learnable_in_synthetic_heldout_pairs(self):
        frame,a,b=synthetic()
        summary,paired,oof=m.evaluate(frame,a,b,outer=5,inner=3,
                alphas_e=(1.,10.,100.),gammas=(0.,1.),draws=60,require_prior=False)
        self.assertEqual(len(oof),80)
        self.assertTrue((oof.groupby('pair').fold.nunique()==1).all())
        self.assertTrue(np.allclose(oof.rating_mean,(oof.rating_A+oof.rating_B)/2))
        rows=summary.set_index(['model','target'])
        self.assertLess(rows.loc[('behavior_self','pooled'),'MAE'],
                        rows.loc[('condition_behavior','pooled'),'MAE'])
        self.assertLess(rows.loc[('behavior_self','difference_A_minus_B'),'MAE'],
                        rows.loc[('condition_behavior','difference_A_minus_B'),'MAE'])
        self.assertGreater(float(np.std(oof.behavior_self_A-oof.behavior_self_B)),.1)
        self.assertTrue(set(['behavior_self_A','behavior_self_B']).issubset(oof))

    def test_swapping_persons_swaps_direct_predictions(self):
        frame,a,b=synthetic(n_pairs=8,n_trials=3)
        kwargs=dict(outer=4,inner=2,smoke=True,alphas_e=(10.,),
                    alphas_b=(1.,),gammas=(0.,1.),draws=20)
        _,_,first=m.evaluate(frame,a,b,**kwargs)
        flipped=frame.copy()
        flipped[['rating_A','rating_B']]=frame[['rating_B','rating_A']].to_numpy()
        _,_,second=m.evaluate(flipped,b,a,**kwargs)
        for prefix in ('condition_only','condition_behavior','condition_self','behavior_self'):
            np.testing.assert_allclose(first[prefix+'_A'],second[prefix+'_B'],atol=1e-9,rtol=0)
            np.testing.assert_allclose(first[prefix+'_B'],second[prefix+'_A'],atol=1e-9,rtol=0)

    def test_gamma_zero_returns_exact_person_baselines(self):
        frame,a,b=synthetic(n_pairs=8,n_trials=3)
        _,_,oof=m.evaluate(frame,a,b,outer=4,inner=2,smoke=True,
                              alphas_e=(10.,),gammas=(0.,),alphas_b=(1.,),draws=20)
        for target in ('A','B'):
            np.testing.assert_array_equal(oof['condition_self_'+target],oof['condition_only_'+target])
            np.testing.assert_array_equal(oof['behavior_self_'+target],oof['condition_behavior_'+target])

    def test_heldout_person_labels_do_not_change_own_predictions(self):
        frame,a,b=synthetic(n_pairs=8,n_trials=3)
        kwargs=dict(outer=4,inner=2,smoke=True,alphas_e=(10.,100.),
                    gammas=(0.,1.),alphas_b=(1.,),draws=25)
        _,_,first=m.evaluate(frame,a,b,**kwargs)
        perturbed=frame.copy()
        mask=perturbed.pair.isin(first.pair.unique())
        perturbed.loc[mask,'rating_A']=1
        perturbed.loc[mask,'rating_B']=7
        perturbed['rating_mean']=(perturbed.rating_A+perturbed.rating_B)/2
        _,_,second=m.evaluate(perturbed,a,b,**kwargs)
        for col in ('condition_only_A','condition_only_B',
                    'condition_behavior_A','condition_behavior_B',
                    'condition_self_A','condition_self_B','behavior_self_A','behavior_self_B'):
            np.testing.assert_allclose(first[col],second[col],atol=1e-11,rtol=0)

    def test_historical_predictions_included_without_training_on_them(self):
        frame,a,b=synthetic(n_pairs=8,n_trials=3)
        kwargs=dict(outer=4,inner=2,alphas_e=(10.,),gammas=(0.,1.),
                    alphas_b=(1.,),draws=20,require_prior=False)
        _,_,gold=m.evaluate(frame,a,b,**kwargs)
        old=gold.copy()
        # Arbitrary older model predictions; should only appear in comparison,
        # not change new fit or new OOF predictions.
        old['behavior_self_A']=np.clip(old['behavior_self_A']+.3,1,7)
        old['behavior_self_B']=np.clip(old['behavior_self_B']-.2,1,7)
        with tempfile.TemporaryDirectory() as td:
            prior=Path(td)/'prior.csv'; old.to_csv(prior,index=False)
            summary,contrast,oof=m.evaluate(frame,a,b,prior_path=prior,
                save_dir=Path(td)/'out',**(kwargs | {'require_prior':True}))
            self.assertIn('prior_riemannian_behavior_self',set(summary.model))
            self.assertTrue(((contrast.model_1=='behavior_self') &
                             (contrast.model_2=='prior_riemannian_behavior_self') &
                             (contrast.target=='pooled')).any())
            np.testing.assert_allclose(gold.behavior_self_A,oof.behavior_self_A)
            np.testing.assert_allclose(gold.behavior_self_B,oof.behavior_self_B)
            for name in ('summary.csv','paired_model_comparisons.csv',
                         'chosen_parameters.csv','oof_individual_predictions.csv','run_info.json'):
                self.assertTrue((Path(td)/'out'/name).is_file(),name)


if __name__=='__main__':
    unittest.main()
