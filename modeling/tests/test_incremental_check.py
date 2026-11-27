import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from incremental_check import (fit_conditional_residual_predict,select_alpha_incremental,
                               pair_bootstrap_mae_delta,evaluate)

class IncrementalTests(unittest.TestCase):
    def test_signal_beyond_condition_can_improve_on_unseen_pairs(self):
        rng=np.random.default_rng(9)
        rows=[]
        for p in range(1,16):
            for t in range(1,13):
                c=t%2
                x=rng.normal()
                y=np.clip(3.2+.6*c+.85*x+rng.normal(scale=.17),1.,7.)
                rows.append(dict(pair=p,trial=t,condition=c,rating_mean=y,alpha_inter_AB_mean=x))
        df=pd.DataFrame(rows)
        pred,summ,sel,paird=evaluate(df,{'inter_1':['alpha_inter_AB_mean']},
                       outer_splits=5,inner_splits=3,alphas=(1.,10.,100.,1000.),
                       bootstrap_draws=200,verbose=False)
        r=summ.set_index('model')
        self.assertLess(r.loc['condition_plus_inter_1','MAE'],
                        r.loc['condition_baseline','MAE'])
        self.assertTrue(np.isfinite(pred.filter(like='pred_').to_numpy()).all())
        self.assertTrue((pred.groupby('pair').fold.nunique()==1).all())
        self.assertEqual(len(sel),5)
        self.assertEqual(len(paird),15)

    def test_conditional_baseline_uses_training_labels_only(self):
        xtr=np.zeros((4,1)); ytr=np.array([2.,4.,5.,7.]); ctr=np.array([0.,0.,1.,1.])
        pred=fit_conditional_residual_predict(xtr,ytr,ctr,np.zeros((2,1)),np.array([0.,1.]),100.)
        np.testing.assert_allclose(pred,[3.,6.],atol=1e-10)

    def test_no_test_target_leakage_across_folds(self):
        rng=np.random.default_rng(28)
        rows=[]
        for p in range(1,11):
            for t in range(1,7):
                c=t%2
                x=rng.normal()
                rows.append(dict(pair=p,trial=t,condition=c,rating_mean=4.+.4*c+.3*x,
                                 alpha_inter_AB_mean=x))
        df=pd.DataFrame(rows)
        args=dict(outer_splits=5,inner_splits=3,alphas=(1.,10.),bootstrap_draws=100,verbose=False)
        p1,_,_,_=evaluate(df,{'x':['alpha_inter_AB_mean']},**args)
        test_fold=int(p1.loc[p1.pair==1,'fold'].iloc[0])
        modified=df.copy()
        modified.loc[p1.fold==test_fold,'rating_mean']=6.0
        p2,_,_,_=evaluate(modified,{'x':['alpha_inter_AB_mean']},**args)
        mask=p1.fold==test_fold
        np.testing.assert_allclose(p1.loc[mask,'pred_condition_plus_x'],
                                   p2.loc[mask,'pred_condition_plus_x'])

    def test_bootstrap_agrees_with_pair_mean(self):
        y=np.array([2.,4.,3.,5.]); pred=np.array([2.,4.,4.,4.]); ref=np.array([3.,3.,3.,5.]); groups=np.array([1,1,2,2])
        stats,pairs,diffs=pair_bootstrap_mae_delta(y,pred,ref,groups,n_boot=200,seed=1)
        self.assertAlmostEqual(stats['pair_avg_MAE_delta_vs_condition'],0.)
        np.testing.assert_allclose(diffs,[-1.,1.])
        self.assertEqual(stats['n_pairs_better_than_condition'],1)

if __name__=='__main__': unittest.main()
