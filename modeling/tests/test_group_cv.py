import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baseline_check import feature_sets, nested_group_cv, train_mean_by_condition

class BaselineDiagnosticsTests(unittest.TestCase):
    def test_feature_separation(self):
        cols=[f'{b}_{name}' for b in ('delta','theta','alpha','beta','low_gamma')
              for name in ('intra_A_mean','intra_B_mean','inter_AB_mean','inter_minus_intra','inter_F_F_mean')]
        s=feature_sets(cols)
        self.assertEqual(len(s['compact_15']),15)
        self.assertEqual(len(s['inter_5']),5)
        self.assertFalse(any('inter_minus_intra' in c for c in s['inter_only']))
        self.assertFalse(any('inter_AB' in c for c in s['intra_only']))
    def test_conditional_train_mean_uses_only_train(self):
        a=train_mean_by_condition(np.array([1.,3.,5.,7.]),np.array([0.,0.,1.,1.]),np.array([1.,0.]))
        np.testing.assert_allclose(a,[6.,2.])
    def test_grouped_oof_synthetic(self):
        rng=np.random.default_rng(40)
        n_pairs=10; n_per=8
        rows=[]
        for pair in range(1,n_pairs+1):
            for trial in range(1,n_per+1):
                condition=float(trial%2)
                z=rng.normal()
                rows.append({'pair':pair,'trial':trial,'condition':condition,
                             'rating_mean':float(np.clip(4+z*0.4+rng.normal(0,.25),1,7)),
                             'alpha_inter_AB_mean':z,
                             'alpha_intra_A_mean':rng.normal()})
        d=pd.DataFrame(rows)
        predictions,summary,alphas,folds=nested_group_cv(d,{'inter_1':['alpha_inter_AB_mean']},5,3)
        self.assertEqual(len(predictions),80)
        self.assertTrue(np.isfinite(predictions.filter(like='pred_').to_numpy()).all())
        self.assertEqual(len(folds),80)
        self.assertTrue((folds.groupby('pair').fold.nunique()==1).all())
        self.assertEqual(len(alphas),5)
        self.assertEqual(len(summary),3)
        a=summary.set_index('model').loc['inter_1','MAE']
        b=summary.set_index('model').loc['mean_baseline','MAE']
        self.assertLess(a,b)

if __name__=='__main__': unittest.main()
