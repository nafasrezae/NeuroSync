"""Regression tests for canonical trial alignment in Behavior + ERP v0.1.1."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import behavior_erp_v01 as b


class AlignmentTests(unittest.TestCase):
    def _make_project(self, root, extra=( (8, 11), (17, 31) ), missing=()):
        rows=[]
        for pid,trials in ((8,[10,12]),(17,[30,32])):
            for trial in trials:
                rows.append({'pair':pid,'trial':trial,'condition':trial % 2,
                             'rating_mean':4.5,'rating_A':4.,'rating_B':5.})
        target=pd.DataFrame(rows)
        con=root/'outputs/connectivity'
        con.mkdir(parents=True)
        target.to_csv(con/'trial_targets_all.csv',index=False)
        features=[]
        for row in rows:
            if (row['pair'],row['trial']) not in missing:
                features.append({'pair':row['pair'],'trial':row['trial'],
                                 'mean_synchronization_performance':.15,
                                 'erp_A_Fz_N1_uv':-3.,'erp_B_FCz_P2_uv':4.})
        for pid,trial in extra:
            features.append({'pair':pid,'trial':trial,
                             'mean_synchronization_performance':.15,
                             'erp_A_Fz_N1_uv':-3.,'erp_B_FCz_P2_uv':4.})
        frame=pd.DataFrame(features)
        for pid in (8,17):
            out=root/b.OUT/f'sub-{pid:02d}'
            out.mkdir(parents=True)
            frame[frame.pair.eq(pid)].to_csv(out/'features.csv',index=False)
        return target

    def test_expected_extra_trials_are_excluded_but_source_kept(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            target=self._make_project(root)
            frame,groups=b.load_features_targets(root,pairs=(8,17))
            self.assertEqual(len(frame),len(target))
            self.assertEqual(set(map(tuple,frame[['pair','trial']].to_numpy(int))),
                             set(map(tuple,target[['pair','trial']].to_numpy(int))))
            self.assertIn('erp',groups)
            audit=pd.read_csv(root/b.OUT/'excluded_feature_only_trials.csv')
            self.assertEqual(set(map(tuple,audit[['pair','trial']].to_numpy(int))),
                             {(8,11),(17,31)})
            # Source files still include excluded trials for possible ERP-only analyses.
            self.assertEqual(len(pd.read_csv(root/b.OUT/'sub-08/features.csv')),3)

    def test_missing_approved_trial_is_fatal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            self._make_project(root,extra=(),missing=((8,10),))
            with self.assertRaisesRegex(ValueError,'Missing ERP/behavior features'):
                b.load_features_targets(root,pairs=(8,17))

    def test_unexpected_extra_is_fatal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            self._make_project(root,extra=((8, 13),))
            with self.assertRaisesRegex(ValueError,'Unexpected feature-only trials'):
                b.load_features_targets(root,pairs=(8,17))

    def test_full_synthetic_evaluation_still_runs(self):
        rng=np.random.default_rng(3)
        rows=[]
        for pid in range(1,11):
            for trial in range(1,5):
                rows.append({'pair':pid,'trial':trial,'condition':trial%2,
                             'rating_mean':float(np.clip(4+rng.normal(),1,7)),
                             'mean_synchronization_performance':float(rng.uniform(.1,.3)),
                             'erp_A_Fz_N1_uv':float(rng.normal()),
                             'erp_B_FCz_P2_uv':float(rng.normal()),
                             'n_salient_notes':10,'n_erp_epochs_good':10,
                             'n_erp_epochs_attempted':10})
        frame=pd.DataFrame(rows)
        group={'behavior':['mean_synchronization_performance'],
               'erp':['erp_A_Fz_N1_uv','erp_B_FCz_P2_uv'],
               'behavior_erp':['mean_synchronization_performance','erp_A_Fz_N1_uv','erp_B_FCz_P2_uv']}
        with tempfile.TemporaryDirectory() as tmp:
            table,oof=b.run_cv(frame,group,Path(tmp),outer=5,inner=3,
                               alphas=(10.,100.),gammas=(0.,.5))
            self.assertEqual(len(table),4)
            self.assertEqual(len(oof),40)
            self.assertEqual(oof.pair.nunique(),10)

if __name__=='__main__':
    unittest.main()
