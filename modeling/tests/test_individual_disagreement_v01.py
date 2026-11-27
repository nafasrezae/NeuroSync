"""Run with: python -m unittest discover -s modeling/tests -p 'test_individual_disagreement_v01.py' -v"""
from __future__ import annotations
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[1] / 'individual_disagreement_v01.py'
spec = importlib.util.spec_from_file_location('individual_disagreement_v01', SRC)
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


def make_data(n_pairs=10,n_trials=4,canonical=False):
    rows=[]
    pairs=([p for p in range(1,33) if p not in (2,5)] if canonical else list(range(1,n_pairs+1)))
    for i,p in enumerate(pairs):
        n=(39 if p in (8,17) else 40) if canonical else n_trials
        trial_ids = ([t for t in range(1,41) if t != (11 if p==8 else 31 if p==17 else -1)]
                     if canonical else range(1,n+1))
        for t in trial_ids:
            a=float(1+(t+i)%7)
            b=float(1+(t+2*i+2)%7)
            pred_base=4.0
            # Perfect A/B model tests sign orientation and difference decoding.
            row=dict(pair=p,trial=t,fold=(i//6+1 if canonical else i%5+1),
                     rating_A=a,rating_B=b,rating_mean=(a+b)/2,
                     condition_only_A=pred_base,condition_only_B=pred_base,
                     condition_behavior_A=pred_base,condition_behavior_B=pred_base,
                     condition_self_A=a,condition_self_B=b,
                     behavior_self_A=a,behavior_self_B=b,
                     behavior_self_partner_A=(a+b)/2,behavior_self_partner_B=(a+b)/2)
            for m in ('condition_only','condition_behavior','condition_self','behavior_self','behavior_self_partner'):
                row[f'{m}_mean']=(row[f'{m}_A']+row[f'{m}_B'])/2
                row[f'{m}_difference_A_minus_B']=row[f'{m}_A']-row[f'{m}_B']
            rows.append(row)
    return pd.DataFrame(rows)


class DisagreementTests(unittest.TestCase):
    def test_correct_model_discovery(self):
        m=analysis.discover_models(make_data())
        self.assertIn('condition_only',m)
        self.assertIn('behavior_self',m)
        self.assertNotIn('rating',m)

    def test_30pair_1198trials_canonical_and_pair_safe(self):
        data=make_data(canonical=True)
        self.assertEqual(len(data),1198)
        self.assertEqual(data.pair.nunique(),30)
        self.assertEqual(data.fold.nunique(),5)
        self.assertEqual(len(analysis.validate(data)),5)
        data.loc[data.pair.eq(8),'fold']=5 # pair 8 formerly fold 2
        # This deliberately changes fold from its original fixed allocation,
        # but still shares a fold for all 39 trials. The six-pairs/fold guard catches it.
        with self.assertRaisesRegex(ValueError,'six held-out pairs'):
            analysis.validate(data)

    def test_missing_or_duplicate_data_fail(self):
        with self.assertRaisesRegex(ValueError,'Duplicate'):
            analysis.validate(pd.concat([make_data(),make_data().head(1)],ignore_index=True),canonical=False)
        bad=make_data()
        bad.loc[0,'rating_mean']+=.5
        with self.assertRaisesRegex(ValueError,'Joint mean'):
            analysis.validate(bad,canonical=False)

    def test_swapped_prediction_orientation_is_detected(self):
        bad=make_data()
        bad.loc[0,'behavior_self_A'],bad.loc[0,'behavior_self_B'] = (
            bad.loc[0,'behavior_self_B'],bad.loc[0,'behavior_self_A'])
        with self.assertRaisesRegex(ValueError,'orientation'):
            analysis.validate(bad,canonical=False)

    def test_perfect_predicted_difference_beats_zero(self):
        data=make_data()
        result=analysis.evaluate(data,draws=300)
        tab=result['difference_summary'].set_index('model')
        self.assertAlmostEqual(tab.loc['behavior_self','MAE'],0)
        self.assertGreater(tab.loc['zero_difference_baseline','MAE'],0)
        self.assertLess(tab.loc['behavior_self','delta_pair_avg_MAE_vs_zero'],0)
        self.assertAlmostEqual(tab.loc['behavior_self','sd_pred'],tab.loc['behavior_self','sd_true'])
        self.assertGreater(tab.loc['behavior_self','n_pairs_better_than_zero'],0)

    def test_equal_predictions_fail_difference_even_if_good_mean(self):
        df=make_data()
        result=analysis.evaluate(df,draws=300)
        tab=result['difference_summary'].set_index('model')
        self.assertEqual(tab.loc['condition_behavior','MAE'],tab.loc['zero_difference_baseline','MAE'])
        self.assertEqual(tab.loc['behavior_self_partner','MAE'],tab.loc['zero_difference_baseline','MAE'])
        self.assertEqual(tab.loc['condition_behavior','sd_pred'],0)
        self.assertTrue(np.isnan(tab.loc['condition_behavior','pearson_r']))

    def test_decomposition_exact_identity(self):
        result=analysis.evaluate(make_data(),draws=300)
        tbl=result['individual_error_decomposition']
        self.assertTrue(np.allclose(tbl.person_pooled_MSE,
                                    tbl.mean_component_MSE+tbl.disagreement_component_MSE))
        self.assertAlmostEqual(float(tbl.set_index('model').loc['behavior_self','person_pooled_MSE']),0)

    def test_diff_metrics_do_not_select_model_or_refit(self):
        data=make_data()
        result=analysis.evaluate(data,draws=300)
        self.assertEqual(len(result['difference_by_fold'].fold.unique()),5)
        self.assertEqual(len(result['agreement_by_pair']),10)
        self.assertEqual(len(result['trial_differences']),40)
        self.assertAlmostEqual(float(result['difference_summary'].set_index('model').loc['behavior_self','pearson_r']),1)
        self.assertTrue((result['paired_difference_comparisons'].CI95_high >=
                         result['paired_difference_comparisons'].CI95_low).all())

    def test_report_writes_all_expected_files(self):
        data=make_data()
        result=analysis.evaluate(data,draws=300)
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp)/'individual_disagreement_v01'
            analysis.save_results(result,out,'synthetic.csv',analysis.discover_models(data),draws=300,smoke_only=True)
            for fname in ('REPORT.md','run_info.json','agreement_overall.json',
                          'agreement_by_pair.csv','difference_summary.csv',
                          'difference_by_fold.csv','difference_by_pair.csv',
                          'trial_differences.csv','paired_difference_comparisons.csv',
                          'individual_error_decomposition.csv'):
                self.assertTrue((out/fname).exists(),fname)
            self.assertFalse(json.loads((out/'run_info.json').read_text())['trained_new_model'])


if __name__ == '__main__':
    unittest.main()
