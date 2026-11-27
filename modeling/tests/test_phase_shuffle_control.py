"""Tests for within-dyad tone-matched surrogate planning, independent of EEG data."""
import unittest
from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from phase_shuffle_control import donor_plan, between_brain_plv_mean, _pair_statistic, summarize


class MatchedTrialSurrogateTests(unittest.TestCase):
    def test_match_different_trial_same_tone_and_best_candidate_ordinal(self):
        w = pd.DataFrame([
            {'trial':1,'tone_sequence':3,'candidate_window':1},
            {'trial':1,'tone_sequence':3,'candidate_window':3},
            {'trial':2,'tone_sequence':3,'candidate_window':1},
            {'trial':2,'tone_sequence':3,'candidate_window':4},
            {'trial':3,'tone_sequence':8,'candidate_window':2},
            {'trial':4,'tone_sequence':8,'candidate_window':2},
        ])
        m = donor_plan(w, np.random.default_rng(123))
        self.assertTrue(np.all(w.trial.to_numpy() != w.trial.to_numpy()[m]))
        self.assertTrue(np.all(w.tone_sequence.to_numpy() == w.tone_sequence.to_numpy()[m]))
        self.assertEqual(int(w.iloc[m[0]].candidate_window),1)
        self.assertEqual(int(w.iloc[m[1]].candidate_window),4)

    def test_reject_missing_donor(self):
        w = pd.DataFrame([{'trial':1,'tone_sequence':3,'candidate_window':1},
                          {'trial':2,'tone_sequence':8,'candidate_window':1}])
        with self.assertRaisesRegex(ValueError, 'no retained alternative'):
            donor_plan(w, np.random.default_rng(123))

    def test_plv_values(self):
        fs = 250
        t = np.arange(1000)/fs
        phi = np.exp(1j*2*np.pi*10*t).astype(np.complex64)
        a = np.tile(phi,(27,1))
        self.assertAlmostEqual(between_brain_plv_mean(a,a),1,places=5)
        with self.assertRaises(ValueError):
            between_brain_plv_mean(a,a[:26])

    def test_trial_equal_weight(self):
        # Two window-rich trials must NOT dominate one window-poor trial.
        scores = np.array([.1,.1,.1,.9])
        tids = np.array([1,1,1,2])
        self.assertAlmostEqual(_pair_statistic(scores,tids),.5)

    def test_summary_correct(self):
        rows = [({'pair':1,'band':'alpha','n_trials':2,'actual_inter_plv':.5,
                  'null_inter_plv_mean':.2,'excess_actual_minus_null':.3,'donor_candidate_ordinal_mismatch_fraction':0.0},
                 np.array([.1,.3,.2,.2,.2])),
                ({'pair':2,'band':'alpha','n_trials':2,'actual_inter_plv':.3,
                  'null_inter_plv_mean':.2,'excess_actual_minus_null':.1,'donor_candidate_ordinal_mismatch_fraction':0.0},
                 np.array([.2,.2,.2,.1,.3]))]
        _, g, draws = summarize(rows)
        self.assertAlmostEqual(float(g.iloc[0].actual_minus_null),.2)
        self.assertEqual(int(g.iloc[0].trials),4)
        self.assertEqual(len(draws),10)


if __name__ == '__main__':
    unittest.main()
