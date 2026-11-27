import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neurosync_connectivity.metrics import (continuous_analytic, plv_adjacency,
     greedy_nonoverlap_indices, multitaper_band_wpli)
from neurosync_connectivity.features import node_strengths, graph_features

class ConnectivityMathTests(unittest.TestCase):
    def test_phase_lagged_sinusoids_plv(self):
        fs = 250
        t = np.arange(0, 12, 1/fs)
        x = np.array([np.sin(2*np.pi*10*t), np.sin(2*np.pi*10*t+0.8)], dtype=np.float32)
        z = continuous_analytic(x, fs, (8,13))
        graph = plv_adjacency(z[:, fs*3:fs*7])
        self.assertEqual(graph.shape, (2,2))
        self.assertAlmostEqual(float(graph[0,0]), 0.)
        self.assertAlmostEqual(float(graph[1,0]), float(graph[0,1]), places=6)
        self.assertGreater(float(graph[0,1]), 0.95)

    def test_plv_coherent_zero_lag_caution(self):
        fs = 250
        t = np.arange(0, 8, 1/fs)
        x = np.array([np.sin(2*np.pi*10*t)]*2, dtype=np.float32)
        z = continuous_analytic(x, fs, (8,13))
        g = plv_adjacency(z[:, fs:fs*5])
        self.assertGreater(float(g[0,1]), .99)

    def test_wpli_identical_signals_zero_imaginary(self):
        rng = np.random.default_rng(21)
        x = rng.standard_normal((3,4,1000)).astype(np.float32)
        x[:,1] = x[:,0]
        w, dw, obs = multitaper_band_wpli(x,250,[(8,13)], min_windows=2)
        self.assertEqual(w.shape, (1,4,4))
        self.assertEqual(obs, 12)
        self.assertAlmostEqual(float(w[0,0,1]), 0., places=6)
        self.assertAlmostEqual(float(dw[0,0,1]), 0., places=6)
        self.assertTrue(np.allclose(w, w.transpose(0,2,1)))
        self.assertTrue(np.all(np.diag(w[0]) == 0))

    def test_wpli_missing_when_too_few_nonoverlap(self):
        x = np.zeros((1,4,1000), dtype=np.float32)
        w, dw, obs = multitaper_band_wpli(x, 250,[(8,13)], min_windows=2)
        self.assertTrue(np.isnan(w).all())
        self.assertTrue(np.isnan(dw).all())
        self.assertEqual(obs,4)

    def test_nonoverlap(self):
        self.assertEqual(greedy_nonoverlap_indices([2,4,6,8,10],4), [0,2,4])

    def test_feature_separation(self):
        names = ['F7','P3']
        g = np.zeros((4,4))
        g[0,1]=g[1,0]=.8
        g[2,3]=g[3,2]=.6
        g[:2,2:]=.4
        g[2:,:2]=.4
        node = node_strengths(g,2)
        self.assertTrue(np.allclose(node[:,1], .4))
        self.assertAlmostEqual(float(node[0,0]), .8, places=6)
        feat = graph_features(g,names,'alpha')
        self.assertAlmostEqual(feat['alpha_intra_A_mean'], .8, places=6)
        self.assertAlmostEqual(feat['alpha_intra_B_mean'], .6, places=6)
        self.assertAlmostEqual(feat['alpha_inter_AB_mean'], .4, places=6)

if __name__ == '__main__':
    unittest.main()
