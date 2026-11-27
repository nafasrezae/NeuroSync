import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from trial_phase_plv_v01 import pooled_phase_edge_means

class PhasePooledTrialTests(unittest.TestCase):
    def test_opposite_phase_between_windows_cancels_at_trial_level(self):
        # Within each window PLV=1, but over BOTH nonoverlapping windows
        # signed complex phase differences cancel. Taking abs before averaging
        # loses that distinction. This is why trial-phase PLV is added.
        fs=250; t=np.arange(2000)/fs
        u=np.exp(1j*2*np.pi*10*t).astype(np.complex64)
        mat=np.tile(u,(54,1))
        mat[27:,1000:]*=-1
        a,b,ab=pooled_phase_edge_means(mat,[0,1000],1000,2)
        self.assertAlmostEqual(a,1.,places=4)
        self.assertAlmostEqual(b,1.,places=4)
        self.assertLess(ab,1e-4)
        _,_,single=pooled_phase_edge_means(mat,[0],1000,2)
        self.assertAlmostEqual(single,1.,places=4)

if __name__=='__main__': unittest.main()
