import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import mne
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pseudo_dyad_v01 import (PairMeta,matched_donor_window,generate_donor_plan,
                             equal_trial_pair_mean,paired_bootstrap,evaluate)

NAMES=['F7','F3','Fz','F4','F8','FC5','FC1','FC2','FC6','T7','C3','Cz','C4',
       'T8','CP5','CP1','CP2','CP6','P7','P3','Pz','P4','P8','O1','FCz','O2','CPz']

class PseudoDyadTests(unittest.TestCase):
    def test_trial_pair_weighting(self):
        a=np.array([.1,.1,.1,.9]);t=np.array([1,1,1,2])
        self.assertAlmostEqual(equal_trial_pair_mean(a,t),.5)

    def test_donor_cross_pair_and_ordinal(self):
        def meta(pair,ordinals):
            w=pd.DataFrame([dict(trial=1,tone_sequence=2,position=1,candidate_window=k) for k in ordinals])
            return PairMeta(pair,w,[],250.,1000,{}, {},{(2,1):np.arange(len(w))},np.zeros(len(w),dtype=int))
        metas={1:meta(1,[1,4]),3:meta(3,[2,4]),4:meta(4,[1,3])}
        donor_p,donor_ix,mismatch=generate_donor_plan(metas[1],metas,np.random.default_rng(1))
        self.assertTrue(np.all(donor_p!=1))
        self.assertEqual(len(donor_ix),2)
        self.assertTrue(all(matched_donor_window(metas[1].rows.iloc[k],metas[int(donor_p[k])])[0]==donor_ix[k] for k in range(2)))
        self.assertLessEqual(mismatch,2)
        mean,lo,hi=paired_bootstrap(np.array([.2,.3,-.1]),200,42)
        self.assertAlmostEqual(mean,(.2+.3-.1)/3)
        self.assertTrue(lo<=mean<=hi)

    def test_end_to_end_synthetic_real_reproduced(self):
        from scipy.signal import butter,sosfiltfilt,hilbert
        tmp=tempfile.TemporaryDirectory()
        try:
            root=Path(tmp.name)
            (root/'connectivity').mkdir()
            (root/'connectivity/config.json').write_text(json.dumps({'bands_hz':{'alpha':[8,13]},'phase_decimation':2,'iir_order':4}))
            fs=250.;n=2500;t=np.arange(n)/fs
            rng=np.random.default_rng(9)
            for pair in (1,3,4):
                pre=root/f'outputs/preprocessing/sub-{pair:02d}'
                graph=root/f'outputs/connectivity/sub-{pair:02d}'
                pre.mkdir(parents=True);graph.mkdir(parents=True)
                ch=[f'A_{s}' for s in NAMES]+[f'B_{s}' for s in NAMES]
                data=(2e-6*rng.standard_normal((54,n))+4e-6*np.sin(2*np.pi*10*t)[None,:]).astype(np.float32)
                for person,x in [('A',data[:27]),('B',data[27:])]:
                    raw=mne.io.RawArray(x,mne.create_info([f'{person}_{s}' for s in NAMES],fs,'eeg'),verbose='ERROR')
                    raw.save(pre/f'{person}_clean_raw.fif',overwrite=True,verbose='ERROR')
                pd.DataFrame([dict(trial=1,data_index=0,kept=True,candidate_window=1,tone_sequence=2,start_s=2.,end_s=6.)]).to_csv(pre/'window_metadata.csv',index=False)
                sos=butter(4,[8.,13.],btype='bandpass',fs=fs,output='sos')
                z=hilbert(sosfiltfilt(sos,data,axis=-1),axis=-1)
                u=z/(np.maximum(np.abs(z),1e-14))
                segment=u[:,500:1500:2]
                matrix=np.abs(segment@segment.conj().T/segment.shape[-1]);np.fill_diagonal(matrix,0)
                np.savez_compressed(graph/'window_plv.npz',plv=matrix[None,None].astype(np.float32),
                    trial=np.array([1]),start_s=np.array([2.]),data_index=np.array([0]),
                    band_names=np.array(['alpha']),channel_names=np.array(ch),sampling_rate_hz=np.array(fs))
            table=evaluate(root,[1,3,4],[1],['alpha'],5,42,100)
            self.assertEqual(int(table.iloc[0].n_anchor_pairs),1)
            self.assertTrue(np.isfinite(float(table.iloc[0].actual_minus_pseudodyad)))
            self.assertTrue((root/'outputs/modeling/feature_validation_v01/pseudo_dyads/01_summary.csv').exists())
        finally:tmp.cleanup()

if __name__=='__main__':unittest.main()
