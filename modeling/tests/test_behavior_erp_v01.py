import sys
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
import mne

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import behavior_erp_v01 as b

class AuditoryEventTests(unittest.TestCase):
    def setUp(self):
        self.times=[.1,.2,.3,.4,.5]+[.8+i*.18 for i in range(10)]
        self.events=pd.DataFrame([{'onset':t,'code':'S128'} for t in self.times]+
                                 [{'onset':.82+i*.18,'code':'S4'} for i in range(10)]).sort_values('onset').reset_index(drop=True)
        self.tr=pd.Series(dict(trial=1,part_A=0,part_B=1,event_S105_s=0.,
                    performance_start_s=.5,performance_end_s=3.5))
    def test_melody_side_changes_source_marker(self):
        notes=b.pick_salient_notes(self.tr,self.events,10.)
        self.assertEqual(len(notes),10)
        np.testing.assert_allclose(notes,self.times[5:])
        swapped=self.tr.copy()
        swapped['part_A']=1;swapped['part_B']=0
        other=b.pick_salient_notes(swapped,self.events,10.)
        self.assertEqual(len(other),10)
        self.assertAlmostEqual(other[0],.82)
        self.assertFalse(np.array_equal(notes,other))
    def test_marker_validation(self):
        bad=self.events.loc[~((self.events.code=='S128')&(self.events.onset==.5))].copy()
        with self.assertRaisesRegex(ValueError,'fifth S128'):
            b.pick_salient_notes(self.tr,bad,10.)
    def test_event_normalization(self):
        self.assertEqual(b.event_code('Stimulus/S 128'),'S128')
        self.assertEqual(b.event_code('S  4'),'S4')

class ERPTests(unittest.TestCase):
    def test_n1_p2_baseline_and_artifact(self):
        fs=250;npre=25;npost=50
        x=np.ones((8,2,2,npre+npost))*7
        x[...,npre+19:npre+29]=-3 # 76..112ms => N1 -10uv relative baseline
        x[...,npre+31:npre+46]=13 # 128..180ms => P2 +6uv relative baseline
        feats,nk,nall=b.make_erp_features(x,fs)
        self.assertEqual(nk,8)
        self.assertAlmostEqual(feats['erp_A_Fz_N1_uv'],-10)
        self.assertAlmostEqual(feats['erp_B_FCz_P2_uv'],6)
        self.assertAlmostEqual(feats['erp_B_Fz_P2minusN1_uv'],16)
        x[0,0,1,30]=250
        feats,nk,nall=b.make_erp_features(x,fs)
        self.assertEqual(nk,7)
        self.assertEqual(nall,8)
    def test_missing_erp_keeps_trial(self):
        x=np.zeros((5,2,2,75))
        vals,kept,total=b.make_erp_features(x,250)
        self.assertEqual(kept,5)
        self.assertEqual(len(vals),12)
        self.assertTrue(all(np.isnan(v) for v in vals.values()))

class PredictionTests(unittest.TestCase):
    def fixture(self,n_pairs=10):
        rng=np.random.default_rng(12)
        rows=[]
        for pair in range(1,n_pairs+1):
            for tr in range(1,5):
                c=(tr-1)%2
                rows.append(dict(pair=pair,trial=tr,condition=c,
                    rating_mean=np.clip(4+c*.6+rng.normal(0,.7),1,7),
                    mean_synchronization_performance=.1+.02*pair+.04*tr,
                    erp_A_Fz_N1_uv=rng.normal(),
                    erp_A_FCz_P2_uv=rng.normal(),
                    n_salient_notes=10,n_erp_epochs_good=10,n_erp_epochs_attempted=10))
        return pd.DataFrame(rows)
    def test_holdout_cv_creates_complete_trial_predictions(self):
        frame=self.fixture(10)
        groups={'behavior':['mean_synchronization_performance'],
                'erp':['erp_A_Fz_N1_uv','erp_A_FCz_P2_uv'],
                'behavior_erp':['mean_synchronization_performance','erp_A_Fz_N1_uv','erp_A_FCz_P2_uv']}
        with tempfile.TemporaryDirectory() as tmp:
            summary,oof=b.run_cv(frame,groups,Path(tmp),outer=5,inner=3,
                    alphas=(1.,100.),gammas=(0.,1.))
            self.assertEqual(len(oof),40)
            self.assertEqual(len(summary),4)
            self.assertTrue(np.isfinite(oof.filter(regex='^condition_').to_numpy()).all())
            self.assertEqual(oof.groupby('pair').fold.nunique().max(),1)
            self.assertTrue((Path(tmp)/'oof_predictions.csv').is_file())
    def test_train_only_baseline(self):
        y=np.array([1.,7.,5.,5.]);c=np.array([0,0,1,1]);te=np.array([0,1])
        np.testing.assert_allclose(b.condition_pred(y,c,te),[4,5])
        pred1=b.fit_predict(np.array([[0.],[1.],[2.],[3.]]),y,c,np.array([[1.]]),np.array([0]),1.)[0]
        self.assertAlmostEqual(pred1[0],4)

class InputIntegrationTests(unittest.TestCase):
    def test_pair_metadata_event_raw_fif_to_feature_file(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);pair=1
            pre=root/'outputs/preprocessing/sub-01';pre.mkdir(parents=True)
            raw_dir=root/'dataset/sub-01/eeg';raw_dir.mkdir(parents=True)
            fs=250;n=int((40*5+3)*fs)
            starts=np.arange(40,dtype=float)*5+1.
            rows=[];ev=[]
            for i,t0 in enumerate(starts):
                trial=i+1
                rows.append(dict(trial=trial,event_S105_s=t0,
                    performance_start_s=t0+.5,performance_end_s=t0+3.5,
                    part_A=int(i%2),part_B=int((i+1)%2),
                    rating_A=4.,rating_B=5.,condition=i%2,
                    MeanSynchronizationPerformance=.15+.002*i))
                ev.append(dict(onset=t0,trial_type='S105'))
                for j in range(5):
                    ev.append(dict(onset=t0+.1+.1*j,trial_type='S128'))
                for j in range(10):
                    ev.append(dict(onset=t0+.8+.18*j,trial_type='S128'))
                    ev.append(dict(onset=t0+.82+.18*j,trial_type='S4'))
            pd.DataFrame(rows).to_csv(pre/'trial_metadata.csv',index=False)
            pd.DataFrame(ev).to_csv(raw_dir/'sub-01_task-jointaction_events.tsv',sep='\t',index=False)
            for side in ('A','B'):
                mat=np.zeros((2,n))
                # Add clear impulse ERP peaks at both note streams
                for t0 in starts:
                    for j in range(10):
                        for onset in [t0+.8+.18*j,t0+.82+.18*j]:
                            st=round((onset+.095)*fs)
                            mat[0,st-1:st+2]-=5e-6
                            st=round((onset+.15)*fs)
                            mat[1,st-2:st+3]+=5e-6
                info=mne.create_info([side+'_Fz',side+'_FCz'],fs,'eeg')
                raw=mne.io.RawArray(mat,info,verbose='ERROR')
                raw.save(pre/f'{side}_clean_raw.fif',overwrite=True,verbose='ERROR')
            b.extract_pair(root,1)
            p=root/b.OUT/'sub-01/features.csv'
            frame=pd.read_csv(p)
            self.assertEqual(len(frame),40)
            self.assertEqual(set(frame.n_salient_notes),{10})
            self.assertTrue(frame.n_erp_epochs_good.ge(6).all())
            self.assertTrue(frame['mean_synchronization_performance'].notna().all())
            self.assertTrue(frame.filter(regex='^erp_').notna().all().all())
            b.extract_pair(root,1)

if __name__=='__main__':
    unittest.main()
