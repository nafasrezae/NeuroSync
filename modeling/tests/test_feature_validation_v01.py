import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from feature_validation_v01 import (BANDS,bandpowers_window,summarize_dynamic,
  condition_predict,fit_residual_predict,nested_pair_cv,descriptive_within_pair_condition)

NAMES=['F7','F3','Fz','F4','F8','FC5','FC1','FC2','FC6','T7','C3','Cz','C4',
       'T8','CP5','CP1','CP2','CP6','P7','P3','Pz','P4','P8','O1','FCz','O2','CPz']

class FeatureValidationTests(unittest.TestCase):
    def test_alpha_power_larger_than_beta(self):
        rng=np.random.default_rng(1)
        fs=250.;t=np.arange(1000)/fs
        x=np.ones((2,2,27,1),np.float32)*((5e-6*np.sin(2*np.pi*10*t))[None,None,None,:])
        x=x+1e-7*rng.standard_normal(x.shape)
        f=bandpowers_window(x,fs,NAMES)
        self.assertEqual(len(f),2)
        self.assertGreater(f.loc[0,'psd_alpha_log_abs_all_ABmean'],f.loc[0,'psd_beta_log_abs_all_ABmean']+1.0)
        self.assertEqual(len(f.columns),120)
        self.assertNotIn('rating_mean',f.columns)

    def test_dynamic_features_keep_trial_isolation(self):
        rows=[]
        for trial,values in [(1,[.1,.2,.4]),(2,[.9])]:
            for i,v in enumerate(values):
                r=dict(pair=1,trial=trial,start_s=10*trial+i*2)
                for b in BANDS:
                    for k in ('inter_AB_mean','intra_A_mean','intra_B_mean'):
                        r[f'{b}_{k}']=v
                rows.append(r)
        features=summarize_dynamic(pd.DataFrame(rows))
        self.assertAlmostEqual(features.loc[0,'dyn_alpha_inter_AB_mean_late_minus_early'],.2)
        self.assertTrue(np.isnan(features.loc[1,'dyn_alpha_inter_AB_mean_std']))

    def test_grouped_nested_cv_uses_train_only(self):
        rng=np.random.default_rng(7)
        records=[]
        for pair in range(1,11):
            for trial in range(1,5):
                condition=trial%2
                records.append(dict(pair=pair,trial=trial,condition=condition,
                                    rating_mean=float(np.clip(3.5+condition+.05*pair+rng.normal(0,.1),1,7)),
                                    psd_feature=float(rng.normal())))
        df=pd.DataFrame(records)
        sets={k:['psd_feature'] for k in ('inter_plv5','compact_plv15','psd','dynamic_plv','plv_plus_psd','plv_psd_dynamic','trialphase_plv','psd_plus_trialphase')}
        predictions,summary,_=nested_pair_cv(df,sets,outer_folds=5,inner_folds=3,alphas=(10.,1000.),bootstrap_draws=50)
        self.assertEqual(len(predictions),40)
        self.assertEqual(len(summary),9)
        for f, d in predictions.groupby('fold'):
            self.assertEqual(d.pair.nunique(),2)
        # Reordering trial rows must not change predictions associated with a pair/trial.
        df2=df.sample(frac=1,random_state=2).reset_index(drop=True)
        preds2,_,_=nested_pair_cv(df2,sets,outer_folds=5,inner_folds=3,alphas=(10.,1000.),bootstrap_draws=50)
        m=predictions.merge(preds2,on=['pair','trial'],suffixes=('_1','_2'))
        self.assertTrue(np.allclose(m.condition_baseline_1,m.condition_baseline_2))

    def test_condition_means_have_no_test_target_access(self):
        y=np.array([2,2,5,5]); c=np.array([0,0,1,1])
        p=condition_predict(y,c,np.array([1,0]))
        np.testing.assert_allclose(p,[5,2])
        X=np.array([[.2],[.3],[.5],[.6]])
        a=fit_residual_predict(X,y,c,np.array([[.1],[.2]]),np.array([0,1]),100)
        self.assertTrue(np.isfinite(a).all())

if __name__=='__main__':unittest.main()

class EndToEndFeatureTests(unittest.TestCase):
    def test_feature_tables_and_prediction_pipeline(self):
        import tempfile
        from feature_validation_v01 import load_all
        tmp=tempfile.TemporaryDirectory()
        try:
            root=Path(tmp.name)
            rng=np.random.default_rng(2026)
            trial_features=[];trial_targets=[]
            for pair in range(1,11):
                pre=root/f'outputs/preprocessing/sub-{pair:02d}'
                conn=root/f'outputs/connectivity/sub-{pair:02d}'
                pre.mkdir(parents=True);conn.mkdir(parents=True)
                # Two trials per dyad, two 4-second windows each.
                trial_ids=np.array([1,1,2,2],dtype=np.int16)
                data_index=np.arange(4,dtype=np.int32)
                eeg=(rng.normal(0,1e-6,size=(4,2,27,1000))+
                     2e-6*np.sin(2*np.pi*10*np.arange(1000)/250)[None,None,None,:]).astype(np.float32)
                np.savez_compressed(pre/'aligned_windows.npz',eeg=eeg,sampling_rate_hz=np.array([250.]),
                                     scalp_channel_names=np.array(NAMES))
                pd.DataFrame([dict(pair=pair,trial=int(t),data_index=int(i),kept=True,
                     start_s=float(i*4),end_s=float(i*4+4)) for i,t in enumerate(trial_ids)]).to_csv(pre/'window_metadata.csv',index=False)
                np.savez_compressed(conn/'window_plv.npz',data_index=data_index,trial=trial_ids)
                fw=[]
                for idx,t in enumerate(trial_ids):
                    r=dict(pair=pair,trial=int(t),data_index=idx,start_s=float(idx*4))
                    for b in BANDS:
                        for name in ('inter_AB_mean','intra_A_mean','intra_B_mean'):
                            r[f'{b}_{name}']=.15+.01*t+.002*idx
                    fw.append(r)
                pd.DataFrame(fw).to_csv(conn/'window_features.csv',index=False)
                for t in [1,2]:
                    f=dict(pair=pair,trial=t)
                    for b in BANDS:
                        for name in ('inter_AB_mean','intra_A_mean','intra_B_mean'):
                            f[f'{b}_{name}']=.16+.01*t
                    trial_features.append(f)
                    trial_targets.append(dict(pair=pair,trial=t,condition=t-1,
                        rating_mean=float(np.clip(3.8+.35*t+.06*pair+rng.normal(0,.25),1,7))))
            out=root/'outputs/connectivity';out.mkdir(parents=True,exist_ok=True)
            model_out=root/'outputs/modeling/feature_validation_v01'
            model_out.mkdir(parents=True,exist_ok=True)
            pd.DataFrame([{**{'pair':int(f['pair']),'trial':int(f['trial'])},**{f'trialphase_{b}_{m}':.2 for b in BANDS for m in ('intra_A_mean','intra_B_mean','inter_AB_mean')}} for f in trial_features]).to_csv(model_out/'trial_phase_plv_features_all.csv',index=False)
            pd.DataFrame(trial_features).to_csv(out/'trial_features_all.csv',index=False)
            pd.DataFrame(trial_targets).to_csv(out/'trial_targets_all.csv',index=False)
            df,sets,dynamic=load_all(root,pairs=range(1,11),reuse=False)
            self.assertEqual(len(df),20)
            self.assertEqual(df.pair.nunique(),10)
            self.assertEqual(len(sets['psd']),120)
            self.assertEqual(len(sets['dynamic_plv']),30)
            self.assertEqual(len(sets['trialphase_plv']),15)
            self.assertNotIn('rating_mean',sets['psd']+sets['dynamic_plv'])
            # Verify one finite feature in trial data and label-aligned keys.
            self.assertTrue(np.isfinite(df['psd_alpha_log_abs_all_ABmean']).all())
            oof,summary,_=nested_pair_cv(df,sets,5,3,(100.,10000.),50)
            self.assertEqual(len(oof),20)
            self.assertTrue(np.isfinite(summary.MAE.to_numpy()).all())
        finally:tmp.cleanup()
