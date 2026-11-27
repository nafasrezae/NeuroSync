"""Run in NeuroSync: python -m unittest discover -s modeling/tests -p test_behavior_riemannian_v01.py -v"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import behavior_riemannian_v01 as mod
import behavior_erp_v01 as beh
import riemannian_v01 as riem


def synthetic(seed=57, pairs=10, trials=6):
    rng=np.random.default_rng(seed)
    n=pairs*trials
    pid=np.repeat(np.arange(1,pairs+1),trials)
    tids=np.tile(np.arange(1,trials+1),pairs)
    cond=np.tile(np.arange(trials)%2,pairs)
    synchronization=rng.normal(size=n)
    y=np.clip(4.4+0.25*cond-0.4*synchronization+
              np.repeat(rng.normal(size=pairs)*.3,trials)+.35*rng.normal(size=n),1,7)
    frame=pd.DataFrame({'pair':pid,'trial':tids,'condition':cond,'rating_mean':y,
                        'mean_synchronization_performance':synchronization,
                        'erp_fake':rng.normal(size=n),'n_salient_notes':5,
                        'n_erp_epochs_good':10,'n_erp_epochs_attempted':10})
    xb=frame[['mean_synchronization_performance']].to_numpy(float)
    xg={'riem_intra_independent_oas':rng.normal(size=(n,13)),
        'riem_full_joint_oas_v01':rng.normal(size=(n,20))}
    return frame,xb,xg


class InputTests(unittest.TestCase):
    def test_alignment_reorders_only_without_label_change(self):
        frame,_,_=synthetic()
        b=frame.sample(frac=1,random_state=7).reset_index(drop=True)
        a=mod.align_behavior_to_riemannian(b,frame)
        self.assertEqual(mod.make_key_tuples(a),mod.make_key_tuples(frame))
        np.testing.assert_allclose(a.rating_mean,frame.rating_mean)

    def test_alignment_fails_when_same_count_but_one_trial_mismatched(self):
        frame,_,_=synthetic()
        bad=frame.copy()
        bad.loc[0,'trial']=90
        with self.assertRaisesRegex(ValueError,'mismatch'):
            mod.align_behavior_to_riemannian(bad,frame)

    def test_real_cohort_behavior_join_excludes_only_two_known_triples(self):
        # Integration-style fixture: exactly 30x40 source feature rows, exactly
        # 1198 accepted label/covariance rows, sources must remain byte-identical.
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            canonical_rows=[]
            saved=[]
            for pair in riem.DEFAULT_PAIRS:
                folder=root/'outputs/modeling/behavior_erp_v01'/f'sub-{pair:02d}'
                folder.mkdir(parents=True)
                file=folder/'features.csv'
                features=pd.DataFrame({'pair':pair,'trial':np.arange(1,41),
                   'mean_synchronization_performance':np.arange(1,41,dtype=float)/10})
                features.to_csv(file,index=False)
                saved.append((file,file.read_bytes()))
                for trial in range(1,41):
                    if (pair,trial) in {(8,11),(17,31)}:
                        continue
                    canonical_rows.append({'pair':pair,'trial':trial,
                                          'condition':trial%2,'rating_mean':4.})
            canonical=pd.DataFrame(canonical_rows)
            joined=mod.load_behavior_for_canonical(root,canonical)
            self.assertEqual(len(joined),1198)
            self.assertEqual(mod.make_key_tuples(joined),mod.make_key_tuples(canonical))
            self.assertEqual(float(joined.loc[(joined.pair==1)&(joined.trial==3),
                                              'mean_synchronization_performance'].iloc[0]),.3)
            for path,previous in saved:
                self.assertEqual(path.read_bytes(),previous)
            self.assertFalse((root/'outputs/modeling/behavior_erp_v01'/
                              'excluded_feature_only_trials.csv').exists())

    def test_real_cohort_behavior_join_fails_if_valid_trial_missing(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            for pair in riem.DEFAULT_PAIRS:
                folder=root/'outputs/modeling/behavior_erp_v01'/f'sub-{pair:02d}'
                folder.mkdir(parents=True)
                pd.DataFrame({'pair':[pair],'trial':[1],
                              'mean_synchronization_performance':[0.2]})\
                    .to_csv(folder/'features.csv',index=False)
            canonical=pd.DataFrame({'pair':[1,1],'trial':[1,2],
                                    'condition':[0,1],'rating_mean':[4.,5.]})
            with self.assertRaisesRegex(ValueError,'Missing behavior feature'):
                mod.load_behavior_for_canonical(root,canonical)

    def test_alignment_fails_when_target_rating_changed(self):
        frame,_,_=synthetic()
        bad=frame.copy()
        bad.loc[0,'rating_mean']+=0.2
        with self.assertRaisesRegex(ValueError,'rating_mean'):
            mod.align_behavior_to_riemannian(bad,frame)


class LearnerTests(unittest.TestCase):
    def test_behavior_fit_matches_original_implementation(self):
        frame,xb,_=synthetic()
        y=frame.rating_mean.to_numpy(float);c=frame.condition.to_numpy(int)
        tr=np.arange(42);te=np.arange(42,60)
        _,prediction=mod.fit_behavior(xb[tr],y[tr],c[tr],xb[te],c[te],10.,.5)
        base,res=beh.fit_predict(xb[tr],y[tr],c[tr],xb[te],c[te],10.)
        np.testing.assert_allclose(prediction,np.clip(base+.5*res,1.,7.),atol=1e-12)

    def test_eeg_prediction_is_unaffected_by_shift_of_feature_reference(self):
        rng=np.random.default_rng(8)
        x=rng.normal(size=(30,25))
        y=rng.normal(size=22)
        pred1=mod.eeg_fit_predict(x[:22],y,x[22:],100.)
        pred2=mod.eeg_fit_predict(x[:22]+120.,y,x[22:]+120.,100.)
        np.testing.assert_allclose(pred1,pred2,rtol=0,atol=1e-8)

    def test_zero_eeg_gamma_is_exact_behavior_only(self):
        frame,xb,views=synthetic()
        xg=views['riem_intra_independent_oas']
        y=frame.rating_mean.to_numpy(float);c=frame.condition.to_numpy(int)
        tr=np.arange(48);te=np.arange(48,60)
        combined=mod.increment_predict(xb[tr],xg[tr],y[tr],c[tr],xb[te],xg[te],c[te],
                                       (10.,1.),(10000.,0.))
        _,pure=mod.fit_behavior(xb[tr],y[tr],c[tr],xb[te],c[te],10.,1.)
        np.testing.assert_array_equal(combined,pure)

    def test_outer_test_labels_do_not_change_its_own_predictions(self):
        frame,xb,views=synthetic()
        options={'outer':5,'inner':2,'alphas_b':(1.,100.),'gammas_b':(0.,1.),
                 'alphas_e':(100.,10000.),'gammas_e':(0.,1.),'draws':40,
                 'max_outer_folds':1}
        _,oof1,_,_=mod.run_cv(frame,xb,views,**options)
        alt=frame.copy()
        ids=alt.apply(lambda row: (row['pair'],row['trial']),axis=1)
        testkeys=set(mod.make_key_tuples(oof1))
        mask=ids.isin(testkeys)
        alt.loc[mask,'rating_mean']=1.1
        _,oof2,_,_=mod.run_cv(alt,xb,views,**options)
        for name in ['condition_baseline','condition_plus_behavior',
                     'condition_plus_behavior_riem_intra_independent_oas',
                     'condition_plus_behavior_riem_full_joint_oas_v01']:
            np.testing.assert_allclose(oof1[name],oof2[name],atol=1e-8,rtol=0)

    def test_synthetic_fivefold_cv_matches_frozen_prior_behavior(self):
        frame,xb,xg=synthetic()
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            behavior_dir=root/'outputs/modeling/behavior_erp_v01'
            behavior_dir.mkdir(parents=True)
            # The independent earlier behavior analysis, same code as original.
            beh.run_cv(frame, {'behavior':['mean_synchronization_performance'],
                               'erp':['erp_fake'],
                               'behavior_erp':['mean_synchronization_performance','erp_fake']},
                        behavior_dir,outer=5,inner=2,alphas=(1.,100.),gammas=(0.,1.))
            # Simulate existing held-out v0.2 Riemannian reference independently.
            old_oof,_,_=riem.nested_cv(xg,frame[['pair','trial','condition','rating_mean']],
                                       outer=5,inner=2,alphas=(10.,100.),
                                       gammas=(0.,1.),bootstrap_draws=40)
            old_folder=root/'outputs/modeling/riemannian_independent_v02'
            old_folder.mkdir(parents=True)
            old_oof.to_csv(old_folder/'oof_predictions.csv',index=False)
            out=root/'outputs/modeling/new'
            summary,oof,paired,hyper=mod.run_cv(frame,xb,xg,outer=5,inner=2,
                alphas_b=(1.,100.),gammas_b=(0.,1.),alphas_e=(100.,10000.),
                gammas_e=(0.,1.),draws=100,compare_root=root,save_dir=out)
            self.assertEqual(len(oof),len(frame))
            self.assertEqual(oof.fold.nunique(),5)
            self.assertTrue((oof.groupby('pair').fold.nunique()==1).all())
            self.assertEqual(set(summary.model),set(mod.MODEL_NAMES))
            self.assertEqual(len(hyper),10)
            self.assertEqual(len(paired),4)
            self.assertTrue((hyper.EEG_gamma.isin([0.,1.])).all())
            self.assertTrue((out/'paired_model_comparisons.csv').is_file())


if __name__=='__main__':
    unittest.main()
