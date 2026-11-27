"""NeuroSync Phase 2 safety and integration tests; run with unittest discover."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import individual_riemannian_v01 as m
import riemannian_v01 as v1
import riemannian_independent_v02 as v2


class IndividualTests(unittest.TestCase):
    @staticmethod
    def synth(n_pairs=10, ntrial=4):
        rng = np.random.default_rng(120)
        pair = np.repeat(np.arange(1, n_pairs + 1), ntrial)
        trial = np.tile(np.arange(1, ntrial+1), n_pairs)
        cond = np.tile(np.arange(ntrial)%2, n_pairs)
        signal_a = rng.normal(size=len(pair))
        signal_b = rng.normal(size=len(pair))
        sync = 0.3 + 0.2 * rng.random(len(pair))
        ya = np.clip(3.8 + cond * 0.4 + .4 * signal_a + .1 * rng.normal(size=len(pair)), 1, 7)
        yb = np.clip(3.8 + cond * 0.4 + .4 * signal_b + .1 * rng.normal(size=len(pair)), 1, 7)
        f = pd.DataFrame(dict(pair=pair, trial=trial, condition=cond,
            rating_A=ya, rating_B=yb, rating_mean=(ya+yb)/2,
            mean_synchronization_performance=sync))
        s = np.stack([signal_a,signal_b],axis=1).reshape(-1,1)
        partner = np.stack([signal_b,signal_a],axis=1).reshape(-1,1)
        inter = np.stack([signal_a*signal_b, signal_a*signal_b],axis=1).reshape(-1,1)
        designs = dict(self=s, self_partner=np.column_stack([s,partner]),
                       self_partner_inter=np.column_stack([s,partner,inter]))
        return f, designs

    def test_person_rating_order_and_no_mean_target_used(self):
        f,_ = self.synth()
        y,c,g,xb = m.flatten_person_targets(f)
        self.assertAlmostEqual(y[0], f.rating_A.iloc[0])
        self.assertAlmostEqual(y[1], f.rating_B.iloc[0])
        self.assertEqual(c[0], c[1])
        self.assertEqual(g[0], g[1])
        self.assertEqual(xb[0,0], xb[1,0])
        self.assertTrue(np.array_equal(m.subject_rows(np.array([0,2,4])), [0,1,4,5,8,9]))

    def test_joint_mean_and_disagreement_are_extracted_from_individual_predictions(self):
        f, designs = self.synth()
        s,o,p = m.run_cv(f, {'self':designs['self']}, outer=5,inner=2,
                         alphas_b=(1.,), alphas_e=(1.,), gammas=(0.,1.),
                         draws=50,max_outer_folds=1)
        self.assertTrue(np.allclose(o.rating_mean,(o.rating_A+o.rating_B)/2))
        self.assertTrue(np.allclose(o.condition_self_mean,
                                   (o.condition_self_A+o.condition_self_B)/2))
        self.assertTrue(np.allclose(o.condition_self_difference_A_minus_B,
                                   o.condition_self_A-o.condition_self_B))
        self.assertIn('A', set(s.target))
        self.assertIn('B', set(s.target))
        self.assertIn('difference_A_minus_B', set(s.target))

    def test_gamma_zero_is_exact_baseline(self):
        rng=np.random.default_rng(1)
        xgtr=rng.normal(size=(20,4)); xgte=rng.normal(size=(5,4))
        xbtr=rng.normal(size=(20,1)); xbte=rng.normal(size=(5,1))
        y=rng.uniform(1,7,20); c=np.arange(20)%2; ct=np.arange(5)%2
        pc,pb=m.predict_eeg_both(xgtr,xgte,xbtr,xbte,y,c,ct,
                              (1.,1.), (100.,0.),(100.,0.))
        expc=m.condition_predict(y,c,ct)
        expb=m.fit_behavior(xbtr,y,c,xbte,ct,1.,1.)[1]
        np.testing.assert_array_equal(pc,expc)
        np.testing.assert_array_equal(pb,expb)

    def test_single_person_eeg_feature_is_not_swap_invariant(self):
        c=np.zeros((1,3,2,27,27))
        j=np.zeros((1,3,54,54))
        for b in range(3):
            c[0,b,0]=np.eye(27)*(2+b)
            c[0,b,1]=np.eye(27)*(4+b)
            j[0,b]=np.eye(54)*(3+b)
            j[0,b,:27,27:]=np.eye(27)*0.1
            j[0,b,27:,:27]=np.eye(27)*0.1
        x=m.make_person_views(c,j)
        self.assertEqual(x['self'].shape,(2,1134))
        self.assertEqual(x['self_partner'].shape,(2,2268))
        self.assertEqual(x['self_partner_inter'].shape,(2,4455))
        self.assertGreater(np.linalg.norm(x['self'][0]-x['self'][1]),0.)
        np.testing.assert_allclose(x['self_partner'][0,:1134],x['self_partner'][1,1134:])
        np.testing.assert_allclose(x['self_partner'][0,1134:],x['self_partner'][1,:1134])

    def test_crossblock_transposed_for_person_b(self):
        c=np.broadcast_to(np.eye(27),(1,3,2,27,27)).copy()
        full=np.broadcast_to(np.eye(54)*2.,(1,3,54,54)).copy()
        block=np.zeros((27,27));block[0,1]=.3
        full[0,:, :27,27:]=block
        full[0,:, 27:,:27]=block.T
        x=m.make_person_views(c,full,views=('self_partner_inter',))['self_partner_inter']
        aa=x[0,-2187:].reshape(3,27,27)
        bb=x[1,-2187:].reshape(3,27,27)
        np.testing.assert_allclose(aa,bb.transpose(0,2,1),atol=1e-6)
        self.assertGreater(abs(aa[0,0,1]),1e-6)

    def test_train_only_scaling_ignores_test_distribution(self):
        rng=np.random.default_rng(3)
        xtr=rng.normal(size=(30,8))
        xte=rng.normal(size=(5,8))
        resid=rng.normal(size=(30,2))
        p=m.eeg_residual_fit(xtr,resid,xte,10.)
        # Training reference cannot be based on the test features: appending a
        # very different additional test sample must not affect old predictions.
        more=np.vstack([xte,np.full((1,8),1e6)])
        q=m.eeg_residual_fit(xtr,resid,more,10.)[:5]
        np.testing.assert_allclose(p,q,atol=1e-7)

    def test_nested_group_folds_and_complete_oof(self):
        f,designs=self.synth()
        with tempfile.TemporaryDirectory() as d:
            summary,oof,paired=m.run_cv(f,designs,outer=5,inner=2,
                alphas_b=(1.,10.),alphas_e=(10.,100.),gammas=(0.,1.),
                draws=50,save_dir=Path(d))
            self.assertEqual(len(oof),len(f))
            self.assertTrue((oof.groupby('pair').fold.nunique()==1).all())
            self.assertEqual(oof.pair.nunique(),10)
            self.assertEqual(len(summary),8*5)
            self.assertTrue(np.isfinite(summary.MAE).all())
            self.assertTrue(np.isfinite(oof.filter(regex='_A$|_B$').to_numpy(float)).all())
            self.assertTrue((Path(d)/'oof_individual_predictions.csv').exists())
            self.assertTrue((Path(d)/'paired_model_comparisons.csv').exists())
            self.assertEqual(len(paired.loc[paired.target.eq('pooled')]),11)

    def test_outer_test_label_modification_cannot_change_its_predictions(self):
        f,designs=self.synth()
        _,o,_=m.run_cv(f, {'self':designs['self']},outer=5,inner=2,
            alphas_b=(1.,),alphas_e=(100.,),gammas=(0.,1.),draws=20,max_outer_folds=1)
        changed=f.copy()
        mask=changed.pair.isin(o.pair.unique())
        changed.loc[mask,['rating_A','rating_B']]=6.5
        changed.loc[mask,'rating_mean']=6.5
        _,o2,_=m.run_cv(changed, {'self':designs['self']},outer=5,inner=2,
            alphas_b=(1.,),alphas_e=(100.,),gammas=(0.,1.),draws=20,max_outer_folds=1)
        cols=[s for s in o if s.startswith('condition_') or s.startswith('behavior_')]
        np.testing.assert_allclose(o[cols],o2[cols],atol=1e-9)

    def test_known_view_validation(self):
        c=np.broadcast_to(np.eye(27),(2,3,2,27,27)).copy()
        with self.assertRaises(ValueError):
            m.make_person_views(c,views=('nonexistent',))
        with self.assertRaises(ValueError):
            m.make_person_views(c,views=('self_partner_inter',))

    def test_canonical_size_1198_trials_30_pairs_end_to_end(self):
        frame, designs = self.synth(n_pairs=30, ntrial=40)
        keep = ~(((frame.pair==8) & (frame.trial==11)) |
                 ((frame.pair==17) & (frame.trial==31)))
        pooled_keep = np.repeat(keep.to_numpy(bool),2)
        frame = frame.loc[keep].reset_index(drop=True)
        self.assertEqual(len(frame),1198)
        with tempfile.TemporaryDirectory() as d:
            summary, oof, paired = m.run_cv(frame, {'self':designs['self'][pooled_keep]},
                outer=5, inner=2, alphas_b=(1.,), alphas_e=(100.,),
                gammas=(0.,1.), draws=30,save_dir=Path(d))
            self.assertEqual(oof.shape[0],1198)
            self.assertEqual(oof.pair.nunique(),30)
            self.assertEqual(len(oof[['rating_A','rating_B']].to_numpy().reshape(-1)),2396)
            self.assertEqual(oof.groupby('pair').fold.nunique().max(),1)
            self.assertEqual(len(summary.loc[summary.target.eq('pooled')]),4)

    def test_2pair_file_alignment_and_person_labels(self):
        # Integration of the precise NPZ and CSV interface used on the Mac.
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            targets=[]
            channels=['Ch'+str(i) for i in range(27)]
            for pair in (1,3):
                v1out=root/'outputs/modeling/riemannian_v01'/f'sub-{pair:02d}'
                v2out=root/'outputs/modeling/riemannian_independent_v02'/f'sub-{pair:02d}'
                bout=root/'outputs/modeling/behavior_erp_v01'/f'sub-{pair:02d}'
                for folder in (v1out,v2out,bout):folder.mkdir(parents=True,exist_ok=True)
                ids=np.array([1,2],dtype=int)
                full=np.broadcast_to(np.eye(54)*3.,(2,3,54,54)).copy()
                indep=np.broadcast_to(np.eye(27),(2,3,2,27,27)).copy()
                indep[:,:,0]*=pair
                indep[:,:,1]*=pair+2
                np.savez_compressed(v1out/'trial_covariances.npz',covariances=full,trial=ids,
                                    common_channels=np.asarray(channels),
                                    band_names=np.asarray(list(v1.BANDS)))
                np.savez_compressed(v2out/'independent_covariances.npz',covariances=indep,trial=ids,
                                    common_channels=np.asarray(channels),
                                    band_names=np.asarray(list(v1.BANDS)))
                pd.DataFrame(dict(pair=[pair]*2,trial=ids,
                                  mean_synchronization_performance=[.3,.4])).to_csv(bout/'features.csv',index=False)
                for t in ids:
                    targets.append(dict(pair=pair,trial=t,condition=t%2,
                           rating_A=5.+(t-1),rating_B=3.,rating_mean=(5.+(t-1)+3.)/2))
            p=root/'outputs/connectivity/trial_targets_all.csv'
            p.parent.mkdir(parents=True,exist_ok=True)
            pd.DataFrame(targets).to_csv(p,index=False)
            with patch.object(v1,'DEFAULT_PAIRS',(1,3)):
                with patch.object(v2,'DEFAULT_PAIRS',(1,3)):
                    frame,views=m.load_real_data(root,views=('self','self_partner'))
            self.assertEqual(len(frame),4)
            self.assertEqual(frame.rating_A.tolist(),[5.,6.,5.,6.])
            self.assertEqual(frame.rating_B.tolist(),[3.,3.,3.,3.])
            self.assertTrue(np.allclose(views['self'][0], views['self_partner'][0,:1134]))
            self.assertGreater(np.linalg.norm(views['self'][0]-views['self'][1]),0.)


if __name__=='__main__':
    unittest.main()
