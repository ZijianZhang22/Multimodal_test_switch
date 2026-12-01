"""Synthetic unit tests: no network, no models, no GPU, no test images used for fitting."""
import sys
import unittest
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
from missing_modal_ot import (
    balanced_sinkhorn_cosine, constrained_orthogonal_update,
    normalized_drift, refine_ot_path)
from run import (text_link_split, orthogonal_map, fit_independent,
                 train_graph, reliability_weights, make_query_weights, fuse)

class NoImageTransferTests(unittest.TestCase):
    def test_disjoint_train_and_calibration_links(self):
        bad=np.arange(150)
        split=text_link_split(1000,bad,50,40,seed=0)
        groups=list(split.values())+[bad]
        concat=np.concatenate(groups)
        self.assertEqual(len(concat),len(set(concat)))
        self.assertEqual({k:len(v) for k,v in split.items()},
                         {"zh_fit":50,"de_fit":50,"zh_cal":40,"de_cal":40})

    def test_lack_of_training_text_is_rejected(self):
        with self.assertRaises(ValueError):
            text_link_split(200,np.arange(150),20,20,0)

    def test_sinkhorn_mass(self):
        rng=np.random.default_rng(3)
        a=rng.normal(size=(48,8));b=rng.normal(size=(32,8))
        plan=balanced_sinkhorn_cosine(a,b,epsilon=.12,steps=300)
        np.testing.assert_allclose(plan.sum(axis=1),np.ones(48)/48,atol=2e-5)
        np.testing.assert_allclose(plan.sum(axis=0),np.ones(32)/32,atol=2e-5)

    def test_hard_cap_and_orthogonality(self):
        rng=np.random.default_rng(4)
        for d in (8,32):
            a=np.linalg.qr(rng.normal(size=(d,d)))[0]
            b=np.linalg.qr(rng.normal(size=(d,d)))[0]
            for cap in (0.,.02,.08,.3,2.5):
                w=constrained_orthogonal_update(a,b,cap)
                self.assertLessEqual(normalized_drift(a,w),cap+1e-9)
                np.testing.assert_allclose(w.T@w,np.eye(d),atol=1e-9)

    def test_safe_ot_never_escapes_original_map(self):
        rng=np.random.default_rng(15)
        d=16
        source=rng.normal(size=(400,d))
        rot=np.linalg.qr(rng.normal(size=(d,d)))[0]
        target=source@rot + .1*rng.normal(size=(400,d))
        init=np.eye(d)
        w,hist=refine_ot_path(source,target,init,seed=11,ot_steps=4,
                            batch=64,epsilon=.2,max_drift=.06,
                            min_confidence=.01)
        self.assertEqual(len(hist),4)
        self.assertLessEqual(normalized_drift(init,w),.06+1e-8)
        np.testing.assert_allclose(w.T@w,np.eye(d),atol=1e-8)

    def test_dual_path_fusion_and_training(self):
        rng=np.random.default_rng(7)
        n,d=220,8
        src=rng.normal(size=(n,d))
        target={"zh":src.copy(),"de":src.copy()}
        links=text_link_split(n,np.arange(20),24,20,0)
        initial=fit_independent(src,target,links)
        graph=train_graph(src,target,links,src[100:150],initial,
                          [.5,.5],.1,.02,5)
        for w in graph:
            np.testing.assert_allclose(w.T@w,np.eye(d),atol=1e-8)
        queries=src[:10]
        out=fuse(queries,graph,[.5,.5])
        self.assertEqual(out.shape,(10,d))
        np.testing.assert_allclose(np.linalg.norm(out,axis=1),1,atol=1e-8)

if __name__=="__main__":unittest.main()
