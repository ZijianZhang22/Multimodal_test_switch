import pathlib,sys,unittest
import numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
from confident_ot import unit,polar,weighted_pairs,cov_from_pairs,refine_confidence,refine_self_learning

class TestConfidentOT(unittest.TestCase):
    def test_identity_match(self):
        x=np.eye(12)
        a,b,wt,log=weighted_pairs(x,x,np.eye(12),keep_fraction=.5,match='mutual')
        self.assertEqual(len(wt),6)
        self.assertEqual(log['mutual'],12)
        self.assertTrue(np.all(wt>0))
        self.assertTrue(np.allclose(a,b))
    def test_confidence_rejects_bad_w(self):
        x=np.eye(12)
        a,b,wt,log=weighted_pairs(x,x,np.zeros((12,12)),match='hungarian')
        self.assertEqual(len(wt),0)
        self.assertEqual(log['mutual'],0)
    def test_reject_mismatched_dimension(self):
        with self.assertRaises(ValueError):weighted_pairs(np.eye(4),np.eye(5),np.eye(4))
    def test_coverage_shrink(self):
        x=np.eye(4)[:1];y=x.copy()
        self.assertAlmostEqual(cov_from_pairs(x,y,np.array([1.]),8)[0,0],.125)
    def test_rotated_recovery_confidence(self):
        rng=np.random.default_rng(0);x=unit(rng.normal(size=(80,8)))
        # Orthogonal true map and nontrivial noisy start
        rot=polar(rng.normal(size=(8,8)));y=x@rot
        a=x[:25];b=y[:25]
        r=refine_confidence(x[25:65],y[25:65],y[25:65],a,b,rot,
                            seed=0,iterations=3,batch=24,keep_fraction=.5)
        self.assertEqual(len(r.history),3)
        self.assertTrue(np.allclose(r.W.T@r.W,np.eye(8),atol=1e-7))
        self.assertTrue(np.isfinite(r.W).all())
    def test_selflearn_refresh(self):
        rng=np.random.default_rng(21);x=unit(rng.normal(size=(60,5)))
        w=polar(rng.normal(size=(5,5)));y=x@w
        out=refine_self_learning(x[15:],y[15:],y[15:],x[:15],y[:15],w,
                                   iterations=3,keep_fraction=.4)
        self.assertEqual(len(out.history),3)
        self.assertGreater(out.history[0]['text_used'],0)
        self.assertTrue(np.allclose(out.W.T@out.W,np.eye(5),atol=1e-7))
    def test_equal_extra_steps_deterministic(self):
        rng=np.random.default_rng(9)
        x=unit(rng.normal(size=(65,6)))
        y=x@polar(rng.normal(size=(6,6)))
        args=(x[10:],y[10:],y[10:],x[:10],y[:10],np.eye(6))
        one=refine_confidence(*args,seed=5,iterations=4,batch=24,confidence=False)
        two=refine_confidence(*args,seed=5,iterations=4,batch=24,confidence=False)
        self.assertTrue(np.array_equal(one.W,two.W))
        self.assertEqual(one.history,two.history)
        self.assertTrue(all(i['text_selected']==24 for i in one.history))

    def test_hard_step_cap_preserves_orthogonality(self):
        from confident_ot import bounded_orthogonal_update
        rng=np.random.default_rng(76)
        old=np.eye(12)
        candidate=polar(rng.standard_normal((12,12)))
        for cap in (0.01,0.15,0.5):
            updated=bounded_orthogonal_update(old,candidate,cap)
            self.assertLessEqual(np.linalg.norm(updated-old),cap+1e-8)
            self.assertTrue(np.allclose(updated.T@updated,old,atol=1e-7))
        self.assertTrue(np.array_equal(bounded_orthogonal_update(old,candidate,None),candidate))
        with self.assertRaises(ValueError):
            bounded_orthogonal_update(old,candidate,0)

    def test_capped_confidence_and_self_learning(self):
        rng=np.random.default_rng(1234)
        x=unit(rng.normal(size=(60,6)))
        y=x@polar(rng.normal(size=(6,6)))
        start=np.eye(6)
        c=refine_confidence(x[10:],y[10:],y[10:],x[:10],y[:10],start,
                            iterations=3,batch=20,max_w_change=0.12)
        self.assertTrue(all(h['w_change_fro']<=0.12+1e-8 for h in c.history))
        self.assertTrue(np.allclose(c.W.T@c.W,np.eye(6),atol=1e-7))
        sl=refine_self_learning(x[10:],y[10:],y[10:],x[:10],y[:10],c.W,
                                iterations=2,max_w_change=0.12)
        self.assertTrue(all(h['w_change_fro']<=0.12+1e-8 for h in sl.history))
        self.assertTrue(np.allclose(sl.W.T@sl.W,np.eye(6),atol=1e-7))

    def test_no_label_input_required(self):
        self.assertEqual(refine_confidence.__code__.co_varnames[:6],
                         ('x_pool','y_pool','z_pool','anchors_x','anchors_y','w0'))

if __name__=='__main__':unittest.main()