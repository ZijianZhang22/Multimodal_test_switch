import sys,pathlib,unittest
import numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
from steering import unit,anchor_residuals,shuffled_target_residuals,steering_shift,apply_steering

class TestSteering(unittest.TestCase):
    def test_steering_runner_imports_multilingual_mapping_not_visual_anchor_run(self):
        from evaluate_steering import load_sources
        got=pathlib.Path(load_sources.__code__.co_filename).resolve()
        expected=pathlib.Path(__file__).resolve().parents[1]/'run.py'
        self.assertEqual(got,expected)

    def test_global_residual(self):
        a=np.eye(3);y=unit(a+np.array([[0,.3,0],[0,.3,0],[0,.3,0]]))
        r=anchor_residuals(a,y)
        self.assertTrue(np.allclose(steering_shift(a,a,r,'global'),np.broadcast_to(r.mean(0),a.shape)))
    def test_alpha_zero_exact(self):
        x=unit(np.array([[1,1,2],[2,1,1.]]))
        self.assertTrue(np.array_equal(apply_steering(x,x,np.zeros_like(x),'local',0),x))
    def test_local_respects_anchor_proximity(self):
        a=np.eye(3);r=np.array([[0,.5,0],[0,0,.5],[.5,0,0]])
        got=steering_shift(a[:1],a,r,'local',temperature=.02,top_k=1)
        self.assertTrue(np.allclose(got,r[:1]))
    def test_shuffled_control_changes_pairings(self):
        a=np.eye(5);y=np.roll(a,1,axis=0)
        r=shuffled_target_residuals(a,y,3)
        self.assertFalse(np.array_equal(r,anchor_residuals(a,y)))
        self.assertTrue(np.allclose(r.mean(0),anchor_residuals(a,y).mean(0)))
    def test_is_bounded_and_normalized(self):
        x=np.eye(4);r=np.array([[4,1,0,0],[3,3,0,0],[2,3,3,0],[4,2,0,1.]])
        for style in ('global','local'):
            y=apply_steering(x,x,r,style,alpha=10,cap=.05,top_k=2)
            self.assertTrue(np.allclose(np.linalg.norm(y,axis=1),1))
            self.assertLessEqual(float(np.max(np.linalg.norm(y-x,axis=1))),.052)
    def test_input_validation(self):
        with self.assertRaises(ValueError):anchor_residuals(np.ones((2,3)),np.ones((4,3)))
        with self.assertRaises(ValueError):apply_steering(np.eye(3),np.eye(3),np.eye(3),'local',1,top_k=9)
        with self.assertRaises(ValueError):apply_steering(np.eye(3),np.eye(3),np.eye(3),'local',1,cap=0)
    def test_steering_needs_no_test_target(self):
        # The correction API accepts source query embeddings and train anchors only.
        anchor=np.eye(4)
        tgt=unit(anchor+np.roll(np.eye(4),1,axis=1)*0.3)
        residual=anchor_residuals(anchor,tgt)
        test_query=unit(np.ones((3,4)))
        x=apply_steering(test_query,anchor,residual,'local',alpha=.15,top_k=2)
        self.assertEqual(x.shape,(3,4))
        self.assertTrue(np.isfinite(x).all())

if __name__=='__main__': unittest.main()