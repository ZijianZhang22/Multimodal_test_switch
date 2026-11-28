import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from joint_core import (ARMS,GATED_ARMS,confidence_features,train_gate,
                        gate_mask,paired_stats,combine_gated,unit,digest_object)


class TestJoint(unittest.TestCase):
    def test_methods(self):
        self.assertEqual(len(ARMS),8)
        self.assertEqual(len(GATED_ARMS),2)

    def test_confidence_finite_shapes(self):
        q=np.eye(3)
        bank=np.r_[q,np.array([[1.,1.,0.]])]
        idx,sim,feat=confidence_features(q,bank,q,k=2)
        self.assertEqual(idx.shape,(3,2))
        self.assertEqual(sim.shape,(3,2))
        self.assertEqual(feat.shape,(3,3))
        self.assertTrue((feat[:,2]>.99).all())

    def test_confidence_requires_matching_dimensions(self):
        with self.assertRaises(ValueError):
            confidence_features(np.eye(3),np.eye(4),np.eye(3))

    def test_gate_learns_threshold(self):
        x=np.array([[-3,0,0],[-2,0,0],[-1,0,0],[1,0,0],[2,0,0],[3,0,0]],float)
        base=np.array([1,1,1,0,0,0]);steer=1-base
        model=train_gate(x,base,steer)
        mask=gate_mask(x,model)
        self.assertGreaterEqual((np.where(mask,steer,base)).sum(),5)
        self.assertEqual(model['tune_n'],6)

    def test_gate_tie_prefers_off(self):
        x=np.arange(24,dtype=float).reshape(8,3)
        gate=train_gate(x,np.ones(8),np.ones(8))
        self.assertEqual(gate['feature'],'off')

    def test_gate_rejects_nan(self):
        with self.assertRaises(ValueError):
            gate_mask(np.full((5,3),np.nan),{'feature':'off'})

    def test_gate_rejects_bad_labels(self):
        with self.assertRaises(ValueError):
            train_gate(np.zeros((3,3)),[0,2,1],[1,0,1])

    def test_gated_mix_equivalent(self):
        rows=[dict(id=str(i),image_pixel_sha256=str(i)) for i in range(3)]
        base={str(i):dict(id=str(i),prompt_sha256='same',image_pixel_sha256=str(i),correct=0) for i in range(3)}
        steer={str(i):dict(id=str(i),prompt_sha256='same',image_pixel_sha256=str(i),correct=1) for i in range(3)}
        got=combine_gated(rows,base,steer,[False,True,False],'visual_dynamic_steering')
        self.assertEqual([got[str(i)]['correct'] for i in range(3)],[0,1,0])

    def test_gated_rejects_prompt_mismatch(self):
        rows=[dict(id='a',image_pixel_sha256='X')]
        base={'a':dict(prompt_sha256='a',image_pixel_sha256='X')}
        steer={'a':dict(prompt_sha256='b',image_pixel_sha256='X')}
        with self.assertRaises(ValueError):combine_gated(rows,base,steer,[True],'x')

    def test_paired_stats_image_clusters(self):
        rows=[dict(id=str(i),image_pixel_sha256='a' if i<2 else 'b') for i in range(4)]
        base={str(i):dict(correct=0) for i in range(4)}
        comp={str(i):dict(correct=int(i<2)) for i in range(4)}
        stat=paired_stats(rows,base,comp,repeats=50)
        self.assertEqual(stat['unique_images'],2)
        self.assertEqual(stat['delta_pp'],50.)

    def test_digest_deterministic(self):
        self.assertEqual(digest_object({'a':1,'b':2}),digest_object({'b':2,'a':1}))

if __name__=='__main__':unittest.main()