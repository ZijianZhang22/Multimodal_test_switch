"""Ablation invariants and prior=0 math; CPU-only, no downloads."""
import sys
import unittest
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
sys.path.insert(0,str(HERE.parent/'xm3600_shared'))
from ablate_visual_pivots import conditions, compare_rows, evaluate
from image_anchor import align_image_pairs, jointly_refine_two_maps
from geometry import unit


class VisualAblationTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(7)
        n,d=200,12
        self.n,self.d=n,d
        self.x=unit(rng.standard_normal((n,d)))
        self.y=unit(rng.standard_normal((n,d)))
        w=np.linalg.qr(rng.normal(size=(d,d)))[0]
        self.ck={'W':w,'mean_x':np.zeros((1,d)),'mean_y':np.zeros((1,d))}

    def test_five_conditions_and_identical_nonvisual_inputs(self):
        configs=conditions(.02)
        self.assertEqual([c[0] for c in configs],[
            'base','matched_prior002','matched_joint_prior002',
            'matched_prior0','matched_joint_prior0'])
        self.assertEqual([c[2] for c in configs],[None,.02,.02,0.,0.])
        with self.assertRaises(ValueError):conditions(0.)
        with self.assertRaises(ValueError):conditions(-.1)

    def test_unregularized_pair_alignment_keeps_orthogonality(self):
        for prior in (0.,.02):
            out,before,after=align_image_pairs(self.ck,self.x,self.y,prior)
            self.assertTrue(np.isfinite([before,after]).all())
            np.testing.assert_allclose(out['W'].T@out['W'],np.eye(self.d),atol=1e-10)
        with self.assertRaises(ValueError):
            align_image_pairs(self.ck,self.x,self.y,-.1)

    def test_unregularized_joint_alignment(self):
        for prior in (0.,.02):
            a,b=jointly_refine_two_maps(
                self.ck,self.ck,self.x,self.x,self.y,self.y,
                prior=prior,cross_weight=.1,iterations=5)
            for ck in (a,b):
                np.testing.assert_allclose(ck['W'].T@ck['W'],np.eye(self.d),atol=1e-10)
                self.assertTrue(np.isfinite(ck['W']).all())
        with self.assertRaises(ValueError):
            jointly_refine_two_maps(
                self.ck,self.ck,self.x,self.x,self.y,self.y,
                prior=-.1,cross_weight=.1,iterations=5)

    def test_paired_comparison_has_all_conditions(self):
        ids=np.array([str(i) for i in range(16)])
        rng=np.random.default_rng(1)
        v=unit(rng.standard_normal((16,8)))
        targets={name:v for name in ('image','zh','de','en')}
        records={name:evaluate(v,targets,ids) for name,_,_ in conditions(.02)}
        pairs=compare_rows(0,records,20)
        self.assertEqual(len(pairs),5*5*3)
        self.assertTrue(all(abs(r['delta_pp'])<1e-10 for r in pairs))


if __name__=='__main__': unittest.main()
