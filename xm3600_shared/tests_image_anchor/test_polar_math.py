"""Pure math invariants, no downloads or encoder inference."""
from pathlib import Path
import sys
import unittest
import numpy as np

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
from image_anchor import polar, derangement, chosen_image_indices, align_image_pairs

class ImageAnchorMathTests(unittest.TestCase):
    def test_orthogonal_procrustes(self):
        rng=np.random.default_rng(3)
        d=12
        w0=np.linalg.qr(rng.normal(size=(d,d)))[0]
        ckpt=dict(W=w0,mean_x=np.zeros((1,d)),mean_y=np.zeros((1,d)))
        x=rng.normal(size=(50,d))
        y=x @ w0
        fitted,before,after=align_image_pairs(ckpt,x,y,prior=0.02)
        self.assertEqual(fitted['W'].shape,(d,d))
        np.testing.assert_allclose(fitted['W'].T @ fitted['W'],np.eye(d),atol=1e-10)
        self.assertGreaterEqual(after+1e-12,before)

    def test_shuffled_is_truly_wrong(self):
        for seed in range(10):
            p=derangement(400,seed)
            self.assertEqual(len(np.unique(p)),400)
            self.assertTrue(np.all(p != np.arange(400)))

    def test_nested_pairs(self):
        a=chosen_image_indices(400,2,50)
        b=chosen_image_indices(400,2,100)
        np.testing.assert_array_equal(a,b[:50])

    def test_optimization_no_worse_than_prior(self):
        rng=np.random.default_rng(7)
        for n in [50,100]:
            d=16
            w0=np.eye(d)
            x=rng.normal(size=(n,d))
            y=rng.normal(size=(n,d))
            ckpt=dict(W=w0,mean_x=np.zeros((1,d)),mean_y=np.zeros((1,d)))
            _,old,new=align_image_pairs(ckpt,x,y,prior=0.02)
            self.assertTrue(np.isfinite([old,new]).all())
            self.assertGreaterEqual(new+1e-10,old)

if __name__=='__main__':unittest.main()
