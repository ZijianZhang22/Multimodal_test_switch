"""Synthetic tests for two-map image anchored refinement and composition."""
import unittest
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from image_anchor import jointly_refine_two_maps, composition_error, unit, derangement


class JointTwoMapTests(unittest.TestCase):
    def test_joint_composition_and_orthogonality(self):
        rng=np.random.default_rng(13)
        n,d=180,12
        scene=unit(rng.normal(size=(n,d)))
        wz_true=np.linalg.qr(rng.normal(size=(d,d)))[0]
        wd_true=np.linalg.qr(rng.normal(size=(d,d)))[0]
        xz=scene@wz_true.T
        xd=scene@wd_true.T
        wz0=np.linalg.qr(rng.normal(size=(d,d)))[0]
        wd0=np.linalg.qr(rng.normal(size=(d,d)))[0]
        z={'W':wz0,'mean_x':np.zeros((1,d)),'mean_y':np.zeros((1,d))}
        de={'W':wd0,'mean_x':np.zeros((1,d)),'mean_y':np.zeros((1,d))}
        nz,nd=jointly_refine_two_maps(z,de,xz,xd,scene,scene,
                prior=.02,cross_weight=.1,iterations=5)
        self.assertLess(composition_error(xz,xd,nz,nd),1e-10)
        np.testing.assert_allclose(nz['W'].T@nz['W'],np.eye(d),atol=1e-10)
        np.testing.assert_allclose(nd['W'].T@nd['W'],np.eye(d),atol=1e-10)
        self.assertGreater(float(np.mean(np.sum((xz@nz['W'])*(xd@nd['W']),axis=1))),.8)

    def test_shuffled_joint_negative_control(self):
        rng=np.random.default_rng(22)
        n,d=120,8
        scene=unit(rng.normal(size=(n,d)))
        z={'W':np.eye(d),'mean_x':np.zeros((1,d)),'mean_y':np.zeros((1,d))}
        de={'W':np.eye(d),'mean_x':np.zeros((1,d)),'mean_y':np.zeros((1,d))}
        dz=derangement(n,3)
        dd=derangement(n,4)
        cross=derangement(n,5)
        matched=jointly_refine_two_maps(z,de,scene,scene,scene,scene,
                  prior=.02,cross_weight=.1,iterations=5)
        wrong=jointly_refine_two_maps(z,de,scene,scene,scene[dz],scene[dd],
                  prior=.02,cross_weight=.1,iterations=5,cross_permutation=cross)
        good=float(np.mean(np.sum((scene@matched[0]['W'])*(scene@matched[1]['W']),axis=1)))
        bad=float(np.mean(np.sum((scene@wrong[0]['W'])*(scene@wrong[1]['W']),axis=1)))
        self.assertGreater(good,bad)

if __name__=='__main__':
    unittest.main()
