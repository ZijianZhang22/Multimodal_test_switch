"""Flickr8K-CN MT-DE split and two-map algebra (no downloads)."""
import sys
import unittest
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
from run import split_anchor_indices, composition_error, jointly_refine_two_maps, unit


class FlickrMTTests(unittest.TestCase):
    def test_disjoint_and_nested(self):
        for seed in range(3):
            zh50,de50=split_anchor_indices(1000,50,50,seed)
            zh100,de100=split_anchor_indices(1000,50,100,seed)
            np.testing.assert_array_equal(zh50,zh100)
            np.testing.assert_array_equal(de50,de100[:50])
            self.assertEqual(len(set(zh50)&set(de100)),0)

    def test_insufficient_anchors(self):
        with self.assertRaises(ValueError):
            split_anchor_indices(120,50,100,0)

    def test_float32_checkpoint_composition_is_not_false_failure(self):
        # Real Rosetta checkpoints store maps as float32; composing them in
        # float32 can accumulate ~1e-7 error at 128 dimensions.
        rng=np.random.default_rng(120)
        n,d=128,128
        z=rng.normal(size=(n,d)).astype('float32')
        g=rng.normal(size=(n,d)).astype('float32')
        wz=np.linalg.qr(rng.normal(size=(d,d)))[0].astype('float32')
        wd=np.linalg.qr(rng.normal(size=(d,d)))[0].astype('float32')
        az={'W':wz,'mean_x':np.zeros((1,d),dtype='float32'),
            'mean_y':np.zeros((1,d),dtype='float32')}
        ad={'W':wd,'mean_x':np.zeros((1,d),dtype='float32'),
            'mean_y':np.zeros((1,d),dtype='float32')}
        self.assertLess(composition_error(z,g,az,ad),1e-10)

    def test_two_map_composition(self):
        rng=np.random.default_rng(99)
        n,d=80,12
        vz=unit(rng.normal(size=(n,d)))
        vd=unit(rng.normal(size=(n,d)))
        wz=np.linalg.qr(rng.normal(size=(d,d)))[0]
        wd=np.linalg.qr(rng.normal(size=(d,d)))[0]
        zh={"W":wz,"mean_x":np.zeros((1,d)),"mean_y":np.zeros((1,d))}
        de={"W":wd,"mean_x":np.zeros((1,d)),"mean_y":np.zeros((1,d))}
        self.assertLess(composition_error(vz,vd,zh,de),1e-10)
        a,b=jointly_refine_two_maps(zh,de,vz,vd,vz,vd,
              prior=.02,cross_weight=.1,iterations=5)
        self.assertLess(composition_error(vz,vd,a,b),1e-10)

if __name__=="__main__":
    unittest.main()
