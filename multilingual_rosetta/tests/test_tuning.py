"""Data-free checks of held-out anchor protocol."""
from __future__ import annotations
import pathlib,sys,unittest
import numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
from tune_visual_ot import split_anchor_candidates, training_anchor_indices

class TestTuning(unittest.TestCase):
    def test_heldout_pair_ids_disjoint(self):
        train,val=split_anchor_candidates(1000,200,20261128)
        self.assertEqual((len(train),len(val)),(800,200))
        self.assertEqual(len(set(train)&set(val)),0)
        self.assertEqual(len(set(train)|set(val)),1000)
        self.assertTrue(np.array_equal(val,split_anchor_candidates(1000,200,20261128)[1]))
    def test_seeds_choose_only_training(self):
        train,val=split_anchor_candidates(1000,200,20261128)
        for seed in (0,1,2):
            anchors=training_anchor_indices(train,50,seed)
            self.assertEqual(len(anchors),50)
            self.assertFalse(set(anchors)&set(val))
            self.assertTrue(set(anchors).issubset(set(train)))
    def test_bad_size_and_budget(self):
        with self.assertRaises(ValueError):split_anchor_candidates(1000,10,0)
        with self.assertRaises(ValueError):split_anchor_candidates(1000,999,0)
        with self.assertRaises(ValueError):training_anchor_indices(np.arange(20),21,0)
        with self.assertRaises(ValueError):training_anchor_indices(np.arange(20),0,0)

if __name__=='__main__':unittest.main()