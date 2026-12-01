"""CPU-only negative control audits (no downloads/GPU)."""
import sys
import unittest
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
from wrong_image_math import image_derangement, corruption_audit
from shuffle_image_ablation import comparisons, require_old_result

class WrongImageTests(unittest.TestCase):
    def test_permutations_preserve_image_set_without_correct_pairs(self):
        for seed in (0,1,7):
            for size in (2,200,400):
                ids=np.arange(10000,10000+size)
                for repeat in range(5):
                    p=image_derangement(ids,seed,repeat)
                    a=corruption_audit(ids,p,seed,repeat)
                    self.assertEqual(a["unchanged_correct_pairs"],0)
                    self.assertTrue(a["same_training_image_set"])
                    self.assertEqual(a["unique_images_after"],size)
                    self.assertEqual(len(np.unique(p)),size)
                    np.testing.assert_array_equal(image_derangement(ids,seed,repeat),p)

    def test_wrong_pairing_rejects_bad_ids(self):
        with self.assertRaises(ValueError):
            image_derangement([1,1,2],0,0)
        with self.assertRaises(ValueError):
            corruption_audit(np.arange(5),np.array([0,0,2,3,4]),0,0)

    def test_previous_positive_control_required(self):
        reference={(0,350,"base"):{metric:.1 for metric in ("R@1","R@5","R@10")},
                   (0,350,"matched_joint_img400"):{metric:.1 for metric in ("R@1","R@5","R@10")}}
        # Reproduce production retrieve() return contract: direction -> metrics.
        hits={"FR-I":{metric:np.full(10,.1) for metric in ("R@1","R@5","R@10")}}
        require_old_result(reference,0,350,"base",hits)
        require_old_result(reference,0,350,"matched_joint_img400",hits)
        bad={"FR-I":{metric:np.full(10,.2) for metric in hits["FR-I"]}}
        with self.assertRaises(AssertionError):
            require_old_result(reference,0,350,"matched_joint_img400",bad)
        with self.assertRaises(ValueError):
            require_old_result({},0,350,"base",hits)
        # Prior test passed an incorrectly flat metrics dict; do not accept it.
        with self.assertRaisesRegex(ValueError,"FR-I direction"):
            require_old_result(reference,0,350,"base",hits["FR-I"])

    def test_pivot_to_image_directions(self):
        from shuffle_image_ablation import retrieve
        from run import pair_hits
        rng=np.random.default_rng(789)
        ids=np.arange(24).astype(str)
        features={
            "image":rng.normal(size=(24,9)),
            "en":rng.normal(size=(24,9)),
            "de":rng.normal(size=(24,9)),
            "zh":rng.normal(size=(24,9)),
        }
        fr=rng.normal(size=(24,9))
        result=retrieve(fr,features,ids)
        for direction,lang in (("EN-I","en"),("DE-I","de"),("ZH-I","zh")):
            self.assertIn(direction,result)
            expected=pair_hits(features[lang],features["image"],ids,ids)
            for metric in ("R@1","R@5","R@10"):
                np.testing.assert_array_equal(result[direction][metric],expected[metric])

    def test_shuffled_comparisons_exist(self):
        pairs=comparisons([50,350,850],[200,400],5)
        self.assertIn(((850,"matched_joint_img400"),(850,"wrong_joint_img400_r4")),pairs)
        self.assertIn(((350,"wrong_joint_img200_r0"),(350,"base")),pairs)

if __name__=="__main__":
    unittest.main()
