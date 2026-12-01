"""CPU tests for text-only pivot mapping and previous-condition retrieval."""
import csv
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
from add_text_only_baselines import (
    text_only_training, fit_french_and_retrieve, old_control_rows,
    STRICT, SHARED, METRICS,
)
from run import PCA


class TextOnlyBaselineTests(unittest.TestCase):
    def make_data(self):
        rng=np.random.default_rng(171)
        n,pool,dim=30,40,8
        zh=np.asarray(rng.normal(size=(n+pool,dim)))
        german=np.asarray(rng.normal(size=(n+pool,dim)))
        english=np.asarray(rng.normal(size=(n,dim)))
        d={
            "l_pair":zh[:n],"l_pool":zh[n:],
            "e_pair":english,
            "e_fit":rng.normal(size=(180,dim)),
        }
        de={"l_pair":german[:n],"l_pool":german[n:]}
        fr={
            "l_pair":rng.normal(size=(n,dim)),
            "l_pool":rng.normal(size=(pool,dim)),
            "e_test":rng.normal(size=(10,dim)),
        }
        return d,de,fr,rng

    def test_text_only_no_images_train_signature(self):
        d,de,fr,rng=self.make_data()
        # Function accepts only text embedding dictionaries, no image bank.
        maps,projected,pca=text_only_training(d,de,5,np.arange(6),
                                               np.arange(6,12))
        self.assertEqual(set(maps),{"zh","de"})
        self.assertEqual(projected["zh"].shape,(70,5))
        self.assertEqual(projected["de"].shape,(70,5))
        self.assertEqual(pca.transform(rng.normal(size=(10,8))).shape,(10,5))
        for m in maps.values():
            np.testing.assert_allclose(m["W"].T@m["W"],np.eye(5),atol=1e-8)

    def test_text_only_fr_fit_same_links_and_no_image_loss(self):
        d,de,fr,rng=self.make_data()
        maps,projected,en_pca=text_only_training(d,de,5,np.arange(6),
                                                 np.arange(6,12))
        fr_pca=PCA(5,0).fit(np.vstack((fr["l_pair"],fr["l_pool"])))
        # Only held-out image vectors are introduced in final retrieval.
        images=en_pca.transform(rng.normal(size=(10,8)))
        splits={"zh_fit":np.arange(12,20),
                "de_fit":np.arange(20,28),
                "zh_cal":np.arange(4,8),
                "de_cal":np.arange(8,12)}
        hits=fit_french_and_retrieve(fr,fr_pca,maps,projected,
                                      images,np.arange(10).astype(str),splits)
        self.assertEqual(set(hits),set(METRICS))
        self.assertTrue(all(len(v)==10 for v in hits.values()))

    def test_reference_table_and_missing_condition(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/"retrieval.csv"
            rows=[]
            for budget in (50,350):
                for cond in ("base","matched_joint_img200","wrong_joint_img200_r0"):
                    rows.append({
                        "seed":0,"fr_pairs_per_path":budget,
                        "condition":cond,"direction":"FR-I",
                        "R@1":.07,"R@5":.2,"R@10":.33
                    })
            with path.open("w",newline="") as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            combined=old_control_rows(path,[0],[50,350],[200])
            self.assertEqual(len(combined),6)
            wrong=[x for x in combined if x["condition"]=="wrong_joint_img200_mean"]
            self.assertEqual(len(wrong),2)
            self.assertAlmostEqual(wrong[0]["R@1"],.07)
            with self.assertRaisesRegex(ValueError,"Missing previous correct visual"):
                old_control_rows(path,[0],[50],[400])

if __name__=="__main__":
    unittest.main()
