"""CPU-only tests for nested French text-link budget ablation."""
import sys
import unittest
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
from sweep_pair_budgets import nested_links, comparisons
from run import text_link_split

class NestedBudgetTests(unittest.TestCase):
    def test_original_50_exact_and_nested(self):
        n=1000
        forbidden=np.arange(150,dtype=np.int64)
        budgets=[50,100,200,350]
        for seed in range(3):
            groups=nested_links(n,forbidden,budgets,40,seed)
            original=text_link_split(n,forbidden,50,40,seed)
            for key in original:
                np.testing.assert_array_equal(groups[50][key],original[key])
            for budget in budgets:
                allocation=groups[budget]
                for p in ("zh_fit","de_fit"):
                    self.assertEqual(len(allocation[p]),budget)
                for p in ("zh_cal","de_cal"):
                    self.assertEqual(len(allocation[p]),40)
                combined=np.r_[np.concatenate(list(allocation.values())),forbidden]
                self.assertEqual(len(combined),len(np.unique(combined)))
            for old,new in zip(budgets,budgets[1:]):
                for p in ("zh_fit","de_fit"):
                    np.testing.assert_array_equal(groups[old][p],groups[new][p][:old])
    def test_extension_preserves_all_previous_budgets(self):
        forbidden=np.arange(150,dtype=np.int64)
        for seed in range(3):
            old=nested_links(1000,forbidden,[50,100,200,350],40,seed)
            large=nested_links(1000,forbidden,[50,100,200,350,500,700,850],40,seed,n_pool=1000)
            for budget in (50,100,200,350):
                for key in old[budget]:
                    np.testing.assert_array_equal(old[budget][key],large[budget][key])
            for budget in (500,700,850):
                group=large[budget]
                self.assertEqual(len(group["zh_fit"]),budget)
                self.assertEqual(len(group["de_fit"]),budget)
                self.assertEqual(len(np.unique(np.concatenate(list(group.values())))),
                                 2*(budget+40))
                # Train new pool row references, never test or visual bank.
                self.assertTrue(np.all(np.concatenate(list(group.values()))<2000))
            with self.assertRaisesRegex(ValueError,"Max disjoint pairs"):
                nested_links(1000,forbidden,[50,886],40,seed,n_pool=1000)
    def test_excess_budget_rejected(self):
        with self.assertRaisesRegex(ValueError,"Max disjoint pairs"):
            nested_links(1000,np.arange(150),[50,400],40,0)
    def test_small_budget_rejected(self):
        with self.assertRaises(ValueError):
            nested_links(1000,np.arange(150),[25,50],40,0)
    def test_comparison_pairs_exist(self):
        budgets=[50,100,200,350];images=[200,400]
        allnames={(budget,"base") for budget in budgets}
        allnames|={(budget,f"{kind}_img{image}") for budget in budgets
                   for kind in ("matched","matched_joint") for image in images}
        tests=comparisons(budgets,images)
        self.assertTrue(tests)
        self.assertTrue(all(a in allnames and b in allnames for a,b in tests))

if __name__=="__main__": unittest.main()
