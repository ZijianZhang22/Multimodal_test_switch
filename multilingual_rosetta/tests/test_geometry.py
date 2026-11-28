import unittest,sys,pathlib
import numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
from geometry import unit,audit_ids,pair_hits,compare_hits,pair_indices,method_setup
from prepare_languages import select_texts

class TestGeometry(unittest.TestCase):
    def test_identity_retrieval(self):
        x=np.eye(12)
        h=pair_hits(x,x,np.arange(12),np.arange(12))
        self.assertAlmostEqual(h['R@1'].mean(),1.)
        self.assertTrue(h['R@5'].all())
    def test_permuted_relevance(self):
        x=np.eye(12);p=np.arange(12)[::-1]
        h=pair_hits(x,x[p],np.arange(12),p)
        self.assertTrue(h['R@1'].all())
    def test_invalid_relevance(self):
        with self.assertRaises(ValueError):pair_hits(np.eye(4),np.eye(4),np.arange(4)+9,np.arange(4))
    def test_pair_indices_repeat(self):
        self.assertTrue(np.array_equal(pair_indices(100,20,3),pair_indices(100,20,3)))
        self.assertEqual(len(pair_indices(100,0,3)),0)
        self.assertEqual(len(np.unique(pair_indices(100,20,3))),20)
    def test_compare(self):
        a=[True,True,False,False];b=[True,False,True,False]
        x=compare_hits(a,b,repeats=40)
        self.assertEqual((x['repairs'],x['harms']),(1,1))
        self.assertAlmostEqual(x['delta_pp'],0)
    def test_method_controls(self):
        x=np.eye(4)
        self.assertEqual(method_setup('text_only',x,x,0)[2],0.)
        self.assertEqual(method_setup('joint',x,x,0)[2],1.)
        self.assertTrue(np.array_equal(method_setup('joint_caption',x,x,0)[3],x))
        self.assertEqual(method_setup('rosetta_zero',x,x,0)[0],'rosetta')
    def test_split_audit(self):
        d={'l_pair_ids':np.array(['a','b']),'e_pair_ids':np.array(['a','b']),
           'l_pool_ids':np.array(['c']),'e_pool_ids':np.array(['d']),
           'i_bank_ids':np.array(['e']),'e_bank_ids':np.array(['e']),
           'e_test_ids':np.array(['f']),'i_test_ids':np.array(['f'])}
        self.assertTrue(audit_ids(d))
        d['e_test_ids']=np.array(['e'])
        with self.assertRaises(ValueError):audit_ids(d)
    def test_select(self):
        features={'l_pair_ids':np.array(['a']),'l_pool_ids':np.array(['b']),
                  'e_test_ids':np.array(['z'])}
        tr,ids=select_texts(features,{('a',0):'a cat',('b',0):'a dog',('z',0):'a house'})
        self.assertEqual(tr['l_pair'],['a cat'])
        self.assertEqual(ids['e_test'],['z'])
    def test_unit(self):
        x=unit(np.eye(2))
        self.assertTrue(np.allclose(x,np.eye(2)))
        with self.assertRaises(ValueError):unit(np.arange(2))

if __name__=='__main__':unittest.main()