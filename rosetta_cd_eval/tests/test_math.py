"""Small CPU tests with no GPU/model downloads."""
import unittest
import numpy as np
from pathlib import Path
import importlib.util

PATH=Path(__file__).resolve().parents[1]/'evaluate_cd.py'

class TestComposedMap(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # The file imports existing repo modules; tests are run from a checked-out repo.
        spec=importlib.util.spec_from_file_location('cd_eval',PATH)
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        cls.m=module

    def test_composable_cosine(self):
        rng=np.random.default_rng(3)
        d=9
        wa=np.linalg.qr(rng.normal(size=(d,d)))[0]
        wb=np.linalg.qr(rng.normal(size=(d,d)))[0]
        a=self.m.unit(rng.normal(size=(17,d)))
        b=self.m.unit(rng.normal(size=(21,d)))
        c=self.m.compose_orthogonal(wa,wb)
        direct=(a@wa)@(b@wb).T
        composed=(a@c)@b.T
        np.testing.assert_allclose(direct,composed,rtol=0,atol=1e-12)

    def test_csls_valid(self):
        x=np.eye(4)
        s=self.m.csls_scores(x,x,k=2)
        np.testing.assert_array_equal(s.argmax(1),np.arange(4))

    def test_nonorthogonal_rejected(self):
        with self.assertRaises(ValueError):
            self.m.compose_orthogonal(np.eye(4)*2,np.eye(4))

if __name__=='__main__':unittest.main()
