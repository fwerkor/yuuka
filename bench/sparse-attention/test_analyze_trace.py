import unittest
import numpy as np
from analyze_trace import block_index, measure, semantic_blocks


class AnalysisTest(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(7)
        self.k=rng.normal(size=(1024,16)).astype('f4')
        self.v=rng.normal(size=(1024,8)).astype('f4')
        self.q=rng.normal(size=(4,16)).astype('f4')

    def test_partition(self):
        ids=np.arange(13,1023)
        b=semantic_blocks(self.k,ids,32)
        self.assertTrue(all(0<len(x)<=32 for x in b))
        np.testing.assert_array_equal(np.sort(np.concatenate(b)),ids)

    def test_dense_limit(self):
        for method in ('quest','contiguous','semantic'):
            mass,err,corr,cert,fraction,_,oracle=measure(self.q,self.k,self.v,1024,16,32,method)
            np.testing.assert_allclose(mass,1,atol=1e-6)
            np.testing.assert_allclose(err,0,atol=1e-5)
            np.testing.assert_allclose(corr,0,atol=1e-5)
            np.testing.assert_allclose(cert,1)
            self.assertEqual(fraction,1)

    def test_certification_and_oracle(self):
        for method in ('quest','contiguous','semantic'):
            mass,_,_,cert,fraction,_,oracle=measure(self.q,self.k,self.v,128,16,32,method)
            self.assertTrue(np.all(cert<=mass+1e-6))
            self.assertTrue(np.all(oracle>=mass-1e-6))
            self.assertLessEqual(fraction,128/1024)

    def test_identical_keys_compression(self):
        k=np.repeat(self.k[:1],len(self.k),axis=0)
        mass,err,corr,cert,_,_,_=measure(self.q,k,self.v,128,16,32,'semantic')
        self.assertTrue(np.all(err>0))
        np.testing.assert_allclose(corr,0,atol=2e-5)
        np.testing.assert_allclose(cert,mass,atol=1e-6)


if __name__=='__main__':
    unittest.main()
