import unittest
import numpy as np
from ivf_trace import Index, fit_codebook

class IVFTest(unittest.TestCase):
    def test_bounded_causal_and_unique(self):
        rng=np.random.default_rng(4); k=rng.normal(size=(500,16)).astype('f4');q=k[7]
        books=[fit_codebook(k[:200],16,i) for i in (1,2)]
        a=Index(k,books)
        for first in (1,3,50,250,499):
            ids,c=a.select(q,first,20,4,8,4)
            self.assertTrue(np.all((ids>0)&(ids<first)))
            self.assertEqual(len(ids),len(np.unique(ids)))
            self.assertLessEqual(len(ids),20)
            self.assertLessEqual(c,2*4*8+4+20)
            other=k.copy();other[first:]=rng.normal(size=other[first:].shape).astype("f4")*20
            b=Index(other,books)
            ids2,c2=b.select(q,first,20,4,8,4)
            np.testing.assert_array_equal(ids,ids2)
            self.assertEqual(c,c2)

if __name__=='__main__':unittest.main()
