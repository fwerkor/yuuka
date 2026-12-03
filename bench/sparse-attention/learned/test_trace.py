import unittest
import numpy as np
import torch

from ira import Config, Router
from train_trace import distill
from train_trace_numpy import objective, normalize
from rerank_trace import candidates, evaluate


class TraceTest(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(17)
        self.q=rng.normal(size=(4,5,8)).astype('f4')
        self.k=rng.normal(size=(2,10,8)).astype('f4')
        self.pos=np.array([127,159,191,255,319],dtype='f4')
        self.mass=rng.uniform(size=(4,5,10)).astype('f4')
        self.mass*=np.arange(10)[None,None,:]<=self.pos[None,:,None]//32
        self.mass/=self.mass.sum(-1,keepdims=True)
        self.router=Router(4,2,8,Config(block=32,buckets=8,probes=3,per_bucket=2))

    def test_cpu_gradient_matches_autograd(self):
        r=self.router
        data=tuple(torch.from_numpy(x) for x in (self.q,self.k,self.mass,self.pos))
        loss=distill(r,data);loss.backward()
        actual,dq,dk=objective(normalize(self.q),normalize(self.k),self.mass,self.pos,r.query.detach().numpy(),r.key.detach().numpy(),32)
        np.testing.assert_allclose(actual,loss.item(),rtol=1e-5)
        np.testing.assert_allclose(dq,r.query.grad.numpy(),atol=1e-6)
        np.testing.assert_allclose(dk,r.key.grad.numpy(),atol=1e-6)

    def test_rerank_is_causal_bounded_and_unique(self):
        r=self.router;wq=r.query.detach().numpy();wk=r.key.detach().numpy()
        ids,valid,count=candidates(self.q,self.k,self.pos,wq,wk,32,3,2,4,local=2)
        self.assertLessEqual(ids.shape[-1],6)
        self.assertTrue(np.all(count<=12))
        for h in range(ids.shape[0]):
            for i,p in enumerate(self.pos):
                chosen=ids[h,i,valid[h,i]]
                self.assertEqual(len(chosen),len(np.unique(chosen)))
                self.assertTrue(np.all(chosen>0))
                self.assertTrue(np.all(chosen<int(p)//32-1))
        # Future keys cannot change earlier causal results.
        k=self.k.copy();k[:,5:]*=100
        other,mask,_=candidates(self.q,k,self.pos,wq,wk,32,3,2,4,local=2)
        for i,p in enumerate(self.pos):
            if p>=5*32:continue
            for h in range(ids.shape[0]):
                np.testing.assert_array_equal(ids[h,i,valid[h,i]],other[h,i,mask[h,i]])


if __name__=='__main__':unittest.main()
