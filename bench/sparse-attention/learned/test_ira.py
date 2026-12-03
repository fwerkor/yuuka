import unittest
import torch
from ira import Config, Router, dense_attention, sparse_attention


class IRATest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)
        self.q=torch.randn(2,4,63,8)
        self.k=torch.randn(2,2,63,8)
        self.v=torch.randn(2,2,63,8)
        self.router=Router(4,2,8,Config(block=4,buckets=8,probes=2,per_bucket=2,local_blocks=2))

    def test_indices(self):
        idx,mask=self.router.candidates(self.q,self.k)
        self.assertEqual(idx.shape[-1],self.router.cfg.max_tokens)
        for i in range(63):
            for row in idx[:,:,i][mask[:,:,i]].split(1):
                self.assertLessEqual(int(row.max()),i)
        for i in range(63):
            for b in range(2):
                for h in range(4):
                    ids=idx[b,h,i][mask[b,h,i]]
                    self.assertEqual(len(ids.unique()),len(ids))
                    self.assertIn(i,ids.tolist())

    def test_causal(self):
        out=sparse_attention(self.q,self.k,self.v,self.router)
        k=self.k.clone();v=self.v.clone();k[:,:,29:]=torch.randn_like(k[:,:,29:])*100;v[:,:,29:]*=100
        torch.testing.assert_close(out[:,:,:29],sparse_attention(self.q,k,v,self.router)[:,:,:29])

    def test_dense_limit(self):
        router=Router(4,2,8,Config(block=4,buckets=8,probes=2,local_blocks=16))
        torch.testing.assert_close(sparse_attention(self.q,self.k,self.v,router),dense_attention(self.q,self.k,self.v),atol=1e-6,rtol=1e-5)

    def test_distill_gradient(self):
        loss=self.router.distill(self.q,self.k)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        for x in self.router.parameters():
            self.assertTrue(torch.isfinite(x.grad).all())
            self.assertGreater(x.grad.abs().sum().item(),0.)

    def test_sparse_gradient(self):
        q=self.q.requires_grad_();k=self.k.requires_grad_();v=self.v.requires_grad_()
        sparse_attention(q,k,v,self.router).square().mean().backward()
        for x in (q,k,v):
            self.assertTrue(torch.isfinite(x.grad).all())
            self.assertGreater(x.grad.abs().sum().item(),0.)


if __name__=='__main__':
    unittest.main()
