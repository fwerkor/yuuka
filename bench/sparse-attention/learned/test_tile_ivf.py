import unittest
import torch
from torch.nn import functional as F
from tile_ivf import TileConfig,TileIVF

class TileTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.q=torch.randn(2,8,95,16)
        self.k=torch.randn(2,2,95,16)
        self.v=torch.randn_like(self.k)
        self.cfg=TileConfig(block=8,tile=4,buckets=4,tables=2,probes=2,pool=3,exact_blocks=7,local_blocks=2,uniform=4,share_heads=4)
        self.r=TileIVF(8,2,16,self.cfg)
        self.r.calibrate(torch.randn(2,100,16))

    def test_causal_and_unique(self):
        ids=self.r.candidates(self.q,self.k)
        for i in range(ids.size(2)):
            for b in range(2):
                for g in range(2):
                    row=ids[b,g,i];row=row[row>=0]
                    self.assertEqual(row.unique().numel(),row.numel())
                    self.assertLessEqual(int(row.max()),i*4//8)
                    self.assertIn(i*4//8,row.tolist())
        out=self.r(self.q,self.k,self.v)
        k=self.k.clone();v=self.v.clone();q=self.q.clone()
        k[:,:,37:]=torch.randn_like(k[:,:,37:])*20
        v[:,:,37:]=torch.randn_like(v[:,:,37:])*20
        q[:,:,37:]=torch.randn_like(q[:,:,37:])*20
        torch.testing.assert_close(out[:,:,:37],self.r(q,k,v)[:,:,:37],atol=1e-6,rtol=1e-5)

    def test_dense_limit(self):
        cfg=TileConfig(block=8,tile=4,buckets=4,tables=1,probes=2,pool=3,exact_blocks=16,local_blocks=15,uniform=4)
        r=TileIVF(8,2,16,cfg)
        r.calibrate(torch.randn(2,100,16))
        expected=F.scaled_dot_product_attention(self.q,self.k,self.v,is_causal=True,enable_gqa=True)
        torch.testing.assert_close(r(self.q,self.k,self.v),expected,atol=2e-6,rtol=1e-5)

    def test_gradients(self):
        q=self.q.requires_grad_();k=self.k.requires_grad_();v=self.v.requires_grad_()
        self.r(q,k,v).square().mean().backward()
        for x in (q,k,v):
            self.assertTrue(torch.isfinite(x.grad).all())
            self.assertGreater(x.grad.abs().sum().item(),0.)

if __name__=='__main__':unittest.main()


class StreamingTileTest(unittest.TestCase):
    def test_forward_and_gradient_parity(self):
        torch.manual_seed(123)
        cfg=TileConfig(block=8,tile=4,buckets=4,tables=2,probes=2,pool=3,exact_blocks=7,local_blocks=2,uniform=4,chunk_tiles=3)
        r=TileIVF(16,2,16,cfg)
        r.calibrate(torch.randn(2,100,16))
        inputs=[torch.randn(2,16,95,16),torch.randn(2,2,95,16),torch.randn(2,2,95,16)]
        ref=[x.clone().requires_grad_() for x in inputs]
        actual=[x.clone().requires_grad_() for x in inputs]
        upstream=torch.randn_like(inputs[0])
        out=r(*ref);out.backward(upstream)
        from dataclasses import replace
        r.cfg=replace(cfg,streaming_backward=True)
        y=r(*actual);y.backward(upstream)
        torch.testing.assert_close(y,out,atol=2e-6,rtol=1e-5)
        for a,b in zip(actual,ref):
            torch.testing.assert_close(a.grad,b.grad,atol=3e-5,rtol=1e-4)

    def test_hybrid_causal_and_gradient(self):
        torch.manual_seed(124)
        cfg=TileConfig(block=8,tile=4,buckets=4,tables=2,probes=2,pool=3,exact_blocks=7,local_blocks=2,uniform=4,chunk_tiles=3,dense_prefix=32,streaming_backward=True)
        r=TileIVF(8,2,16,cfg)
        r.calibrate(torch.randn(2,100,16))
        q=torch.randn(1,8,95,16,requires_grad=True)
        k=torch.randn(1,2,95,16,requires_grad=True)
        v=torch.randn_like(k,requires_grad=True)
        y=r(q,k,v)
        dense=F.scaled_dot_product_attention(q[:,:,:32],k[:,:,:32],v[:,:,:32],is_causal=True,enable_gqa=True)
        torch.testing.assert_close(y[:,:,:32],dense)
        y.square().mean().backward()
        for x in (q,k,v):
            self.assertTrue(torch.isfinite(x.grad).all())
        with torch.no_grad():
            altered=[x.detach().clone() for x in (q,k,v)]
            for x in altered:x[:,:,69:]=torch.randn_like(x[:,:,69:])*20
            torch.testing.assert_close(y[:,:,:69],r(*altered)[:,:,:69],atol=2e-6,rtol=1e-5)
