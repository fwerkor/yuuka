"""Trainable content-routed sparse GQA; research implementation, not SubQ's code.

Prefill uses sort/search over causal blocks (O(n log n)) instead of an n*n
selection matrix. Dense teacher scores exist only in router distillation.
"""
import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Config:
    block: int = 16
    buckets: int = 16
    probes: int = 4
    per_bucket: int = 2
    local_blocks: int = 4
    chunk: int = 32

    def __post_init__(self):
        if min(self.block, self.buckets, self.probes, self.per_bucket,
               self.local_blocks, self.chunk) < 1 or self.probes > self.buckets:
            raise ValueError('invalid sparse routing configuration')

    @property
    def max_tokens(self):
        return self.block * (1 + self.local_blocks + self.probes * self.per_bucket)


class Router(nn.Module):
    def __init__(self, heads, kv_heads, dim, cfg=Config()):
        super().__init__()
        if heads % kv_heads:
            raise ValueError('invalid GQA geometry')
        self.cfg, self.group = cfg, heads // kv_heads
        self.key = nn.Parameter(torch.randn(kv_heads, dim, cfg.buckets) / math.sqrt(dim))
        self.query = nn.Parameter(self.key.detach().repeat_interleave(self.group, 0).clone())

    def projections(self, q, k):
        n = k.size(-2)
        block = self.cfg.block
        pad = (-n) % block
        kp = F.pad(k.float(), (0, 0, 0, pad)).reshape(*k.shape[:2], -1, block, k.size(-1)).sum(-2)
        # Final incomplete block is never a remote candidate until complete.
        kp = F.normalize(kp, dim=-1) * math.sqrt(k.size(-1))
        qp = F.normalize(q.float(), dim=-1) * math.sqrt(q.size(-1))
        return torch.einsum('bhnd,hdc->bhnc', qp, self.query), torch.einsum('bkmd,kdc->bkmc', kp, self.key)

    def distill(self, q, k, stride=8):
        """Match teacher's remote-block mass using trainable soft bucket assignments."""
        cfg = self.cfg
        q, k = q.detach(), k.detach()
        n = k.size(-2)
        positions = torch.arange(0, n, stride, device=q.device)
        qs = q[:, :, positions, :]
        qlog, klog = self.projections(qs, k)
        pkey = (klog / .7).softmax(-1)
        pquery = qlog.softmax(-1)
        proxy = torch.einsum('bhqc,bhmc->bhqm', pquery, pkey.repeat_interleave(self.group, 1))
        # Every allowed remote block is complete and precedes the local window.
        block_ids = torch.arange(klog.size(-2), device=q.device)
        first_local = positions // cfg.block - cfg.local_blocks + 1
        allowed = (block_ids[None, :] > 0) & (block_ids[None, :] < first_local[:, None])
        valid = allowed.any(-1)
        if not bool(valid.any()):
            return (qlog.sum() + klog.sum()) * 0
        with torch.no_grad():
            score = torch.einsum('bhqd,bhnd->bhqn', qs.float(), k.float().repeat_interleave(self.group, 1)) / math.sqrt(k.size(-1))
            token_block = torch.arange(n, device=q.device) // cfg.block
            remote = allowed[:, token_block]
            # Select only queries with an eligible remote block; no all-masked softmax.
            prob = score[:, :, valid, :].masked_fill(~remote[valid], -torch.inf).softmax(-1)
            teacher = F.pad(prob, (0, (-n) % cfg.block)).reshape(*prob.shape[:-1], -1, cfg.block).sum(-1)
        eligible = allowed[valid]
        pred = proxy[:, :, valid, :].masked_fill(~eligible, 0.)
        pred = pred / pred.sum(-1, keepdim=True).clamp_min(1e-12)
        ce = -(teacher * pred.clamp_min(1e-12).log()).sum(-1).mean()
        mean_key = pkey.mean(dim=(0, 2))
        balance = (mean_key * (mean_key.clamp_min(1e-12).log() + math.log(cfg.buckets))).sum(-1).mean()
        entropy = -(pkey * pkey.clamp_min(1e-12).log()).sum(-1).mean()
        return ce + .2 * balance + .05 * entropy

    @torch.no_grad()
    def candidates(self, q, k):
        """Return fixed-width causal token indices and validity mask.

        Per sequence: sort block assignments by (bucket, block position), then
        use binary search for the preceding fixed number of blocks per probe.
        No query-by-history score array is computed here.
        """
        cfg = self.cfg
        n = k.size(-2)
        if q.size(-2) != n:
            raise ValueError('reference prefill requires matching Q/K sequence lengths')
        qlog, klog = self.projections(q, k)
        codes = klog.argmax(-1).repeat_interleave(self.group, 1)
        probes = qlog.topk(cfg.probes, dim=-1).indices
        m = codes.size(-1)
        positions = torch.arange(n, device=q.device)
        current = positions // cfg.block
        first_local = (current - cfg.local_blocks + 1).clamp_min(0)
        block_ids = torch.arange(m, device=q.device)
        encoded = (codes * (m + 1) + block_ids).sort(-1).values.contiguous()
        stop = probes * (m + 1) + first_local[None, None, :, None]
        end = torch.searchsorted(encoded, stop.flatten(-2).contiguous()).reshape_as(stop)
        offsets = torch.arange(1, cfg.per_bucket + 1, device=q.device)
        loc = end[..., None] - offsets
        gathered = encoded.gather(-1, loc.clamp(0, m-1).flatten(-3)).reshape_as(loc)
        blocks = gathered % (m + 1)
        valid = (loc >= 0) & (gathered // (m+1) == probes[..., None]) & (blocks > 0) & (blocks < first_local[None, None, :, None, None])
        remote = torch.where(valid, blocks, -1).flatten(-2)
        local = current[:, None] - torch.arange(cfg.local_blocks, device=q.device)
        sink = torch.where(first_local > 0, 0, -1)[:, None]
        common = torch.cat((sink, local), -1)[None, None].expand(*remote.shape[:2], -1, -1)
        chosen = torch.cat((common, remote), -1)
        tokens = chosen[..., None] * cfg.block + torch.arange(cfg.block, device=q.device)
        ok = (chosen[..., None] >= 0) & (tokens <= positions[None,None,:,None,None]) & (tokens < n)
        return tokens.flatten(-2).clamp(0,n-1), ok.flatten(-2)


def sparse_attention(q, k, v, router, scale=None):
    """Ordinary exact softmax over selected tokens; no dense fallback here."""
    b, h, n, d = q.shape
    scale = scale if scale is not None else d**-.5
    idx, mask = router.candidates(q, k)
    k = k.repeat_interleave(router.group, 1)
    v = v.repeat_interleave(router.group, 1)
    outputs = []
    for start in range(0, n, router.cfg.chunk):
        end = min(n, start + router.cfg.chunk)
        ix = idx[:, :, start:end]
        r, width = ix.shape[-2:]
        flat = ix.flatten(-2)[..., None].expand(-1, -1, -1, d)
        kk = k.gather(2, flat).reshape(b,h,r,width,d)
        vv = v.gather(2, flat).reshape(b,h,r,width,d)
        score = torch.einsum('bhqd,bhqsd->bhqs', q[:,:,start:end].float(),kk.float()) * scale
        prob = score.masked_fill(~mask[:,:,start:end],-torch.inf).softmax(-1).to(vv.dtype)
        outputs.append(torch.einsum('bhqs,bhqsd->bhqd',prob,vv))
    return torch.cat(outputs, dim=2)


def dense_attention(q,k,v):
    return F.scaled_dot_product_attention(q,k,v,is_causal=True,enable_gqa=True)
