"""Frozen codebooks and shared four-head/query-tile sparse attention.

The first query row of each tile decides the remote blocks; the current and
local blocks remain causal-masked per row. Selection uses fixed codebooks,
causal posting-list binary searches, and bounded original-space reranking.
The reference never constructs a query-by-history score matrix.
"""
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class TileConfig:
    block: int = 32
    tile: int = 16
    buckets: int = 32
    tables: int = 2
    probes: int = 8
    pool: int = 16
    exact_blocks: int = 16
    local_blocks: int = 4
    uniform: int = 16
    share_heads: int = 4
    chunk_tiles: int = 8
    dense_prefix: int = 0
    streaming_backward: bool = False

    def __post_init__(self):
        if (min(v for name,v in vars(self).items() if name not in ('dense_prefix','streaming_backward')) <= 0
                or self.block % self.tile or self.probes > self.buckets
                or self.exact_blocks <= self.local_blocks
                or self.dense_prefix < 0 or self.dense_prefix % self.block):
            raise ValueError('invalid tile IVF configuration')

    @property
    def remote(self):
        return self.exact_blocks-self.local_blocks-1


def summaries(k, block):
    n = k.size(-2)
    x = F.pad(k.float(),(0,0,0,(-n)%block))
    return x.reshape(*k.shape[:2],-1,block,k.size(-1)).mean(-2)


@torch.no_grad()
def fit(keys, count, tables, seed=2026, steps=12):
    """keys: [kv_heads, observations, dimension], training documents only."""
    if keys.size(1)<count:
        raise ValueError('insufficient codebook samples')
    g=torch.Generator(device=keys.device).manual_seed(seed)
    unit=F.normalize(keys.float(),dim=-1)
    units,raws=[],[]
    for t in range(tables):
        ids=torch.randperm(keys.size(1),generator=g,device=keys.device)[:count]
        center=unit[:,ids].clone()
        for _ in range(steps):
            code=(unit@center.transpose(-1,-2)).argmax(-1)
            sums=torch.zeros_like(center).scatter_add_(1,code[...,None].expand_as(unit),unit)
            empty=sums.norm(dim=-1,keepdim=True)<1e-12
            reseed=unit[:,torch.randperm(keys.size(1),generator=g,device=keys.device)[:count]]
            center=F.normalize(torch.where(empty,reseed,sums),dim=-1)
        code=(unit@center.transpose(-1,-2)).argmax(-1)
        sums=torch.zeros_like(center).scatter_add_(1,code[...,None].expand_as(keys),keys.float())
        size=torch.zeros_like(center[...,:1]).scatter_add_(1,code[...,None],torch.ones_like(keys[...,:1]))
        raw=torch.where(size>0,sums/size.clamp_min(1),center*keys.norm(dim=-1).mean(-1)[:,None,None])
        units.append(center);raws.append(raw)
    return torch.stack(units,dim=1),torch.stack(raws,dim=1)


class TileIVF(nn.Module):
    def __init__(self, heads, kv_heads, dim, cfg=TileConfig()):
        super().__init__()
        if heads%kv_heads or (heads//kv_heads)%cfg.share_heads:
            raise ValueError('head sharing must divide GQA group')
        self.cfg=cfg;self.kv_heads=kv_heads;self.groups=heads//cfg.share_heads
        self.groups_per_kv=self.groups//kv_heads
        self.register_buffer('unit',torch.zeros(kv_heads,cfg.tables,cfg.buckets,dim))
        self.register_buffer('raw',torch.zeros_like(self.unit))

    @torch.no_grad()
    def calibrate(self, keys, seed=2026):
        unit,raw=fit(keys.to(self.unit.device),self.cfg.buckets,self.cfg.tables,seed)
        self.unit.copy_(unit);self.raw.copy_(raw)

    @torch.no_grad()
    def candidates(self,q,k,tile_begin=0):
        cfg=self.cfg
        b,h,n,d=q.shape
        if k.size(-2)!=n or k.size(1)!=self.kv_heads or h!=self.groups*cfg.share_heads:
            raise ValueError('reference requires full unpadded causal prefill')
        key=summaries(k,cfg.block);m=key.size(-2)
        key=key.repeat_interleave(self.groups_per_kv,dim=1)
        query=q.float().reshape(b,self.groups,cfg.share_heads,n,d)[:,:,:,tile_begin*cfg.tile::cfg.tile].transpose(2,3)
        tiles=query.size(2)
        current=torch.arange(tile_begin,tile_begin+tiles,device=q.device)*cfg.tile//cfg.block
        first=(current-cfg.local_blocks+1).clamp_min(0)
        blockids=torch.arange(m,device=q.device)
        bucket=torch.arange(cfg.buckets,device=q.device)
        pool_offsets=torch.arange(cfg.pool,device=q.device)
        unit=self.unit.repeat_interleave(self.groups_per_kv,0)
        raw=self.raw.repeat_interleave(self.groups_per_kv,0)
        pools=[]
        for t in range(cfg.tables):
            code=torch.einsum('bgmd,gcd->bgmc',key,unit[:,t]).argmax(-1)
            ordered=(code*(m+1)+blockids).sort(-1).values.contiguous()
            start=(bucket*(m+1)+1)[None,None,None,:].expand(b,self.groups,tiles,-1)
            stop=bucket[None,None,None,:]*(m+1)+first[None,None,:,None]
            stop=stop.expand_as(start)
            lo=torch.searchsorted(ordered,start.flatten(-2).contiguous()).reshape_as(start)
            hi=torch.searchsorted(ordered,stop.flatten(-2).contiguous()).reshape_as(stop)
            count=(hi-lo).clamp_min(0)
            # Each head may prefer a different block. Max over heads prevents
            # cancellation of distinct query directions within the group.
            scores=torch.einsum('bgqhd,gcd->bgqhc',query,raw[:,t]).amax(-2)
            probe=scores.masked_fill(count==0,-torch.inf).topk(cfg.probes,-1).indices
            lo=lo.gather(-1,probe);count=count.gather(-1,probe)
            sampled=count.clamp_max(cfg.pool)
            loc=lo[...,None]+pool_offsets*(count[...,None]-1).clamp_min(0)//(sampled[...,None]-1).clamp_min(1)
            picked=ordered.gather(-1,loc.clamp(0,m-1).flatten(-3)).reshape_as(loc)
            valid=(pool_offsets<sampled[...,None])&(picked//(m+1)==probe[...,None])
            ids=picked%(m+1)
            valid &= (ids>0)&(ids<first[None,None,:,None,None])
            pools.append(torch.where(valid,ids,m).flatten(-2))
        # Bounded arithmetic uniform sampling; no arange of the history.
        # Include enough uniform candidates to fill the exact remote budget.
        grid=max(cfg.uniform,cfg.remote)
        count=(first-1).clamp_min(0).clamp_max(grid)
        offsets=torch.arange(grid,device=q.device)
        ids=1+offsets[None,:]*(first[:,None]-2).clamp_min(0)//(count[:,None]-1).clamp_min(1)
        ids=torch.where(offsets[None,:]<count[:,None],ids,m)
        pools.append(ids[None,None].expand(b,self.groups,-1,-1))
        pool=torch.cat(pools,dim=-1).sort(-1).values
        duplicate=F.pad(pool[...,1:]==pool[...,:-1],(1,0),value=False)
        valid=(pool<m)&~duplicate
        remote=[]
        if cfg.remote:
            for start in range(0,tiles,cfg.chunk_tiles):
                end=min(tiles,start+cfg.chunk_tiles);p=pool[:,:,start:end];ok=valid[:,:,start:end]
                gathered=key.gather(2,p.clamp_max(m-1).flatten(-2)[...,None].expand(-1,-1,-1,d)).reshape(*p.shape,d)
                scores=torch.einsum('bgqhd,bgqpd->bgqhp',query[:,:,start:end],gathered).amax(-2)
                rank=scores.masked_fill(~ok,-torch.inf).topk(cfg.remote,-1).indices
                r=p.gather(-1,rank);r=torch.where(ok.gather(-1,rank),r,-1)
                remote.append(r)
            remote=torch.cat(remote,dim=2)
        else:
            remote=pool[...,:0]
        local=current[:,None]-torch.arange(cfg.local_blocks,device=q.device)
        sink=torch.where(first>0,0,-1)[:,None]
        common=torch.cat((sink,local),-1)[None,None].expand(b,self.groups,-1,-1)
        return torch.cat((common,remote),dim=-1)

    def forward(self,q,k,v,scale=None):
        cfg=self.cfg;b,h,n,d=q.shape;g=self.groups
        prefix=min(n,cfg.dense_prefix)
        dense=None
        if prefix:
            dense=F.scaled_dot_product_attention(q[:,:,:prefix],k[:,:,:prefix],v[:,:,:prefix],
                    is_causal=True,enable_gqa=True,scale=scale)
            if prefix==n:return dense
        begin=prefix//cfg.tile
        blocks=self.candidates(q,k,begin)
        if cfg.streaming_backward or prefix:
            from streaming_ivf import sparse_attention_streaming
            tail=sparse_attention_streaming(q,k,v,blocks,scale,cfg,begin)
            return torch.cat((dense,tail),dim=-2) if dense is not None else tail
        t=blocks.size(2);width=cfg.exact_blocks*cfg.block
        idx=blocks[...,None]*cfg.block+torch.arange(cfg.block,device=q.device)
        valid=(idx>=0)&(idx<n)
        idx=idx.flatten(-2).clamp(0,n-1);valid=valid.flatten(-2)
        k=k.repeat_interleave(self.groups_per_kv,1);v=v.repeat_interleave(self.groups_per_kv,1)
        q=F.pad(q,(0,0,0,t*cfg.tile-n)).reshape(b,g,cfg.share_heads,t,cfg.tile,d).transpose(2,3)
        parts=[]
        for start in range(0,t,cfg.chunk_tiles):
            end=min(t,start+cfg.chunk_tiles);r=end-start
            ix=idx[:,:,start:end]
            flat=ix.flatten(-2)[...,None].expand(-1,-1,-1,d)
            kk=k.gather(2,flat).reshape(b*g*r,1,width,d)
            vv=v.gather(2,flat).reshape(b*g*r,1,width,d)
            qq=q[:,:,start:end].reshape(b*g*r,cfg.share_heads,cfg.tile,d)
            pos=torch.arange(start*cfg.tile,end*cfg.tile,device=q.device).reshape(r,cfg.tile)
            pos=pos.clamp_max(n-1)
            mask=valid[:,:,start:end,None,:]&(ix[:,:,:,None,:]<=pos[None,None,:,:,None])
            mask=mask.reshape(b*g*r,1,cfg.tile,width)
            # Reuse the gathered KV block list across all rows and heads.
            out=F.scaled_dot_product_attention(qq,kk,vv,attn_mask=mask,
                scale=scale,enable_gqa=True)
            parts.append(out.reshape(b,g,r,cfg.share_heads,cfg.tile,d))
        return torch.cat(parts,2).transpose(2,3).reshape(b,h,t*cfg.tile,d)[:,:,:n]
