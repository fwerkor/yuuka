"""Memory-bounded autograd for exact attention over selected IRA blocks.

Save original Q/K/V and compact block IDs, not per-tile gathered K/V. Each
backward chunk recomputes only its own SDPA and scatters gradients into FP32
accumulators. Selection is discrete and held fixed during backward.
"""
import torch
from torch.nn import functional as F


def _chunk(q,k,v,blocks,cfg,begin,offset,end):
    b,h,n,d=q.shape
    kv=k.size(1)
    g=h//cfg.share_heads
    r=end-offset
    width=blocks.size(-1)*cfg.block
    start=(begin+offset)*cfg.tile
    stop=min(n,(begin+end)*cfg.tile)
    qq=F.pad(q[:,:,start:stop],(0,0,0,r*cfg.tile-stop+start))
    qq=qq.reshape(b,g,cfg.share_heads,r,cfg.tile,d).transpose(2,3).reshape(b*g*r,cfg.share_heads,cfg.tile,d)
    pos=blocks[:,:,offset:end,:,None]*cfg.block+torch.arange(cfg.block,device=q.device)
    pos=pos.flatten(-2)
    valid=(pos>=0)&(pos<n)
    rows=torch.arange(start,start+r*cfg.tile,device=q.device).reshape(r,cfg.tile).clamp_max(n-1)
    mask=valid[:,:,:,None,:]&(pos[:,:,:,None,:]<=rows[None,None,:,:,None])
    mask=mask.reshape(b*g*r,1,cfg.tile,width)
    group=torch.arange(g,device=q.device)//(g//kv)
    base=(torch.arange(b,device=q.device)[:,None]*kv+group[None,:])*n
    ix=(base[:,:,None,None]+pos.clamp(0,n-1)).reshape(-1)
    kk=k.reshape(b*kv*n,d).index_select(0,ix).reshape(b*g*r,1,width,d)
    vv=v.reshape(b*kv*n,d).index_select(0,ix).reshape(b*g*r,1,width,d)
    return qq,kk,vv,mask,ix,start,stop


def _restore(x,b,h,r,cfg,d,rows):
    g=h//cfg.share_heads
    return x.reshape(b,g,r,cfg.share_heads,cfg.tile,d).transpose(2,3).reshape(b,h,r*cfg.tile,d)[:,:,:rows]


class _StreamingAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx,q,k,v,blocks,scale,cfg,begin):
        ctx.save_for_backward(q,k,v,blocks)
        ctx.scale,ctx.cfg,ctx.begin=scale,cfg,begin
        b,h,n,d=q.shape
        qstart=begin*cfg.tile
        output=torch.empty((b,h,n-qstart,d),device=q.device,dtype=q.dtype)
        for offset in range(0,blocks.size(2),cfg.chunk_tiles):
            end=min(blocks.size(2),offset+cfg.chunk_tiles)
            qq,kk,vv,mask,_,start,stop=_chunk(q,k,v,blocks,cfg,begin,offset,end)
            result=F.scaled_dot_product_attention(qq,kk,vv,attn_mask=mask,enable_gqa=True,scale=scale)
            output[:,:,start-qstart:stop-qstart]=_restore(result,b,h,end-offset,cfg,d,stop-start)
        return output

    @staticmethod
    def backward(ctx,grad):
        q,k,v,blocks=ctx.saved_tensors
        cfg,begin,scale=ctx.cfg,ctx.begin,ctx.scale
        b,h,n,d=q.shape
        kv=k.size(1)
        qstart=begin*cfg.tile
        dq=torch.zeros_like(q)
        dk=torch.zeros((b*kv*n,d),device=k.device,dtype=torch.float32)
        dv=torch.zeros_like(dk)
        for offset in range(0,blocks.size(2),cfg.chunk_tiles):
            end=min(blocks.size(2),offset+cfg.chunk_tiles)
            qq,kk,vv,mask,ix,start,stop=_chunk(q,k,v,blocks,cfg,begin,offset,end)
            r=end-offset
            dy=F.pad(grad[:,:,start-qstart:stop-qstart],(0,0,0,r*cfg.tile-stop+start))
            dy=dy.reshape(b,h//cfg.share_heads,cfg.share_heads,r,cfg.tile,d).transpose(2,3).reshape_as(qq)
            with torch.enable_grad():
                qq=qq.detach().requires_grad_(True)
                kk=kk.detach().requires_grad_(True)
                vv=vv.detach().requires_grad_(True)
                out=F.scaled_dot_product_attention(qq,kk,vv,attn_mask=mask,enable_gqa=True,scale=scale)
                gq,gk,gv=torch.autograd.grad(out,(qq,kk,vv),dy)
            dq[:,:,start:stop]=_restore(gq,b,h,r,cfg,d,stop-start)
            dk.index_add_(0,ix,gk.reshape(-1,d).float())
            dv.index_add_(0,ix,gv.reshape(-1,d).float())
        return dq,dk.reshape_as(k).to(k.dtype),dv.reshape_as(v).to(v.dtype),None,None,None,None


def sparse_attention_streaming(q,k,v,blocks,scale,cfg,begin):
    return _StreamingAttention.apply(q,k,v,blocks,scale,cfg,begin)
