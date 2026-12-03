#!/usr/bin/env python3
"""Train learned bucket routers on real Qwen traces; score a disjoint document."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from ira import Config, Router


def load(path):
    with np.load(path) as f:
        return tuple(torch.from_numpy(f[k].copy()).cuda().float() for k in ('query','key','mass','positions'))


def projections(router,q,k):
    d=q.shape[-1]
    q=F.normalize(q,dim=-1)*math.sqrt(d);k=F.normalize(k,dim=-1)*math.sqrt(d)
    return torch.einsum('hnd,hdc->hnc',q,router.query),torch.einsum('kmd,kdc->kmc',k,router.key)


def distill(router,data):
    q,k,mass,pos=data;cfg=router.cfg
    qlog,klog=projections(router,q,k)
    qprob=qlog.softmax(-1);kprob=(klog/.7).softmax(-1)
    pred=torch.einsum('hqc,hmc->hqm',qprob,kprob.repeat_interleave(router.group,0))
    block=torch.arange(k.size(1),device=q.device)
    allowed=(block[None,:]>0)&(block[None,:]<(pos.long()//cfg.block-cfg.local_blocks+1)[:,None])
    truth=mass*allowed
    weights=truth.sum(-1)
    pred=pred*allowed;pred=pred/pred.sum(-1,keepdim=True).clamp_min(1e-12)
    ce=-(truth*pred.clamp_min(1e-12).log()).sum()/weights.sum().clamp_min(1e-12)
    mean=kprob.mean(1)
    balance=(mean*(mean.clamp_min(1e-12).log()+math.log(cfg.buckets))).sum(-1).mean()
    entropy=-(kprob*kprob.clamp_min(1e-12).log()).sum(-1).mean()
    return ce+.2*balance+.05*entropy


@torch.no_grad()
def evaluate(router,data):
    q,k,mass,pos=data;cfg=router.cfg;h,rows,blocks=mass.shape
    qlog,klog=projections(router,q,k)
    codes=klog.argmax(-1).repeat_interleave(router.group,0)
    probes=qlog.topk(cfg.probes,dim=-1).indices
    ordered=(codes*(blocks+1)+torch.arange(blocks,device=q.device)).sort(-1).values.contiguous()
    cur=pos.long()//cfg.block;first=(cur-cfg.local_blocks+1).clamp_min(0)
    stop=probes*(blocks+1)+first[None,:,None]
    end=torch.searchsorted(ordered,stop.flatten(1).contiguous()).reshape_as(stop)
    loc=end[...,None]-torch.arange(1,cfg.per_bucket+1,device=q.device)
    selected=ordered.gather(-1,loc.clamp(0,blocks-1).flatten(1)).reshape_as(loc)
    ids=selected%(blocks+1)
    valid=(loc>=0)&(selected//(blocks+1)==probes[...,None])&(ids>0)&(ids<first[None,:,None,None])
    remote=(mass.gather(-1,ids.flatten(-2))*valid.flatten(-2)).sum(-1)
    block=torch.arange(blocks,device=q.device)
    common=(block[None,:]==0)|((block[None,:]>=first[:,None])&(block[None,:]<=cur[:,None]))
    retained=remote+(mass*common).sum(-1)
    count=common.sum(-1)[None,:]+valid.sum(dim=(-1,-2))
    # Same-count block oracle; all future blocks already have zero teacher mass.
    oracle=(mass.sort(-1,descending=True).values*(block[None,None,:]<count[...,None])).sum(-1)
    result={}
    for n in (2048,8192,32768):
        ix=torch.nonzero(pos.long()+1==n).flatten()
        if len(ix):
            result[str(n)]={'mass':retained[:,ix].mean().item(),'oracle':oracle[:,ix].mean().item(),'tokens':(count[:,ix].float().mean()*cfg.block).item()}
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--train',type=Path,required=True);p.add_argument('--holdout',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--steps',type=int,default=150);p.add_argument('--buckets',type=int,default=64);p.add_argument('--probes',type=int,default=8);p.add_argument('--per-bucket',type=int,default=3);p.add_argument('--seed',type=int,default=2026);a=p.parse_args()
    torch.manual_seed(a.seed);torch.set_float32_matmul_precision('high')
    meta=json.loads((a.train/'meta.json').read_text());other=json.loads((a.holdout/'meta.json').read_text())
    for k in ('head_dim','heads','kv_heads','layers','block'):
        if meta[k]!=other[k]:raise ValueError('incompatible heldout layout')
    cfg=Config(block=meta['block'],buckets=a.buckets,probes=a.probes,per_bucket=a.per_bucket)
    a.out.mkdir(parents=True,exist_ok=False)
    for layer in meta['layers']:
        train=load(a.train/f'{layer:03}.npz');held=load(a.holdout/f'{layer:03}.npz')
        r=Router(meta['heads'],meta['kv_heads'],meta['head_dim'],cfg).cuda();opt=torch.optim.AdamW(r.parameters(),lr=.003)
        baseline=evaluate(r,held)
        for step in range(a.steps):
            opt.zero_grad(set_to_none=True);loss=distill(r,train);loss.backward();torch.nn.utils.clip_grad_norm_(r.parameters(),1.);opt.step()
        print(json.dumps({'layer':layer,'loss':loss.item(),'baseline':baseline,'train':evaluate(r,train),'heldout':evaluate(r,held)}),flush=True)
        torch.save({'router':r.state_dict(),'config':vars(cfg)},a.out/f'{layer:03}.pt')


if __name__=='__main__':main()
