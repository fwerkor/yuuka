#!/usr/bin/env python3
"""Screen fixed-work bucket probing and original-space block reranking.

The teacher mass is only read for evaluation. Routing and reranking use Q/K
and the frozen learned router. The bounded pool samples all eligible history,
not just the most recent blocks in each bucket.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from train_trace_numpy import load, normalize


def candidates(q,k,pos,wq,wk,block,probes,per_bucket,pool,local=4):
    h,rows,_=q.shape;m=k.shape[1];group=h//k.shape[0]
    codes=np.repeat((normalize(k)@wk).argmax(-1),group,axis=0)
    probe=np.argsort(-(normalize(q)@wq),axis=-1,kind='stable')[...,:probes]
    encoded=np.sort(codes*(m+1)+np.arange(m),axis=-1)
    cur=pos.astype('i8')//block;first=np.maximum(cur-local+1,0)
    stop=probe*(m+1)+first[None,:,None]
    start=probe*(m+1)+1
    upper=np.stack([np.searchsorted(encoded[i],stop[i]) for i in range(h)])
    lower=np.stack([np.searchsorted(encoded[i],start[i]) for i in range(h)])
    counts=np.maximum(upper-lower,0);sampled=np.minimum(counts,pool)
    offsets=np.arange(pool)
    loc=lower[...,None]+offsets*np.maximum(counts[...,None]-1,0)//np.maximum(sampled[...,None]-1,1)
    # If only one sample is permitted, use the most recent eligible block.
    loc=np.where(sampled[...,None]==1,upper[...,None]-1,loc)
    raw=np.take_along_axis(encoded,loc.clip(0,m-1).reshape(h,-1),axis=-1).reshape(loc.shape)
    ids=raw%(m+1)
    valid=(offsets<sampled[...,None])&(raw//(m+1)==probe[...,None])&(ids>0)&(ids<first[None,:,None,None])
    ids=ids.reshape(h,rows,-1);valid=valid.reshape(h,rows,-1)
    # Chunk-free trace evaluation; production reranking must tile query rows.
    shared=k[np.arange(h)//group];scores=np.einsum('hqd,hqpd->hqp',q,shared[np.arange(h)[:,None,None],ids],optimize=True)
    scores=np.where(valid,scores,-np.inf)
    width=probes*per_bucket
    rank=np.argsort(-scores,axis=-1,kind='stable')[...,:width]
    return np.take_along_axis(ids,rank,axis=-1),np.take_along_axis(valid,rank,axis=-1),valid.sum(-1)


def evaluate(data,wq,wk,block,probes,per_bucket,pool,local=4):
    q,k,mass,pos=data;h,rows,m=mass.shape
    ids,valid,pool_count=candidates(q,k,pos,wq,wk,block,probes,per_bucket,pool,local)
    remote=(np.take_along_axis(mass,ids,axis=-1)*valid).sum(-1)
    cur=pos.astype('i8')//block;first=np.maximum(cur-local+1,0);ix=np.arange(m)
    common=(ix[None,:]==0)|((ix[None,:]>=first[:,None])&(ix[None,:]<=cur[:,None]))
    kept=remote+(mass*common).sum(-1);count=common.sum(-1)[None,:]+valid.sum(-1)
    oracle=(np.sort(mass,axis=-1)[...,::-1]*(ix[None,None,:]<count[...,None])).sum(-1)
    return {str(n):{'mass':float(kept[:,pos+1==n].mean()),'oracle':float(oracle[:,pos+1==n].mean()),'tokens':float(count[:,pos+1==n].mean()*block),'rerank_blocks':float(pool_count[:,pos+1==n].mean())} for n in (2048,8192,32768) if (pos+1==n).any()}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--holdout',type=Path,required=True);p.add_argument('--weights',type=Path,required=True);p.add_argument('--pools',type=int,nargs='+',default=[8,16,32,64]);a=p.parse_args()
    meta=json.loads((a.holdout/'meta.json').read_text());cfg=json.loads((a.weights/'config.json').read_text());rng=np.random.default_rng(cfg['seed']);group=meta['heads']//meta['kv_heads']
    for layer in meta['layers']:
        data=load(a.holdout/f'{layer:03}.npz')
        wk=(rng.standard_normal((meta['kv_heads'],meta['head_dim'],cfg['buckets']))/math.sqrt(meta['head_dim'])).astype('f4');wq=np.repeat(wk,group,axis=0)
        with np.load(a.weights/f'{layer:03}.npz') as f:
            learned=(f['query'],f['key'])
        for name,weights in [('random',(wq,wk)),('learned',learned)]:
            for pool in a.pools:
                result=evaluate(data,*weights,cfg['block'],cfg['probes'],cfg['per_bucket'],pool,cfg['local_blocks'])
                print(json.dumps({'layer':layer,'router':name,'pool':pool,'results':result}),flush=True)


if __name__=='__main__':main()
