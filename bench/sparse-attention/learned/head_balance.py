#!/usr/bin/env python3
"""Compare head-balanced retrieval on packed real Qwen traces.

All ranking schemes use the same frozen IVF assignments and bounded pool.
Candidate scores are aggregated across four query heads. The exact teacher
mass is used only for scoring, never in selection. Choose schemes on the
training trace and report the two held-out traces separately.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from ivf_trace import unit, uniform_ids, sample, fit_codebook
from train_trace_numpy import load


def aggregate(scores, mode):
    if mode == 'max':
        return scores.max(axis=0)
    if mode == 'norm':
        return ((scores-scores.mean(axis=-1,keepdims=True)) /
                np.maximum(scores.std(axis=-1,keepdims=True),1e-6)).max(axis=0)
    if mode == 'relative':
        return (scores-scores.max(axis=-1,keepdims=True)).max(axis=0)
    if mode == 'mixture':
        logp=scores-scores.max(axis=-1,keepdims=True)
        p=np.exp(logp)
        return (p/p.sum(axis=-1,keepdims=True)).mean(axis=0)
    raise ValueError(mode)


def indexes(keys, books):
    result=[]
    for center,raw in books:
        code=(unit(keys)@center.T).argmax(-1)
        result.append((raw,[np.flatnonzero((code==b)&(np.arange(len(keys))>0)) for b in range(len(center))]))
    return result


def select(keys,index,q,first,exact,probe,pool,grid,bucket_mode,rank_mode):
    if first<=1:
        return np.empty(0,dtype=np.int64)
    candidates=[uniform_ids(first,max(grid,exact))]
    for raw,postings in index:
        ends=np.array([np.searchsorted(x,first) for x in postings])
        live=np.flatnonzero(ends)
        if live.size==0:continue
        scores=q@raw[live].T/np.sqrt(q.shape[-1])
        order=live[np.argsort(-aggregate(scores,bucket_mode),kind='stable')[:probe]]
        for i in order:candidates.append(sample(postings[i][:ends[i]],pool))
    ids=np.unique(np.concatenate(candidates))
    scores=q@keys[ids].T/np.sqrt(q.shape[-1])
    return ids[np.argsort(-aggregate(scores,rank_mode),kind='stable')[:exact]]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train',type=Path,required=True);p.add_argument('--holdout',type=Path,nargs='+',required=True)
    p.add_argument('--books',type=Path);p.add_argument('--budgets',type=int,nargs='+',default=[1024,2048])
    a=p.parse_args();meta=json.loads((a.train/'meta.json').read_text())
    for folder in a.holdout:
        other=json.loads((folder/'meta.json').read_text())
        for field in ('head_dim','heads','kv_heads','layers','block'):
            if other[field]!=meta[field]:raise ValueError('incompatible trace')
    block=meta['block'];group=meta['heads']//meta['kv_heads']
    modes=['max','norm','relative','mixture']
    pairs=[('max',m) for m in modes]+[(m,m) for m in modes[1:]]
    for layer in meta['layers']:
        _,keys,_,_=load(a.train/f'{layer:03}.npz')
        if a.books:
            shape=(meta['kv_heads'],2,64,meta['head_dim'])
            u=np.fromfile(a.books/f'{layer:03}-unit.f32',dtype='<f4').reshape(shape)
            r=np.fromfile(a.books/f'{layer:03}-raw.f32',dtype='<f4').reshape(shape)
            books=[list(zip(x,y)) for x,y in zip(u,r)]
        else:
            books=[[fit_codebook(k,64,2026+1009*t+17*layer+i) for t in range(2)] for i,k in enumerate(keys)]
        for folder in [a.train,*a.holdout]:
            q,k,mass,pos=load(folder/f'{layer:03}.npz')
            ix=[indexes(x,b) for x,b in zip(k,books)]
            results={}
            for bm,rm in pairs:
                for budget in a.budgets:
                    acc=[]
                    for j,p in enumerate(pos.astype(int)):
                        # Use all late-context sampled queries, not just the final row.
                        if p+1<8192:continue
                        cur=p//block;first=max(0,cur-3)
                        common=np.unique(np.r_[0,np.arange(first,cur+1)])
                        exact=budget//block-len(common)
                        for h in range(0,q.shape[0],4):
                            kv=h//group
                            ids=np.r_[common,select(k[kv],ix[kv],q[h:h+4,j],first,exact,16,32,128,bm,rm)]
                            m=mass[h:h+4,j][:,ids].sum(axis=-1)
                            acc.append((m.mean(),m.min()))
                    results[f'{bm}/{rm}/{budget}']=list(map(float,np.mean(acc,axis=0)))
            print(json.dumps(dict(layer=layer,dataset=folder.name,results=results)),flush=True)

if __name__=='__main__':main()
