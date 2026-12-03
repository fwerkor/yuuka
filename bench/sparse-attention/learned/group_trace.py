#!/usr/bin/env python3
"""Evaluate four-head shared candidate lists on real sampled Qwen3.6 traces.

Matches the bounded GPU IVF geometry. The trace provides one query position
per 512 tokens; sharing across 16 query rows must be assessed in full models.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from ivf_trace import fit_codebook, unit, uniform_ids, sample
from train_trace_numpy import load


def select(keys, books, q, first, exact, probes, pool, uniform):
    if first<=1:
        return np.empty(0,dtype=np.int64),0
    candidates=[uniform_ids(first,max(uniform,exact))]
    for raw,postings in books:
        scores=(q@raw.T).max(axis=0)
        ends=[np.searchsorted(ids,first) for ids in postings]
        rank=np.argsort(-np.where(np.array(ends)>0,scores,-np.inf),kind='stable')[:probes]
        for i in rank:
            if ends[i]:candidates.append(sample(postings[i][:ends[i]],pool))
    ids=np.unique(np.concatenate(candidates))
    scores=(q@keys[ids].T).max(axis=0)
    return ids[np.argsort(-scores,kind='stable')[:exact]],len(ids)


def evaluate(data, books, budget, block, probes, pool, uniform, share=4, local=4):
    q,k,mass,pos=data;h,rows,m=mass.shape;group=h//len(k)
    if group%share:raise ValueError('incompatible head grouping')
    indices=[]
    for keys,kvbooks in zip(k,books):
        tables=[]
        for centers,raw in kvbooks:
            code=(unit(keys)@centers.T).argmax(-1)
            tables.append((raw,[np.flatnonzero(code==i)[np.flatnonzero(code==i)>0] for i in range(len(centers))]))
        indices.append(tables)
    result={}
    for j,p in enumerate(pos.astype(int)):
        if p+1 not in (2048,8192,32768):continue
        cur=p//block;first=max(0,cur-local+1)
        common=np.unique(np.r_[0,np.arange(first,cur+1)])
        exact=budget//block-len(common)
        acc=[]
        for head in range(0,h,share):
            kv=head//group
            chosen,count=select(k[kv],indices[kv],q[head:head+share,j],first,exact,probes,pool,uniform)
            ids=np.r_[common,chosen]
            if len(ids)!=len(np.unique(ids)) or np.any(ids>cur):raise RuntimeError('causal or duplicate violation')
            actual=mass[head:head+share,j][:,ids].sum(-1)
            oracle=np.sort(mass[head:head+share,j,:cur+1].mean(0))[-len(ids):].sum()
            acc.append((actual.mean(),actual.min(),oracle,len(ids)*block,count))
        result[str(p+1)]=dict(zip(('mass','min_group_head_mass','shared_oracle','tokens','rerank_blocks'),map(float,np.mean(acc,axis=0))))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--train',type=Path,required=True);p.add_argument('--holdout',type=Path,nargs='+',required=True);p.add_argument('--probes',type=int,nargs='+',default=[8,16]);p.add_argument('--pool',type=int,nargs='+',default=[16,32]);p.add_argument('--budgets',type=int,nargs='+',default=[512,1024,2048]);a=p.parse_args()
    meta=json.loads((a.train/'meta.json').read_text())
    for path in a.holdout:
        other=json.loads((path/'meta.json').read_text())
        for field in ('head_dim','heads','kv_heads','layers','block'):
            if meta[field]!=other[field]:raise ValueError('trace layout mismatch')
    for layer in meta['layers']:
        _,keys,_,_=load(a.train/f'{layer:03}.npz')
        books=[[fit_codebook(k,64,2026+1009*t+17*layer+i) for t in range(2)] for i,k in enumerate(keys)]
        for path in a.holdout:
            data=load(path/f'{layer:03}.npz')
            for probes,pool in zip(a.probes,a.pool):
                for budget in a.budgets:
                    result=evaluate(data,books,budget,meta['block'],probes,pool,32)
                    print(json.dumps({'layer':layer,'dataset':path.name,'probes':probes,'pool':pool,'budget':budget,'results':result}),flush=True)

if __name__=='__main__':main()
