#!/usr/bin/env python3
"""Bounded, causal content index with spherical codebooks and centroid rerank.

Fit codebooks on training documents only; held-out keys are assigned using
frozen codebooks. Every query probes nonempty causal buckets, and samples a
bounded number of candidates spanning each posting list. No teacher scores
are used in selection. Full centroid scan is an offline upper control, not a
subquadratic algorithm.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from train_trace_numpy import load


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def fit_codebook(keys, count, seed, steps=15):
    """Spherical k-means; empty centers are deterministically reseeded."""
    rng = np.random.default_rng(seed)
    x = unit(keys)
    center = x[rng.choice(len(x), count, replace=False)].copy()
    for _ in range(steps):
        assigned = (x @ center.T).argmax(-1)
        sums = np.zeros_like(center)
        np.add.at(sums, assigned, x)
        empty = np.bincount(assigned, minlength=count) == 0
        sums[empty] = x[rng.choice(len(x), empty.sum(), replace=False)]
        center = unit(sums)
    labels = (x @ center.T).argmax(-1)
    # Raw K means estimate original-space logits, not cosine similarity.
    raw = np.zeros_like(center)
    np.add.at(raw, labels, keys)
    counts = np.bincount(labels, minlength=count)
    raw /= np.maximum(counts[:, None], 1)
    raw[counts == 0] = center[counts == 0] * np.mean(np.linalg.norm(keys, axis=-1))
    return center, raw


def sample(ids, limit):
    if len(ids) <= limit:
        return ids
    return ids[np.linspace(0, len(ids)-1, limit, dtype=np.int64)]


def uniform_ids(first, limit):
    return np.linspace(1, first-1, min(first-1,limit), dtype=np.int64)


class Index:
    def __init__(self, keys, books):
        self.keys = keys
        x = unit(keys)
        self.tables = []
        for centers, raw in books:
            code = (x @ centers.T).argmax(-1)
            postings = [np.flatnonzero(code == i) for i in range(len(centers))]
            self.tables.append((raw, postings))

    def select(self, q, first, exact, probes, pool, uniform):
        # Only complete remote blocks strictly before first_local and after sink.
        if first <= 1:
            return np.empty(0,dtype=np.int64), 0
        selected = [uniform_ids(first,uniform)] if uniform else []
        for centers, postings in self.tables:
            # All codebook scores/counts are bounded by the fixed bucket count.
            bounds = [(np.searchsorted(ids,1), np.searchsorted(ids,first)) for ids in postings]
            scores = q @ centers.T
            available = np.array([r>l for l,r in bounds])
            order = np.argsort(-np.where(available,scores,-np.inf),kind='stable')[:probes]
            for i in order:
                l,r = bounds[i]
                if r>l:
                    selected.append(sample(postings[i][l:r],pool))
        ids = np.unique(np.concatenate(selected)) if selected else np.empty(0,dtype=np.int64)
        # Equal-work control: supplement small pools by a fixed uniform grid.
        if len(ids)<exact:
            ids = np.unique(np.r_[ids,uniform_ids(first,exact)])
        score = self.keys[ids] @ q
        order = np.argsort(-score,kind='stable')[:exact]
        return ids[order],len(ids)


def evaluate(data, books, budget, block, probes, pool, uniform, local=4):
    q,k,mass,pos=data
    heads,rows,m=mass.shape;group=heads//len(k)
    indices=[Index(kv,b) for kv,b in zip(k,books)]
    points={}
    for j,p in enumerate(pos.astype(int)):
        if p+1 not in (2048,8192,32768):continue
        cur=p//block;first=max(0,cur-local+1)
        common=np.unique(np.r_[0,np.arange(first,cur+1)])
        exact=max(0,budget//block-len(common))
        acc=[]
        for h in range(heads):
            idx=indices[h//group]
            chosen,count=idx.select(q[h,j],first,exact,probes,pool,uniform)
            keep=np.r_[common,chosen]
            assert len(keep)==len(np.unique(keep)) and np.all(keep<=cur)
            oracle=np.sort(mass[h,j,:cur+1])[-len(keep):].sum()
            # Exhaustive centroid comparison at the same token count.
            all_ids=np.arange(1,first)
            rank=np.argsort(-(idx.keys[all_ids]@q[h,j]),kind='stable')[:len(chosen)]
            flat=mass[h,j,np.r_[common,all_ids[rank]]].sum()
            acc.append((mass[h,j,keep].sum(),oracle,len(keep)*block,count,flat))
        points[str(p+1)] = dict(zip(('mass','oracle','tokens','rerank_blocks','flat_mass'), map(float,np.mean(acc,axis=0))))
    return points


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train',type=Path,required=True);p.add_argument('--holdout',type=Path,nargs='+',required=True)
    p.add_argument('--buckets',type=int,default=64);p.add_argument('--budget',type=int,default=1024)
    p.add_argument('--tables',type=int,nargs='+',default=[1,2]);p.add_argument('--probes',type=int,nargs='+',default=[4,8]);p.add_argument('--pool',type=int,default=32);p.add_argument('--uniform',type=int,default=32);p.add_argument('--seed',type=int,default=2026)
    a=p.parse_args();meta=json.loads((a.train/'meta.json').read_text());block=meta['block']
    if not (a.budget>=5*block and 0<max(a.probes)<=a.buckets and min(a.tables)>0 and a.pool>0):p.error('invalid budget')
    for path in a.holdout:
        other=json.loads((path/'meta.json').read_text())
        for field in ('head_dim','heads','kv_heads','layers','block'):
            if meta[field]!=other[field]:raise ValueError('trace mismatch')
    for layer in meta['layers']:
        _,keys,_,_=load(a.train/f'{layer:03}.npz')
        books=[[fit_codebook(k,a.buckets,a.seed+1009*t+17*layer+i) for t in range(max(a.tables))] for i,k in enumerate(keys)]
        for path in a.holdout:
            data=load(path/f'{layer:03}.npz')
            for tables in a.tables:
                for probes in a.probes:
                    result=evaluate(data,[b[:tables] for b in books],a.budget,block,probes,a.pool,a.uniform)
                    print(json.dumps({'layer':layer,'dataset':path.name,'tables':tables,'probes':probes,'budget':a.budget,'block':block,'results':result}),flush=True)


if __name__=='__main__':main()
