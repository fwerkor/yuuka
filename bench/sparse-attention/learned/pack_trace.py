#!/usr/bin/env python3
"""Export block summaries and exact causal teacher block masses from HIP traces."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


def pack(path, dest, block):
    meta = json.loads((path/'meta.json').read_text())
    n, chunk, h, kv, d = [meta[x] for x in ('tokens','chunk','heads','kv_heads','head_dim')]
    if n % block or chunk % block or h % kv:
        raise ValueError('block must divide both trace length and chunk')
    dest.mkdir(parents=True, exist_ok=False)
    positions = np.arange(chunk-1,n,chunk,dtype=np.int32)
    if len(positions)==0 or positions[-1]!=n-1:
        raise ValueError('expected complete sampled chunks')
    for layer in meta['layers']:
        qs,ks=[],[]
        for start in range(0,n,chunk):
            def load(name):
                return np.fromfile(path/f'{layer:03}-{start:08}-{name}.f32',dtype='<f4')
            qs.append(load('q').reshape(h,2*d)[:,:d]);ks.append(load('k').reshape(chunk,kv,d))
        q=np.stack(qs,axis=1).astype('f4');k=np.concatenate(ks).transpose(1,0,2).astype('f2').astype('f4')
        summary=k.reshape(kv,n//block,block,d).mean(axis=2)
        teacher=np.empty((h,len(positions),n//block),'f4')
        for head in range(h):
            scores=(q[head]@k[head//(h//kv)].T)/math.sqrt(d)
            scores[np.arange(n)[None,:]>positions[:,None]]=-np.inf
            scores-=scores.max(axis=1,keepdims=True)
            prob=np.exp(scores);prob/=prob.sum(axis=1,keepdims=True)
            teacher[head]=prob.reshape(len(positions),n//block,block).sum(axis=2)
        if not all(np.isfinite(x).all() for x in (q,summary,teacher)):
            raise ValueError('nonfinite trace')
        np.savez_compressed(dest/f'{layer:03}.npz',query=q.astype('f2'),key=summary.astype('f2'),mass=teacher.astype('f2'),positions=positions)
        print(f'packed layer {layer}',flush=True)
    (dest/'meta.json').write_text(json.dumps({**meta,'block':block,'teacher':'F16 K, causal dense token scores summed by block'},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--trace',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--block',type=int,default=32);a=p.parse_args();pack(a.trace,a.out,a.block)
