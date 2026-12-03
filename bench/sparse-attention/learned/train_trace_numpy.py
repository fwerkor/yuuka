#!/usr/bin/env python3
"""CPU-only real-trace router training; same objective as train_trace.py.

Keeps trace data on the capture machine when transfer or PyTorch is unavailable.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np


def load(path):
    with np.load(path) as f:
        return tuple(f[k].astype('f4') for k in ('query','key','mass','positions'))


def normalize(x):
    return x / np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)*math.sqrt(x.shape[-1])


def softmax(x):
    x=np.exp(x-x.max(axis=-1,keepdims=True));return x/x.sum(axis=-1,keepdims=True)


def objective(q,k,mass,pos,wq,wk,block,local=4):
    group=q.shape[0]//k.shape[0]
    pq=softmax(q@wq);pk=softmax((k@wk)/.7)
    rep=np.repeat(pk,group,axis=0)
    proxy=pq@rep.swapaxes(-1,-2)
    ids=np.arange(k.shape[1]);allowed=(ids[None,:]>0)&(ids[None,:]<(pos.astype('i8')//block-local+1)[:,None])
    truth=mass*allowed;weights=truth.sum(axis=-1,keepdims=True);total=max(float(weights.sum()),1e-12)
    norm=np.maximum((proxy*allowed).sum(axis=-1,keepdims=True),1e-12)
    pred=proxy*allowed/norm
    mean=pk.mean(axis=1);log_mean=np.log(np.maximum(mean,1e-12))+math.log(wk.shape[-1]);log_pk=np.log(np.maximum(pk,1e-12))
    loss=-(truth*np.log(np.maximum(pred,1e-12))).sum()/total+.2*(mean*log_mean).sum(axis=-1).mean()-.05*(pk*log_pk).sum(axis=-1).mean()
    # d(-target log(proxy / sum_eligible(proxy)))/d proxy.
    g=allowed*(weights/norm-truth/np.maximum(proxy,1e-12))/total
    dpq=g@rep
    dpk=(g.swapaxes(-1,-2)@pq).reshape(k.shape[0],group,k.shape[1],wk.shape[-1]).sum(axis=1)
    dpk+=.2*(log_mean[:,None,:]+1)/(k.shape[0]*k.shape[1])-.05*(log_pk+1)/(k.shape[0]*k.shape[1])
    dqlog=pq*(dpq-(dpq*pq).sum(axis=-1,keepdims=True));dklog=pk*(dpk-(dpk*pk).sum(axis=-1,keepdims=True))/.7
    return float(loss),q.swapaxes(-1,-2)@dqlog,k.swapaxes(-1,-2)@dklog


def evaluate(data,wq,wk,block,probes,per_bucket,local=4):
    q,k,mass,pos=data;h,rows,m=mass.shape;group=h//k.shape[0]
    codes=np.repeat((k@wk).argmax(axis=-1),group,axis=0)
    probe=np.argsort(-(q@wq),axis=-1,kind='stable')[...,:probes]
    encoded=np.sort(codes*(m+1)+np.arange(m)[None,:],axis=-1)
    cur=pos.astype('i8')//block;first=np.maximum(cur-local+1,0)
    threshold=probe*(m+1)+first[None,:,None]
    end=np.stack([np.searchsorted(encoded[i],threshold[i]) for i in range(h)])
    loc=end[...,None]-np.arange(1,per_bucket+1)
    picked=np.take_along_axis(encoded,loc.clip(0,m-1).reshape(h,-1),axis=-1).reshape(loc.shape)
    ids=picked%(m+1)
    valid=(loc>=0)&(picked//(m+1)==probe[...,None])&(ids>0)&(ids<first[None,:,None,None])
    remote=(np.take_along_axis(mass,ids.reshape(h,rows,-1),axis=-1)*valid.reshape(h,rows,-1)).sum(axis=-1)
    ix=np.arange(m);common=(ix[None,:]==0)|((ix[None,:]>=first[:,None])&(ix[None,:]<=cur[:,None]))
    kept=remote+(mass*common).sum(axis=-1);count=common.sum(axis=-1)[None,:]+valid.sum(axis=(-1,-2))
    oracle=(np.sort(mass,axis=-1)[...,::-1]*(ix[None,None,:]<count[...,None])).sum(axis=-1)
    return {str(n):{'mass':float(kept[:,pos+1==n].mean()),'oracle':float(oracle[:,pos+1==n].mean()),'tokens':float(count[:,pos+1==n].mean()*block)} for n in (2048,8192,32768) if (pos+1==n).any()}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--train',type=Path,required=True);p.add_argument('--holdout',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--steps',type=int,default=100);p.add_argument('--buckets',type=int,default=64);p.add_argument('--probes',type=int,default=8);p.add_argument('--per-bucket',type=int,default=3);p.add_argument('--seed',type=int,default=2026);a=p.parse_args()
    if not (a.steps>0 and 0<a.probes<=a.buckets and a.per_bucket>0):p.error('invalid routing configuration')
    meta=json.loads((a.train/'meta.json').read_text());other=json.loads((a.holdout/'meta.json').read_text())
    for key in ('head_dim','heads','kv_heads','layers','block'):
        if meta[key]!=other[key]:raise ValueError('incompatible trace layouts')
    a.out.mkdir(parents=True,exist_ok=False);rng=np.random.default_rng(a.seed);b=meta['block'];group=meta['heads']//meta['kv_heads']
    for layer in meta['layers']:
        train=list(load(a.train/f'{layer:03}.npz'));hold=list(load(a.holdout/f'{layer:03}.npz'))
        for data in (train,hold):data[0]=normalize(data[0]);data[1]=normalize(data[1])
        wk=(rng.standard_normal((meta['kv_heads'],meta['head_dim'],a.buckets))/math.sqrt(meta['head_dim'])).astype('f4');wq=np.repeat(wk,group,axis=0)
        base=evaluate(hold,wq,wk,b,a.probes,a.per_bucket)
        params=(wq,wk);mom=[np.zeros_like(x) for x in params];var=[np.zeros_like(x) for x in params]
        for step in range(1,a.steps+1):
            loss,*grad=objective(*train,wq,wk,b)
            if not math.isfinite(loss) or not all(np.isfinite(g).all() for g in grad):raise RuntimeError('nonfinite gradient')
            scale=min(1.,1./max(1e-12,math.sqrt(sum(float((g*g).sum()) for g in grad))))
            for i,(w,g) in enumerate(zip(params,grad)):
                g=g*scale;mom[i]=.9*mom[i]+.1*g;var[i]=.999*var[i]+.001*g*g
                w*=1-.003*.01;w-=.003*(mom[i]/(1-.9**step))/(np.sqrt(var[i]/(1-.999**step))+1e-8)
        print(json.dumps({'layer':layer,'loss':loss,'baseline':base,'train':evaluate(train,wq,wk,b,a.probes,a.per_bucket),'heldout':evaluate(hold,wq,wk,b,a.probes,a.per_bucket)}),flush=True)
        np.savez_compressed(a.out/f'{layer:03}.npz',query=wq,key=wk)
    (a.out/'config.json').write_text(json.dumps({'block':b,'buckets':a.buckets,'probes':a.probes,'per_bucket':a.per_bucket,'local_blocks':4,'seed':a.seed,'steps':a.steps},indent=2))


if __name__=='__main__':main()
