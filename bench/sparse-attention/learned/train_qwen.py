#!/usr/bin/env python3
"""Pilot router distillation and sparse attention adaptation on Qwen3.5 text.

This is a small-model research harness; it does not convert or export GGUF.
Dense teacher evaluation is charged separately from the sparse training path.
"""
import argparse
import json
import math
import random
import sysconfig
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoTokenizer
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

from ira import Config, Router, dense_attention, sparse_attention


class LoRA(nn.Module):
    def __init__(self, base, rank=8):
        super().__init__()
        self.base = base
        self.a = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device, dtype=torch.float32))
        self.b = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        self.scale = 2.
        self.enabled = True

    def forward(self, x):
        y = self.base(x)
        if self.enabled:
            y = y + (F.linear(F.linear(x.float(), self.a), self.b)*self.scale).to(y.dtype)
        return y


class Pilot:
    def __init__(self, model_path, cfg):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.model = qwen.Qwen3_5ForConditionalGeneration.from_pretrained(
            model_path, local_files_only=True, dtype=torch.bfloat16,
            attn_implementation='eager').to('cuda').eval().requires_grad_(False)
        self.text = self.model.model.language_model
        self.mode = 'dense'
        self.router_losses = []
        self.routers, self.adapters = [], []
        self.calls = 0
        for attn in self.text.modules():
            if not isinstance(attn,qwen.Qwen3_5Attention):
                continue
            h = attn.config.num_attention_heads
            kv = attn.config.num_key_value_heads
            attn.ira_router = Router(h,kv,attn.head_dim,cfg).to('cuda')
            self.routers.append(attn.ira_router)
            for name in ('q_proj','k_proj','v_proj','o_proj'):
                adapter = LoRA(getattr(attn,name))
                setattr(attn,name,adapter)
                self.adapters.append(adapter)
        if not self.routers:
            raise RuntimeError('no full-attention layers found')
        self.text.config._attn_implementation = 'eager'
        self.original = qwen.eager_attention_forward
        qwen.eager_attention_forward = self.attention

    def attention(self, module, q, k, v, attention_mask=None, dropout=0., scaling=None, **kw):
        if not isinstance(module,qwen.Qwen3_5Attention):
            return self.original(module,q,k,v,attention_mask,dropout=dropout,scaling=scaling,**kw)
        if q.size(-2) != k.size(-2) or q.size(0) != 1 or dropout:
            raise ValueError('pilot requires unpadded single-document prefill without cache/dropout')
        self.calls += 1
        router = module.ira_router
        if self.mode == 'router':
            with torch.enable_grad():
                self.router_losses.append(router.distill(q,k))
        if self.mode == 'sparse':
            if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad):
                out = checkpoint(lambda a,b,c: sparse_attention(a,b,c,router,scaling),q,k,v,use_reentrant=False)
            else:
                out = sparse_attention(q,k,v,router,scaling)
        else:
            out = dense_attention(q,k,v)
        return out.transpose(1,2).contiguous(),None

    def set_mode(self, mode, adapted=False):
        self.mode=mode
        for a in self.adapters:
            a.enabled=adapted

    def hidden(self, ids):
        self.calls=0
        result=self.text(input_ids=ids,use_cache=False).last_hidden_state
        if self.calls != len(self.routers):
            raise RuntimeError(f'attention hook did not execute all layers: {self.calls}')
        return result

    def logits(self,ids,stride=8):
        states=self.hidden(ids)
        pos=torch.arange(0,ids.size(1)-1,stride,device=ids.device)
        return self.model.lm_head(states[:,pos]).float(),ids[:,pos+1]

    def router_params(self):
        return [p for r in self.routers for p in r.parameters()]

    def adapter_params(self):
        return [p for a in self.adapters for p in (a.a,a.b)]

    @torch.no_grad()
    def evaluate(self, eval_ids, adapted, stride):
        metrics=[]
        for ids in eval_ids:
            self.set_mode('dense',False)
            teacher,target=self.logits(ids,stride)
            dense_ce=F.cross_entropy(teacher.flatten(0,1),target.flatten()).item()
            self.set_mode('sparse',adapted)
            student,_=self.logits(ids,stride)
            ce=F.cross_entropy(student.flatten(0,1),target.flatten()).item()
            kl=F.kl_div(student.log_softmax(-1),teacher.softmax(-1),reduction='none').sum(-1).mean().item()
            metrics.append({'tokens':ids.size(1),'dense_ce':dense_ce,'sparse_ce':ce,'kl':kl,
                            'top1_agreement':(teacher.argmax(-1)==student.argmax(-1)).float().mean().item()})
        return metrics


def load_corpus(tokenizer, train_file=None, eval_file=None):
    if bool(train_file) != bool(eval_file):
        raise ValueError('provide both independent corpus paths')
    if train_file:
        texts=[Path(p).read_text(errors='replace') for p in (train_file,eval_file)]
    else:
        root=Path(sysconfig.get_path('stdlib'))
        train=['argparse.py','inspect.py','difflib.py','dataclasses.py','pydoc.py','textwrap.py','tokenize.py','typing.py','configparser.py','doctest.py','decimal.py','csv.py','json/decoder.py','logging/__init__.py']
        hold=['asyncio/base_events.py','http/client.py','collections/__init__.py','pathlib.py','email/message.py','concurrent/futures/thread.py']
        texts=['\n\n'.join((root/f).read_text(errors='replace') for f in files if (root/f).is_file()) for files in (train,hold)]
    return [tokenizer(t,add_special_tokens=False,return_tensors='pt').input_ids[0] for t in texts]


def log(kind,**data):
    print(json.dumps({'kind':kind,**data}),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--train-file');p.add_argument('--eval-file')
    p.add_argument('--seq',type=int,default=512)
    p.add_argument('--train-lengths',type=int,nargs='+')
    p.add_argument('--eval-windows',type=int,default=1)
    p.add_argument('--eval-stride',type=int,default=8)
    p.add_argument('--resume')
    p.add_argument('--adapter-lr',type=float,default=1e-4)
    p.add_argument('--kl-weight',type=float,default=.5)
    p.add_argument('--router-steps',type=int,default=32)
    p.add_argument('--adapt-steps',type=int,default=32)
    p.add_argument('--eval-lengths',type=int,nargs='+',default=[512,1024,2048])
    p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--block',type=int,default=16)
    p.add_argument('--buckets',type=int,default=16)
    p.add_argument('--probes',type=int,default=4)
    p.add_argument('--per-bucket',type=int,default=2)
    p.add_argument('--local-blocks',type=int,default=4)
    args=p.parse_args()
    torch.manual_seed(args.seed);rng=random.Random(args.seed)
    torch.set_float32_matmul_precision('high')
    cfg=Config(block=args.block,buckets=args.buckets,probes=args.probes,per_bucket=args.per_bucket,local_blocks=args.local_blocks)
    pilot=Pilot(args.model,cfg)
    if args.resume:
        state=torch.load(args.resume,map_location='cpu',weights_only=True)
        if state['config']!=vars(cfg) or state['base']!=args.model:
            raise ValueError('incompatible checkpoint')
        if len(state['router'])!=len(pilot.routers) or len(state['lora'])!=len(pilot.adapters):
            raise ValueError('checkpoint layer count mismatch')
        with torch.no_grad():
            for r,w in zip(pilot.routers,state['router']): r.load_state_dict(w)
            for a,w in zip(pilot.adapters,state['lora']):
                a.a.copy_(w['a']);a.b.copy_(w['b']);a.scale=w['scale']
    train,hold=load_corpus(pilot.tokenizer,args.train_file,args.eval_file)
    lengths=args.train_lengths or [args.seq]
    if min(*lengths,*args.eval_lengths,args.eval_windows,args.eval_stride)<1 or not 0<=args.kl_weight<=1:
        raise ValueError('invalid lengths or KL weight')
    if len(train)<max(lengths) or len(hold)<sum(args.eval_lengths)*args.eval_windows:
        raise ValueError('not enough independent train/eval tokens')
    def batch(step):
        n=lengths[step%len(lengths)]
        start=rng.randrange(0,len(train)-n+1)
        return train[start:start+n].unsqueeze(0).cuda()
    eval_ids=[];offset=0
    for n in args.eval_lengths:
        for _ in range(args.eval_windows):
            eval_ids.append(hold[offset:offset+n].unsqueeze(0).cuda());offset+=n
    log('setup',gpu=torch.cuda.get_device_name(),model=args.model,routers=len(pilot.routers),router_parameters=sum(x.numel() for x in pilot.router_params()),adapter_parameters=sum(x.numel() for x in pilot.adapter_params()),train_tokens=len(train),holdout_tokens=len(hold),max_exact_tokens=cfg.max_tokens,config=vars(cfg),seed=args.seed,train_lengths=lengths,eval_windows=args.eval_windows,resume=args.resume)
    log('initial',metrics=pilot.evaluate(eval_ids,bool(args.resume),args.eval_stride))
    opt=torch.optim.AdamW(pilot.router_params(),lr=3e-3)
    pilot.set_mode('router')
    for step in range(args.router_steps):
        start=time.monotonic();opt.zero_grad(set_to_none=True);pilot.router_losses=[]
        with torch.no_grad():pilot.hidden(batch(step))
        loss=torch.stack(pilot.router_losses).mean();loss.backward();torch.nn.utils.clip_grad_norm_(pilot.router_params(),1.);opt.step()
        log('router',step=step+1,loss=loss.item(),seconds=time.monotonic()-start)
    log('routed',metrics=pilot.evaluate(eval_ids,False,args.eval_stride))
    for param in pilot.router_params():param.requires_grad_(False)
    opt=torch.optim.AdamW(pilot.adapter_params(),lr=args.adapter_lr)
    for step in range(args.adapt_steps):
        start=time.monotonic();ids=batch(step);opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            pilot.set_mode('dense',False);teacher,target=pilot.logits(ids,args.eval_stride)
        pilot.set_mode('sparse',True);student,_=pilot.logits(ids,args.eval_stride)
        ce=F.cross_entropy(student.flatten(0,1),target.flatten())
        kl=F.kl_div(student.log_softmax(-1),teacher.softmax(-1),reduction='none').sum(-1).mean()
        loss=(1-args.kl_weight)*ce+args.kl_weight*kl
        if not bool(torch.isfinite(loss)):raise RuntimeError('nonfinite adaptation loss')
        loss.backward();torch.nn.utils.clip_grad_norm_(pilot.adapter_params(),1.);opt.step()
        log('adapt',step=step+1,ce=ce.item(),kl=kl.item(),seconds=time.monotonic()-start,peak_gib=torch.cuda.max_memory_allocated()/2**30)
    log('adapted',metrics=pilot.evaluate(eval_ids,True,args.eval_stride))
    out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    torch.save({'config':vars(cfg),'base':args.model,'router':[r.state_dict() for r in pilot.routers],
                'lora':[{'a':a.a.detach().cpu(),'b':a.b.detach().cpu(),'scale':a.scale} for a in pilot.adapters],
                'seed':args.seed},out/'ira-adapters.pt')
    log('saved',path=str(out/'ira-adapters.pt'))


if __name__=='__main__':
    main()
