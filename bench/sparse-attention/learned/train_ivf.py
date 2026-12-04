#!/usr/bin/env python3
"""Calibrate shared-tile IVF on training documents, then adapt Qwen to it.

Supports the Qwen3.5 dense and MoE text architectures. The pilot has no cached
decode or GGUF exporter. Explicit GPU-only device maps can shard a frozen
35B BF16 base; CPU/disk-offload training is deliberately not supported.
"""
import argparse
import json
import random
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoConfig, AutoTokenizer
from transformers.models.qwen3_5 import modeling_qwen3_5 as dense
from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as moe

from train_qwen import LoRA, Pilot, load_corpus, log
from tile_ivf import TileConfig, TileIVF, summaries


class IVFPilot(Pilot):
    def __init__(self, model_path, cfg, gpu_gib=0, model=None, tokenizer=None, rank=8, dtype=torch.bfloat16, projections=("q_proj","k_proj","v_proj","o_proj")):
        self.tokenizer=tokenizer or AutoTokenizer.from_pretrained(model_path,local_files_only=True)
        config=AutoConfig.from_pretrained(model_path,local_files_only=True) if model is None else model.config
        self.module,self.attn_type,cls={
            'qwen3_5':(dense,dense.Qwen3_5Attention,dense.Qwen3_5ForConditionalGeneration),
            'qwen3_5_moe':(moe,moe.Qwen3_5MoeAttention,moe.Qwen3_5MoeForConditionalGeneration)
        }[config.model_type]
        if model is None:
            kwargs=dict(local_files_only=True,dtype=dtype,attn_implementation='eager')
            if gpu_gib:
                kwargs.update(device_map='balanced',max_memory={i:f'{gpu_gib}GiB' for i in range(torch.cuda.device_count())})
            model=cls.from_pretrained(model_path,**kwargs)
            if not gpu_gib:model=model.to('cuda')
        self.model=model.eval().requires_grad_(False)
        if any(p.device.type!='cuda' for p in self.model.parameters()):
            raise RuntimeError('GPU-only model placement required')
        self.text=self.model.model.language_model
        self.input_device=self.text.embed_tokens.weight.device
        self.mode='dense'
        self.calls=0
        self.checkpoint_layers=False
        self.routers=[];self.adapters=[];self.samples={}
        for attn in self.text.modules():
            if not isinstance(attn,self.attn_type):continue
            device=attn.q_proj.weight.device
            h,kv=attn.config.num_attention_heads,attn.config.num_key_value_heads
            attn.ira_router=TileIVF(h,kv,attn.head_dim,cfg).to(device)
            self.routers.append(attn.ira_router)
            self.samples[id(attn.ira_router)]=[]
            for name in projections:
                adapter=LoRA(getattr(attn,name),rank=rank)
                setattr(attn,name,adapter);self.adapters.append(adapter)
        if not self.routers:raise RuntimeError('no full attention layers')
        self.text.config._attn_implementation='eager'
        self.original=self.module.eager_attention_forward
        self.module.eager_attention_forward=self.attention

    def attention(self,module,q,k,v,attention_mask=None,dropout=0.,scaling=None,**kw):
        if not isinstance(module,self.attn_type):
            return self.original(module,q,k,v,attention_mask,dropout=dropout,scaling=scaling,**kw)
        if q.size(-2)!=k.size(-2) or q.size(0)!=1 or dropout:
            raise ValueError('only unpadded single-document prefill is supported')
        self.calls+=1
        r=module.ira_router
        if self.mode=='calibrate':
            self.samples[id(r)].append(summaries(k.detach(),r.cfg.block)[0].cpu())
        if self.mode=='sparse':
            if not self.checkpoint_layers and torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad):
                # Capture r and scaling; recompute the same hard index for backward.
                out=checkpoint(lambda a,b,c:r(a,b,c,scaling),q,k,v,use_reentrant=False)
            else:out=r(q,k,v,scaling)
        else:
            out=F.scaled_dot_product_attention(q,k,v,is_causal=True,enable_gqa=True,scale=scaling)
        return out.transpose(1,2).contiguous(),None

    def enable_layer_checkpointing(self):
        self.checkpoint_layers=True
        def wrap(forward):
            def run(*args,**kwargs):
                if torch.is_grad_enabled() and self.mode=='sparse':
                    return checkpoint(forward,*args,use_reentrant=False,**kwargs)
                return forward(*args,**kwargs)
            return run
        for layer in self.text.layers:
            layer.forward=wrap(layer.forward)

    def logits(self,ids,stride=8):
        states=self.hidden(ids.to(self.input_device))
        device=self.model.lm_head.weight.device
        pos=torch.arange(0,ids.size(1)-1,stride,device=states.device)
        return self.model.lm_head(states[:,pos].to(device)).float(),ids[:,pos.to(ids.device)+1].to(device)

    @torch.no_grad()
    def calibrate(self,batches,seed):
        self.set_mode('calibrate',False)
        for ids in batches:self.hidden(ids.to(self.input_device))
        for i,r in enumerate(self.routers):
            r.calibrate(torch.cat(self.samples[id(r)],dim=1),seed+17*i)
            self.samples[id(r)].clear()
        self.set_mode('dense',False)


def save(pilot,out,cfg,base,seed):
    out.mkdir(parents=True,exist_ok=True)
    state={'config':vars(cfg),'base':base,'router':[r.state_dict() for r in pilot.routers],
           'lora':[{'a':a.a.detach().cpu(),'b':a.b.detach().cpu(),'scale':a.scale} for a in pilot.adapters],
           'seed':seed}
    tmp=out/'ira-adapters.pt.tmp';torch.save(state,tmp);tmp.replace(out/'ira-adapters.pt')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--train-file');p.add_argument('--eval-file');p.add_argument('--gpu-gib',type=int,default=0)
    p.add_argument('--exact-blocks',type=int,default=16);p.add_argument('--buckets',type=int,default=32)
    p.add_argument('--probes',type=int,default=8);p.add_argument('--pool',type=int,default=16);p.add_argument('--uniform',type=int,default=16)
    p.add_argument('--calibration-windows',type=int,default=4);p.add_argument('--calibration-length',type=int,default=4096)
    p.add_argument('--train-lengths',type=int,nargs='+',default=[512,1024,2048])
    p.add_argument('--eval-lengths',type=int,nargs='+',default=[1024,2048,4096,8192])
    p.add_argument('--eval-windows',type=int,default=2);p.add_argument('--stride',type=int,default=16)
    p.add_argument('--steps',type=int,default=64);p.add_argument('--lr',type=float,default=1e-4)
    p.add_argument('--init-adapter',type=Path);p.add_argument('--no-layer-checkpoint',action='store_true');p.add_argument('--kl-weight',type=float,default=.9);p.add_argument('--seed',type=int,default=2028)
    a=p.parse_args()
    if a.out.exists():raise ValueError('output already exists')
    if min(a.calibration_length,a.calibration_windows,a.eval_windows,a.stride,*a.train_lengths,*a.eval_lengths)<1 or a.steps<0 or not 0<=a.kl_weight<=1:
        raise ValueError('invalid training configuration')
    torch.manual_seed(a.seed);rng=random.Random(a.seed)
    cfg=TileConfig(exact_blocks=a.exact_blocks,buckets=a.buckets,probes=a.probes,pool=a.pool,uniform=a.uniform)
    model=IVFPilot(a.model,cfg,a.gpu_gib)
    if a.init_adapter:
        state=torch.load(a.init_adapter,map_location='cpu',weights_only=True)
        if state['base']!=a.model or len(state['lora'])!=len(model.adapters):
            raise ValueError('incompatible adapter initialization')
        with torch.no_grad():
            for module,weights in zip(model.adapters,state['lora']):
                module.a.copy_(weights['a']);module.b.copy_(weights['b']);module.scale=weights['scale']

    if not a.no_layer_checkpoint:model.enable_layer_checkpointing()
    train,hold=load_corpus(model.tokenizer,a.train_file,a.eval_file)
    if len(train)<max(a.calibration_length,*a.train_lengths) or len(hold)<sum(a.eval_lengths)*a.eval_windows:
        raise ValueError('insufficient train or heldout tokens')
    def batch(n):
        start=rng.randrange(0,len(train)-n+1)
        return train[start:start+n].unsqueeze(0).to(model.input_device)
    eval_ids=[];offset=0
    for n in a.eval_lengths:
        for _ in range(a.eval_windows):
            eval_ids.append(hold[offset:offset+n].unsqueeze(0).to(model.input_device));offset+=n
    log('setup',model=a.model,config=vars(cfg),seed=a.seed,devices=sorted({str(x.device) for x in model.model.parameters()}),
        router_layers=len(model.routers),adapter_params=sum(x.numel() for x in model.adapter_params()),
        train_tokens=len(train),holdout_tokens=len(hold))
    model.calibrate([batch(a.calibration_length) for _ in range(a.calibration_windows)],a.seed)
    log('calibrated',metrics=model.evaluate(eval_ids,False,a.stride))
    if a.init_adapter:log('initialized',metrics=model.evaluate(eval_ids,True,a.stride))
    opt=torch.optim.AdamW(model.adapter_params(),lr=a.lr)
    for step in range(a.steps):
        start=time.monotonic();ids=batch(a.train_lengths[step%len(a.train_lengths)])
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            model.set_mode('dense',False);teacher,target=model.logits(ids,a.stride)
        model.set_mode('sparse',True);student,_=model.logits(ids,a.stride)
        ce=F.cross_entropy(student.flatten(0,1),target.flatten())
        kl=F.kl_div(student.log_softmax(-1),teacher.softmax(-1),reduction='none').sum(-1).mean()
        loss=(1-a.kl_weight)*ce+a.kl_weight*kl
        if not bool(torch.isfinite(loss)):raise RuntimeError('nonfinite loss')
        loss.backward()
        # Clip per device: torch's foreach clipping across model-parallel
        # devices is not needed, and scalar synchronization is explicit.
        groups={}
        for param in model.adapter_params():groups.setdefault(param.device,[]).append(param)
        for params in groups.values():torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        log('adapt',step=step+1,tokens=ids.size(1),ce=ce.item(),kl=kl.item(),seconds=time.monotonic()-start,
            peak_gib=[round(torch.cuda.max_memory_allocated(i)/2**30,3) for i in range(torch.cuda.device_count())])
        if (step+1)%16==0:save(model,a.out,cfg,a.model,a.seed)
    log('adapted',metrics=model.evaluate(eval_ids,True,a.stride))
    save(model,a.out,cfg,a.model,a.seed)
    log('saved',path=str(a.out/'ira-adapters.pt'))


if __name__=='__main__':main()
