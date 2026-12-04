#!/usr/bin/env python3
"""Long-context IRA adaptation with held-out domain and retrieval evaluation.

The dense teacher always uses the original frozen weights. The student has
trainable attention-only LoRA and uses the deployed dense-prefix/IVF policy.
All supervised logit positions are capped independently of context length.
"""
import argparse
import hashlib
import json
import math
import random
import sysconfig
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from tile_ivf import TileConfig
from train_ivf import IVFPilot
from train_qwen import log

TRAIN_CODE = (
    "argparse.py", "inspect.py", "difflib.py", "dataclasses.py", "pydoc.py",
    "textwrap.py", "tokenize.py", "typing.py", "configparser.py", "doctest.py",
    "decimal.py", "csv.py", "json/decoder.py", "logging/__init__.py",
)
EVAL_CODE = (
    "asyncio/base_events.py", "http/client.py", "collections/__init__.py",
    "pathlib.py", "email/message.py", "concurrent/futures/thread.py",
)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def encode(tokenizer,text):
    return torch.tensor(tokenizer(text,add_special_tokens=False).input_ids,dtype=torch.long)


def corpus(tokenizer,root):
    meta=json.loads((root/"manifest.json").read_text())
    data={}
    for split,name in (("train","train-text"),("eval","eval-text")):
        path=root/(name+".txt")
        if digest(path)!=meta["files"][name]["sha256"]:
            raise ValueError(f"corpus hash mismatch: {path}")
        data[split]={"text":encode(tokenizer,path.read_text())}
        files=TRAIN_CODE if split=="train" else EVAL_CODE
        stdlib=Path(sysconfig.get_path("stdlib"))
        text="\n\n".join((stdlib/f).read_text(errors="replace") for f in files if (stdlib/f).is_file())
        data[split]["code"]=encode(tokenizer,text)
        meta[split+"_code_sha256"]=hashlib.sha256(text.encode()).hexdigest()
        if not text:
            raise ValueError("missing code corpus")
    return data,meta


def window(tokens,n,rng):
    if len(tokens)<n:
        raise ValueError(f"corpus too short: {len(tokens)} < {n}")
    start=rng.randrange(len(tokens)-n+1)
    return tokens[start:start+n]


def retrieval(tokenizer,tokens,n,rng,depth=None):
    # A random key/code pair with additional unrelated records. Independent
    # validation RNG and corpus ensure training examples cannot be reused.
    keys=rng.sample(range(100000,999999),5)
    codes=rng.sample(range(100000,999999),5)
    target=rng.randrange(len(keys))
    records=[encode(tokenizer,f"\nRecord {key}: verification code {code}.\n")
             for key,code in zip(keys,codes)]
    question=encode(tokenizer,f"\nQuestion: What is the verification code for record {keys[target]}?\nAnswer:")
    answer=encode(tokenizer," "+str(codes[target]))
    filler=window(tokens,n-len(question)-len(answer)-sum(map(len,records)),rng)
    positions=[rng.randrange(len(filler)+1) for _ in keys]
    if depth is not None:
        positions[target]=int(depth*len(filler))
    parts=[];offset=0
    for i in sorted(range(len(keys)),key=lambda i:positions[i]):
        pos=positions[i];parts.extend((filler[offset:pos],records[i]));offset=pos
    parts.extend((filler[offset:],question,answer))
    ids=torch.cat(parts)
    # The prediction immediately before the first answer token, then all
    # remaining answer tokens (teacher forced).
    answer_pos=torch.arange(n-len(answer)-1,n-1)
    assert len(ids)==n and len(answer_pos)==len(answer)
    return ids,answer_pos


def sample_positions(n,prefix,limit,rng,answer_pos=None):
    if n<2:
        raise ValueError("document too short")
    # Most logit supervision falls after the dense prefix. Reserve some
    # prefix positions so the adapter cannot freely damage dense behavior.
    tail_start=min(prefix,n-2)
    tail_count=min(n-1-tail_start,max(1,limit*3//4))
    tail=rng.sample(range(tail_start,n-1),tail_count)
    early_count=min(tail_start,max(0,limit-tail_count))
    early=rng.sample(range(tail_start),early_count)
    pos=set(tail+early+[n-2])
    if answer_pos is not None:
        pos.update(answer_pos.tolist())
    return torch.tensor(sorted(pos),dtype=torch.long)


class QualityPilot(IVFPilot):
    def logits_at(self,ids,positions):
        hidden=self.hidden(ids.unsqueeze(0).to(self.input_device))
        device=self.model.lm_head.weight.device
        pos=positions.to(hidden.device)
        logits=self.model.lm_head(hidden[:,pos].to(device)).float()[0]
        target=ids[positions+1].to(device)
        return logits,target


def losses(student,teacher,target,positions,answer_pos,kl_weight,retrieval_weight):
    ce=F.cross_entropy(student,target,reduction="none")
    kl=F.kl_div(student.log_softmax(-1),teacher.softmax(-1),reduction="none").sum(-1)
    weight=torch.ones_like(ce)
    if answer_pos is not None:
        answer=torch.isin(positions,answer_pos).to(ce.device)
        weight=weight+answer*retrieval_weight
        # The teacher may not know the synthetic answer. Supervise answer
        # tokens directly rather than distilling a teacher mistake.
        loss=torch.where(answer,ce,(1-kl_weight)*ce+kl_weight*kl)
    else:
        loss=(1-kl_weight)*ce+kl_weight*kl
    return (loss*weight).sum()/weight.sum(),ce.mean(),kl.mean()


def eval_cases(tokenizer,data,lengths,windows,prefix,limit,seed):
    rng=random.Random(seed)
    out=[]
    for n in lengths:
        for domain in ("text","code"):
            if len(data[domain])<n:
                continue
            for _ in range(windows):
                ids=window(data[domain],n,rng)
                out.append((domain,ids,sample_positions(n,prefix,limit,rng),None))
        for depth in (.1,.5,.9):
            ids,answer=retrieval(tokenizer,data["text"],n,rng,depth)
            out.append((f"retrieval-{depth:.1f}",ids,sample_positions(n,prefix,limit,rng,answer),answer))
    return out


@torch.no_grad()
def evaluate(pilot,cases,adapted):
    metrics=[]
    for domain,ids,pos,answer in cases:
        pilot.set_mode("dense",False)
        teacher,target=pilot.logits_at(ids,pos)
        pilot.set_mode("sparse",adapted)
        student,_=pilot.logits_at(ids,pos)
        kl=F.kl_div(student.log_softmax(-1),teacher.softmax(-1),reduction="none").sum(-1)
        dense_ce=F.cross_entropy(teacher,target,reduction="none")
        sparse_ce=F.cross_entropy(student,target,reduction="none")
        tail=(pos>=pilot.routers[0].cfg.dense_prefix).to(kl.device)
        item=dict(domain=domain,tokens=len(ids),samples=len(pos),kl=kl.mean().item(),
                  dense_ce=dense_ce.mean().item(),sparse_ce=sparse_ce.mean().item(),
                  top1=(teacher.argmax(-1)==student.argmax(-1)).float().mean().item())
        if tail.any():
            item.update(tail_kl=kl[tail].mean().item(),tail_dense_ce=dense_ce[tail].mean().item(),
                        tail_sparse_ce=sparse_ce[tail].mean().item())
        if answer is not None:
            mask=torch.isin(pos,answer).to(target.device)
            item.update(dense_answer_exact=bool((teacher.argmax(-1)[mask]==target[mask]).all()),
                        sparse_answer_exact=bool((student.argmax(-1)[mask]==target[mask]).all()),
                        dense_answer_ce=dense_ce[mask].mean().item(),
                        sparse_answer_ce=sparse_ce[mask].mean().item())
        metrics.append(item)
    return metrics


def save(pilot,out,step,args,cfg,optimizer,rng,meta):
    out.mkdir(parents=True,exist_ok=True)
    state={"format":"ira-quality-v1","step":step,"base":args.model,
           "config":vars(cfg),"rank":args.rank,"projections":args.projections,
           "router":[r.state_dict() for r in pilot.routers],
           "lora":[{"a":a.a.detach().cpu(),"b":a.b.detach().cpu(),"scale":a.scale} for a in pilot.adapters],
           "optimizer":optimizer.state_dict(),"rng":rng.getstate(),
           "torch_rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state_all(),
           "seed":args.seed,"corpus":meta}
    tmp=out/"ira-quality.pt.tmp"
    torch.save(state,tmp);tmp.replace(out/"ira-quality.pt")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",required=True)
    p.add_argument("--corpus",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--gpu-gib",type=int,default=0)
    p.add_argument("--dtype",choices=["bf16","fp16"],default="bf16")
    p.add_argument("--rank",type=int,default=32)
    p.add_argument("--projections",nargs="+",default=["q_proj","k_proj","v_proj","o_proj"])
    p.add_argument("--dense-prefix",type=int,default=16384)
    p.add_argument("--exact-blocks",type=int,default=64)
    p.add_argument("--chunk-tiles",type=int,default=16)
    p.add_argument("--lengths",type=int,nargs="+",default=[20480,24576,32768])
    p.add_argument("--eval-lengths",type=int,nargs="+",default=[20480,32768])
    p.add_argument("--eval-windows",type=int,default=1)
    p.add_argument("--eval-every",type=int,default=100)
    p.add_argument("--steps",type=int,default=1000)
    p.add_argument("--lr",type=float,default=5e-5)
    p.add_argument("--warmup",type=int,default=20)
    p.add_argument("--max-logits",type=int,default=256)
    p.add_argument("--kl-weight",type=float,default=.9)
    p.add_argument("--retrieval-weight",type=float,default=8.)
    p.add_argument("--calibration-length",type=int,default=16384)
    p.add_argument("--calibration-windows",type=int,default=4)
    p.add_argument("--save-every",type=int,default=25)
    p.add_argument("--seed",type=int,default=2041)
    p.add_argument("--resume",type=Path)
    p.add_argument("--init-adapter",type=Path,help="Warm start old rank-8 or quality checkpoint; refit codebooks")
    p.add_argument("--skip-initial-eval",action="store_true")
    a=p.parse_args()
    if a.resume and a.init_adapter:
        raise ValueError("resume and warm start are mutually exclusive")
    if a.out.exists() and not a.resume:
        raise ValueError("output already exists")
    if min(a.rank,a.steps,a.max_logits,a.eval_every,a.save_every,a.eval_windows,a.calibration_windows,*a.lengths,*a.eval_lengths)<=0 or not 0<=a.kl_weight<=1:
        raise ValueError("invalid configuration")
    if not set(a.projections)<= {"q_proj","k_proj","v_proj","o_proj"} or len(set(a.projections))!=len(a.projections):
        raise ValueError("invalid projection list")
    if not any(n>a.dense_prefix for n in a.lengths):
        raise ValueError("training must exercise the sparse tail")
    torch.manual_seed(a.seed);rng=random.Random(a.seed)
    cfg=TileConfig(buckets=64,tables=2,probes=16,pool=32,uniform=128,
                   exact_blocks=a.exact_blocks,chunk_tiles=a.chunk_tiles,
                   dense_prefix=a.dense_prefix,streaming_backward=True)
    pilot=QualityPilot(a.model,cfg,a.gpu_gib,rank=a.rank,
                       dtype={"bf16":torch.bfloat16,"fp16":torch.float16}[a.dtype],
                       projections=tuple(a.projections))
    pilot.enable_layer_checkpointing()
    data,meta=corpus(pilot.tokenizer,a.corpus)
    opt=torch.optim.AdamW(pilot.adapter_params(),lr=a.lr)
    begin=0
    if a.resume or a.init_adapter:
        state=torch.load(a.resume or a.init_adapter,map_location="cpu",weights_only=True)
        if len(state["lora"])!=len(pilot.adapters):
            raise ValueError("incompatible adapter count")
        with torch.no_grad():
            for module,weights in zip(pilot.adapters,state["lora"]):
                rank=weights["a"].shape[0]
                if rank>module.a.shape[0] or module.a.shape[1]!=weights["a"].shape[1] or module.b.shape[0]!=weights["b"].shape[0]:
                    raise ValueError("incompatible adapter geometry")
                module.a[:rank].copy_(weights["a"])
                module.b[:,:rank].copy_(weights["b"]*float(weights["scale"])/module.scale)
        if a.resume:
            if state["format"]!="ira-quality-v1" or state["config"]!=vars(cfg) or state["rank"]!=a.rank or state["base"]!=a.model or state["corpus"]!=meta or state["projections"]!=a.projections:
                raise ValueError("resume configuration/data mismatch")
            for router,weights in zip(pilot.routers,state["router"]):
                router.load_state_dict(weights)
            opt.load_state_dict(state["optimizer"])
            rng.setstate(state["rng"]);torch.set_rng_state(state["torch_rng"])
            torch.cuda.set_rng_state_all(state["cuda_rng"])
            begin=state["step"]

    log("setup",model=a.model,config=vars(cfg),rank=a.rank,projections=a.projections,
        adapter_params=sum(p.numel() for p in pilot.adapter_params()),
        data={split:{d:len(t) for d,t in domains.items()} for split,domains in data.items()},
        corpus=meta,devices=sorted({str(p.device) for p in pilot.model.parameters()}),
        begin=begin,steps=a.steps)
    if not a.resume:
        cal_rng=random.Random(a.seed+11)
        cal=[]
        for i in range(a.calibration_windows):
            domain="code" if i%3==2 and len(data["train"]["code"])>=a.calibration_length else "text"
            cal.append(window(data["train"][domain],a.calibration_length,cal_rng).unsqueeze(0))
        pilot.calibrate(cal,a.seed)
        save(pilot,a.out,0,a,cfg,opt,rng,meta)
    cases=eval_cases(pilot.tokenizer,data["eval"],a.eval_lengths,a.eval_windows,a.dense_prefix,a.max_logits,a.seed+100003)
    if not a.skip_initial_eval and not a.resume:
        log("baseline",metrics=evaluate(pilot,cases,False))
        if a.init_adapter:
            log("initialized",metrics=evaluate(pilot,cases,True))
    for step in range(begin,a.steps):
        start=time.monotonic()
        n=a.lengths[step%len(a.lengths)]
        # Cycle ordinary language, code, and synthetic long-range retrieval.
        domain=("text","code","text","retrieval")[step%4]
        answer=None
        if domain=="retrieval":
            ids,answer=retrieval(pilot.tokenizer,data["train"]["text"],n,rng)
        else:
            if len(data["train"][domain])<n:domain="text"
            ids=window(data["train"][domain],n,rng)
        pos=sample_positions(n,a.dense_prefix,a.max_logits,rng,answer)
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            pilot.set_mode("dense",False);teacher,target=pilot.logits_at(ids,pos)
        pilot.set_mode("sparse",True)
        student,_=pilot.logits_at(ids,pos)
        loss,ce,kl=losses(student,teacher,target,pos,answer,a.kl_weight,a.retrieval_weight)
        if not bool(torch.isfinite(loss)):
            raise RuntimeError("nonfinite training loss")
        loss.backward()
        groups={}
        for param in pilot.adapter_params():groups.setdefault(param.device,[]).append(param)
        norms=[torch.nn.utils.clip_grad_norm_(ps,1.,error_if_nonfinite=True).item() for ps in groups.values()]
        factor=min(1.,(step+1)/max(1,a.warmup))
        for group in opt.param_groups:group["lr"]=a.lr*factor
        opt.step()
        log("adapt",step=step+1,domain=domain,tokens=n,supervised=len(pos),
            loss=loss.item(),ce=ce.item(),kl=kl.item(),grad_norms=norms,
            seconds=time.monotonic()-start,
            peak_gib=[round(torch.cuda.max_memory_allocated(i)/2**30,3) for i in range(torch.cuda.device_count())])
        del teacher,student,loss,ce,kl
        if (step+1)%a.save_every==0 or step+1==a.steps:
            save(pilot,a.out,step+1,a,cfg,opt,rng,meta)
        if (step+1)%a.eval_every==0 or step+1==a.steps:
            log("evaluation",step=step+1,metrics=evaluate(pilot,cases,True))


if __name__=="__main__":
    main()
