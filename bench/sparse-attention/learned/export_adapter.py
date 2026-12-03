#!/usr/bin/env python3
"""Export Qwen3.6 SSA codebooks and FP32 rank-8 LoRA for the HIP pilot.

Keep the base GGUF unchanged, allowing an A/B with the same quantized base.
Qwen3.5 MoE Q projection stores query/gate per head; the GGUF attention
projection uses the same row order. No dense weight merging is performed.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

GEOMETRY = dict(block=32,tile=16,buckets=64,tables=2,probes=8,pool=16,
                exact_blocks=32,local_blocks=4,uniform=32,share_heads=4)
SHAPES = {'q':(2048,8192),'k':(2048,512),'v':(2048,512),'o':(4096,2048)}

def export(checkpoint,config,out):
    state=torch.load(checkpoint,map_location='cpu',weights_only=True)
    cfg=json.loads(config.read_text())['text_config']
    if any(state['config'].get(k)!=v for k,v in GEOMETRY.items()):
        raise ValueError('checkpoint does not match GPU routing geometry')
    if (cfg['hidden_size'],cfg['head_dim'],cfg['num_attention_heads'],cfg['num_key_value_heads'])!=(2048,256,16,2):
        raise ValueError('unsupported model geometry')
    layers=[i for i,t in enumerate(cfg['layer_types']) if t=='full_attention']
    if len(layers)!=len(state['router']) or len(state['lora'])!=len(layers)*4:
        raise ValueError('layer count mismatch')
    out.mkdir(parents=True,exist_ok=False)
    files={}
    def write(name,value,shape):
        x=value.detach().cpu().float().numpy().astype('<f4')
        if x.shape!=shape or not np.isfinite(x).all():
            raise ValueError('invalid '+name)
        data=x.tobytes()
        (out/name).write_bytes(data)
        files[name]=dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
    for i,layer in enumerate(layers):
        for key in ('unit','raw'):
            write(f'{layer:03}-{key}.f32',state['router'][i][key],(2,2,64,256))
        for j,(name,(n_in,n_out)) in enumerate(SHAPES.items()):
            a=state['lora'][4*i+j]
            write(f'{layer:03}-{name}-a.f32',a['a'],(8,n_in))
            # Pre-scale the second matrix; runtime computes (x A^T) B^T.
            write(f'{layer:03}-{name}-b.f32',a['b']*float(a['scale']),(n_out,8))
    (out/'meta.json').write_text(json.dumps(dict(format='yuuka-ssa-adapter-v1',base=state['base'],
        config=GEOMETRY,layers=layers,rank=8,files=files),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--config',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();export(a.checkpoint,a.config,a.out)
