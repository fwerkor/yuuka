#!/usr/bin/env python3
"""Export frozen codebooks calibrated on real Yuuka traces, little-endian F32."""
import argparse
import json
from pathlib import Path
import numpy as np
from ivf_trace import fit_codebook
from train_trace_numpy import load

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    meta=json.loads((a.train/'meta.json').read_text())
    if (meta['block'],meta['heads'],meta['kv_heads'],meta['head_dim'])!=(32,16,2,256):
        raise ValueError('unsupported GPU geometry')
    a.out.mkdir(parents=True,exist_ok=False)
    for layer in meta['layers']:
        _,keys,_,_=load(a.train/f'{layer:03}.npz')
        books=[[fit_codebook(k,64,2026+1009*t+17*layer+i) for t in range(2)] for i,k in enumerate(keys)]
        for idx,name in enumerate(('unit','raw')):
            np.asarray([[b[idx] for b in kv] for kv in books],dtype='<f4').tofile(a.out/f'{layer:03}-{name}.f32')
    (a.out/'meta.json').write_text(json.dumps({'layers':meta['layers'],'head_dim':256,'kv_heads':2,'tables':2,'buckets':64,'block':32,'dtype':'float32-le'},indent=2))

if __name__=='__main__':main()
