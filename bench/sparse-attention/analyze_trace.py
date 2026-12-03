#!/usr/bin/env python3
"""Screen causal sparse GQA selectors on Yuuka's diagnostic F32 traces."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


def semantic_blocks(keys, ids, size):
    """Balanced projection tree, independent of queries and future keys."""
    blocks = []
    stack = [ids]
    while stack:
        part = stack.pop()
        if len(part) <= size:
            blocks.append(part)
            continue
        # Two distant anchors approximate a high-variance projection without SVD.
        sample = keys[part[np.linspace(0, len(part) - 1, min(32, len(part)), dtype=int)]]
        a = sample[np.argmax(np.sum((sample - sample.mean(axis=0)) ** 2, axis=1))]
        b = sample[np.argmax(np.sum((sample - a) ** 2, axis=1))]
        scores = keys[part] @ (a - b)
        half = len(part) // 2
        order = np.argpartition(scores, half)
        stack.extend((part[order[half:]], part[order[:half]]))
    return blocks


def block_index(keys, values, recent, size, kind):
    n = len(keys)
    mandatory = np.unique(np.r_[np.arange(min(4, n)), np.arange(max(0, n - recent), n)])
    ids = np.setdiff1d(np.arange(n), mandatory, assume_unique=True)
    if not len(ids):
        return mandatory, [], None, None, None, None
    if kind == 'semantic':
        blocks = semantic_blocks(keys, ids, size)
    else:
        blocks = [ids[i:i + size] for i in range(0, len(ids), size)]
    means = np.stack([keys[b].mean(axis=0) for b in blocks])
    vmeans = np.stack([values[b].mean(axis=0) for b in blocks])
    lo = np.stack([keys[b].min(axis=0) for b in blocks])
    hi = np.stack([keys[b].max(axis=0) for b in blocks])
    return mandatory, blocks, means, vmeans, lo, hi


def softmax(logits):
    w = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    return w / w.sum(axis=-1, keepdims=True)


def measure(queries, keys, values, budget, recent, size, kind, index=None):
    """All queries share a KV head; selected blocks are shared across GQA."""
    scale = 1 / math.sqrt(keys.shape[-1])
    scores = queries @ keys.T * scale
    dense_w = softmax(scores)
    dense = dense_w @ values
    n = len(keys)
    if index is None:
        index = block_index(keys, values, recent, size, kind)
    mandatory, blocks, means, vmeans, lo, hi = index
    if not blocks:
        return np.ones(len(queries)), np.zeros(len(queries)), np.zeros(len(queries)), np.ones(len(queries)), 1., 1., np.ones(len(queries))
    counts = np.array([len(b) for b in blocks])
    center_scores = queries @ means.T * scale
    bounds = (np.maximum(queries, 0) @ hi.T + np.minimum(queries, 0) @ lo.T) * scale
    # A shared selection combines each head's relative estimated probability mass.
    proxy = (bounds if kind == 'quest' else center_scores) + np.log(counts)
    ranking = np.argsort(-softmax(proxy).mean(axis=0), kind='stable')
    chosen = []
    left = max(0, budget - len(mandatory))
    for i in ranking:
        if counts[i] <= left:
            chosen.append(i)
            left -= counts[i]
        if left == 0:
            break
    selected = np.sort(np.concatenate([mandatory] + [blocks[i] for i in chosen]))
    omitted = np.setdiff1d(np.arange(len(blocks)), np.array(chosen, dtype=int))
    mass = dense_w[:, selected].sum(axis=1)
    sparse = softmax(scores[:, selected]) @ values[selected]
    denom = np.maximum(np.linalg.norm(dense, axis=1), 1e-8)
    error = np.linalg.norm(sparse - dense, axis=1) / denom
    if len(omitted):
        # Preserve omitted mass approximately using count-weighted mean K/V.
        approx_scores = np.concatenate([scores[:, selected], center_scores[:, omitted] + np.log(counts[omitted])], axis=1)
        approx_values = np.concatenate([values[selected], vmeans[omitted]], axis=0)
        corrected = softmax(approx_scores) @ approx_values
        correction_error = np.linalg.norm(corrected - dense, axis=1) / denom
        # Conservative omitted-mass bound: each omitted token <= page maximum.
        upper = bounds[:, omitted] + np.log(counts[omitted])
        peak = np.maximum(scores[:, selected].max(axis=1), upper.max(axis=1))[:, None]
        zs = np.exp(scores[:, selected] - peak).sum(axis=1)
        zu = np.exp(upper - peak).sum(axis=1)
        certified = zs / (zs + zu)
    else:
        correction_error = error.copy()
        certified = np.ones(len(queries))
    # Oracle: per-head top token mass is an upper bound on any equal-sized subset.
    oracle = np.sort(dense_w, axis=1)[:, -len(selected):].sum(axis=1)
    # Proxy score count, not elapsed time; excludes index build and value work.
    return mass, error, correction_error, certified, len(selected)/n, (len(selected)+len(blocks))/n, oracle


def summarize(record, result):
    mass, err, corrected, cert, frac, dots, oracle = result
    return {**record, 'mass_mean': float(mass.mean()), 'mass_min': float(mass.min()),
            'oracle_mass_mean': float(oracle.mean()), 'relative_error_mean': float(err.mean()),
            'corrected_error_mean': float(corrected.mean()), 'certified_mass_min': float(cert.min()),
            'exact_fraction': frac, 'score_fraction': dots}


def traces(path, lengths):
    meta = json.loads((path / 'meta.json').read_text())
    d, heads, kv_heads, chunk, n = [meta[k] for k in ('head_dim', 'heads', 'kv_heads', 'chunk', 'tokens')]
    if heads % kv_heads or meta['q_stride'] != 2*d or meta['dtype'] != 'float32-le':
        raise ValueError('unexpected trace layout')
    group = heads // kv_heads
    for layer in meta['layers']:
        keys, values = [], []
        for start in range(0, n, chunk):
            end = min(start+chunk, n)
            def load(name):
                return np.fromfile(path / f'{layer:03}-{start:08}-{name}.f32', dtype='<f4')
            keys.append(load('k').reshape(-1, kv_heads, d).astype(np.float16).astype(np.float32))
            values.append(load('v').reshape(-1, kv_heads, d).astype(np.float16).astype(np.float32))
            if lengths and end not in lengths:
                continue
            k, v = np.concatenate(keys), np.concatenate(values)
            q = load('q').reshape(heads, 2*d)[:, :d]
            if len(k) != end or len(v) != end or not all(np.isfinite(x).all() for x in (q,k,v)):
                raise ValueError('invalid trace activations')
            for h in range(kv_heads):
                yield {'layer':layer,'tokens':end,'kv_head':h}, q[h*group:(h+1)*group], k[:,h,:], v[:,h,:]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--trace', type=Path)
    p.add_argument('--lengths', nargs='+', type=int, default=[2048,8192,32768])
    p.add_argument('--budgets', nargs='+', type=int, default=[512,1024,2048])
    p.add_argument('--page', type=int, default=128)
    p.add_argument('--recent', type=int, default=128)
    p.add_argument('--synthetic', action='store_true')
    args = p.parse_args()
    if min(args.page,args.recent,*args.budgets,*args.lengths)<1:
        p.error('positive sizes required')
    if args.synthetic:
        def data():
            rng=np.random.default_rng(7)
            for n in args.lengths:
                keys=rng.normal(size=(n,64)).astype('f4')
                v=rng.normal(size=(n,32)).astype('f4')
                q=rng.normal(size=(4,64)).astype('f4')
                yield {'case':'diffuse','tokens':n},q,keys,v
                # Similar keys are scattered over positions, unlike contiguous pages.
                centers=rng.normal(size=(16,64)).astype('f4')*3
                groups=rng.integers(0,len(centers),size=n)
                keys=centers[groups]+rng.normal(0,.15,size=(n,64)).astype('f4')
                yield {'case':'semantic','tokens':n},np.repeat(centers[:1],4,axis=0),keys,v
        inputs=data()
    elif args.trace:
        inputs=traces(args.trace,set(args.lengths))
    else:
        p.error('provide --trace or --synthetic')
    for record,q,k,v in inputs:
        for kind in ('quest','contiguous','semantic'):
            index=block_index(k,v,args.recent,args.page,kind)
            for budget in args.budgets:
                result=measure(q,k,v,budget,args.recent,args.page,kind,index)
                print(json.dumps(summarize({**record,'selector':kind,'budget':budget,'page':args.page},result)),flush=True)


if __name__=='__main__':
    main()
