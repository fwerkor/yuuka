# Hierarchical sparse attention feasibility probe

This standalone CPU experiment targets the existing dense GQA layers of
Qwen3.6-35B-A3B without changing model weights or the default execution path.
It is an independently designed research candidate, not an implementation of
Subquadratic's proprietary SSA. The flat min/max page selector is inspired by
[Quest (ICML 2024)](https://proceedings.mlr.press/v235/tang24l.html).

The tree stores coordinate-wise key bounds over contiguous KV pages. A
best-first query scores at most a fixed number of index nodes and attends
exactly to selected rows plus a recent window. Fixed page and visit budgets
bound query work independently of context length, **not** retrieval error.
An incremental tree would be required for subquadratic prefill; this probe
builds the tree once per trace and does not implement incremental updates.
The flat control scores all page summaries and therefore retains quadratic
prefill scaling. Neither route is wired into Go or HIP.

## Reproduction

```sh
cd bench/sparse-attention
python -m unittest -v
python probe.py --tokens 2048 8192 32768 --dim 64
python probe.py --tokens 8192 --dim 64 --selector flat
python probe.py --tokens 8192 --dim 256
python probe.py --trace /path/to/trace.json
```

A trace contains one post-RoPE query vector and its causal, decoded K/V
vectors for the associated KV head, as JSON arrays `query`, `keys`, `values`.
For GQA, export each query head with its corresponding shared KV head. Use
only visible keys, including the current position. This command performs both
dense and sparse softmax offline to assess retained probability mass and
output L2 error; no latency claims are inferred from Python execution.
`candidate_dot_fraction` counts index scores plus selected row scores divided
by dense row scores; it excludes tree construction, heap, softmax, value
reads, memory traffic and different GPU kernel efficiencies.

## Initial result (2026-12-03)

Python 3.12.3, seed 7, 32-row pages, 16-page budget, 256-node budget,
128 recent rows; synthetic Gaussian keys/values, not model activations.
The needle case inserts one strongly query-aligned distant key.

| Tokens | Dimension | Selector | Diffuse mass | Needle mass | Needle score-count fraction |
| ---: | ---: | --- | ---: | ---: | ---: |
| 2048 | 64 | tree | 31.75% | ~100% | 37.16% |
| 8192 | 64 | tree | 3.97% | ~100% | 7.80% |
| 32768 | 64 | tree | 0.38% | ~100% | 1.36% |
| 8192 | 64 | flat | 8.25% | ~100% | 10.94% |
| 8192 | 256 | tree | 2.48% | 100% | 5.46% |

The loose bound on high-dimensional intervals can consume the search budget
before enough leaves are visited. Diffuse attention loses nearly all mass
under the fixed budget. **Do not enable this selector in inference.** These
results establish failure modes, not a model-quality or performance win.

## Next acceptance gates

1. Export real post-RoPE Q/K/V traces across all ten dense layers, query
   heads, positions and prompt families; include retrieval, code and diffuse
   heads. Sweep budgets and compare flat, tree and dense control.
2. Reject unsafe fixed-budget policies. Investigate tighter index bounds,
   per-head budget adaptation, and conservative dense fallback. Measure
   perplexity, long-context retrieval and greedy/logit differences with an
   actual quantized model; attention mass alone is insufficient.
3. Only after a viable quality/selection curve, implement incremental index
   maintenance for paged KV (including prefix reuse and rollback) and fused
   HIP sparse prefill on gfx1151. Keep dense execution the default and keep
   GDN and MoE unchanged. Account for the full index cost in timing.
4. Benchmark paired dense/sparse and llama.cpp at 512, 2K, 8K, 32K and
   longer supported lengths, matching model, KV format, token stream, chunk
   size, thermal and power conditions. Report prefill and decode separately.

The upstream Qwen3.6 benchmark attributes 826.2 of 5288.5 ms profiled 8K
prefill to attention (15.6%). Even free attention would imply only about
1.185x profiled speedup at that length with everything else unchanged.
Qwen3.8 Flash Next already has a learned QSA indexer and must be evaluated
separately; replacing it would alter the model's routing semantics.
