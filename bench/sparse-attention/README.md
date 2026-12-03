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

## Second study: semantic blocks and real-model traces

`analyze_trace.py` compares three shared-GQA selectors: contiguous min/max
(Quest-inspired), contiguous centroids, and a balanced projection partition of
semantic keys. Semantic blocks may contain nonconsecutive positions. It also
reports the per-head oracle top-token mass at the same exact token count, the
coordinate-bound estimate of retained mass, and an experimental correction that
represents unselected blocks by count-weighted mean K/V. The correction is exact
for identical keys within a block, but otherwise approximate. None of these
selectors changes inference dispatch. The flat centroid scan is not genuinely
subquadratic with a fixed block size; an asymptotically useful design needs
larger blocks as the prefix grows or a bounded/incremental search. Causal index
construction, packing/reuse of noncontiguous KV, and grouped GPU execution must
all be measured. See also [Coarse Semantic Blocks for Efficient Training-Free
Sparse Attention](https://arxiv.org/abs/2611.04313) (2026), a promising study on
Qwen3.5 hybrid models; this experiment is not its reproduction.

```sh
# NumPy required for the second study; no new Go or runtime dependencies.
cd bench/sparse-attention
python -m unittest -v
OPENBLAS_NUM_THREADS=2 python analyze_trace.py --synthetic --lengths 2048 8192 32768 --budgets 512 1024 2048 --page 128
```

On aia1 (gfx1151 host, Python 3.13, NumPy 2.5.5, seed 7), 9 Python tests pass.
Synthetic comparison with exact-token budget 1024, page 128, four query heads,
128 recent tokens plus four sinks. The semantic case deliberately scatters
similar keys across positions; it is a controlled stress case, not model data.

| Case | Tokens | Quest mass | Contiguous centroid mass | Semantic mass | Semantic oracle mass | Semantic correction rel. L2 error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Diffuse | 8192 | 12.2% | 13.2% | 14.8% | 45.8% | 0.791 |
| Semantic | 8192 | 13.1% | 16.0% | ~100% | ~100% | ~0 |
| Diffuse | 32768 | 3.3% | 3.4% | 4.1% | 17.4% | 0.792 |
| Semantic | 32768 | 3.7% | 4.8% | 53.0% | 66.8% | 0.268 |

The coordinate upper bounds are extremely loose for diffuse heads; an exact
mass guarantee would rarely allow pruning in this experiment. Correction
reduces relative output error in diffuse cases but does not make it negligible.
The measured proxy score count is only about 13% (8K) and 4% (32K), excluding
index construction, exact baseline evaluation, packing and actual HIP cost.
Do not claim equivalent model quality or wall-clock speedup from these data.

### Capture real activations

The opt-in HIP diagnostic test copies the final post-RoPE query row and all
new K/V rows per chunk from every dense layer. It writes little-endian float32
files and metadata only after a complete capture. The default plans are
unchanged; the diagnostic disables last-layer query cropping to observe the
entire requested prefix. K/V are captured before conversion to F16; the offline
analyzer rounds them to F16 to approximate the runtime KV representation. It
does not replicate all kernel rounding or output gating, and only one query
position per chunk is sampled. No raw activations or weights are committed.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_HIP_ARCHITECTURES=gfx1151
cmake --build build -j4
go test -c -tags hip -o /tmp/yuuka-gpu.test ./engine/gpu
LD_LIBRARY_PATH="$PWD/build:${LD_LIBRARY_PATH:-}" /tmp/yuuka-gpu.test -test.v -test.run '^TestTinyGPUAttentionTrace$'
# Use a new directory, sufficient disk/memory, and an idle GPU.
YUUKA_TRACE_MODEL=/path/model.gguf YUUKA_TRACE_PROMPT=/path/prompt.txt \
  YUUKA_TRACE_DIR=/path/new-trace YUUKA_TRACE_TOKENS=32768 \
  LD_LIBRARY_PATH="$PWD/build:${LD_LIBRARY_PATH:-}" /tmp/yuuka-gpu.test \
  -test.v -test.run '^TestGPUExportAttentionTrace$' -test.timeout=30m
OPENBLAS_NUM_THREADS=2 python bench/sparse-attention/analyze_trace.py \
  --trace /path/new-trace --lengths 2048 8192 32768 --budgets 512 1024 2048 4096
```

On aia1, ROCm HIP 7.16.26385 and Go 1.24.4: HIP shared library build, HIP
Go test compilation, `go vet -tags hip ./engine/gpu`, `go vet ./...`,
`go test ./...`, `go test -race ./...`, `TestTinyGPUChunkedPrefillMatchesCPU`
and `TestTinyGPUAttentionTrace` passed. The latter executes multiple chunks,
validates nonzero finite capture buffers, and compares the next decode logits
against an uninstrumented session. The real Qwen3.6 GGUF download and gated
capture were initiated; full-model results were not yet available at commit.
