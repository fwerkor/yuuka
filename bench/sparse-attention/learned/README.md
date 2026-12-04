# Indexed Retrieval Attention (IRA)

IRA (Indexed Retrieval Attention) is an independent research implementation inspired by the public properties of
[Subquadratic Sparse Attention](https://subq.ai/introducing-subq-savant):
content-dependent selection whose cost is subquadratic, then exact softmax over
selected tokens, with learned routing and model adaptation. SubQ has not
published the proprietary selector, so this is not a reproduction of it.
See also the independent [content-routed SSA research](https://github.com/jonsmirl/ssa).

## Implementation

The initial learned-router pilot and later fixed-budget GPU IVF implementation are research variants of IRA. Historical checkpoint paths retain their original names so existing experiment artifacts remain accessible. New checkpoints use `ira-adapters.pt`; the diagnostic loader accepts both the old and new sidecar format identifiers.

Each GQA KV head has a learned projection assigning causal key-block summaries
to a bucket; each query head probes a bounded number of buckets. A sorted
(bucket, position) index and binary search select eligible completed blocks.
Local blocks and the first attention-sink block are disjoint from the remote
selection; the final mask prevents access to future tokens. The exact attention
budget is constant for a fixed configuration. The selector plus sparse
attention reference has O(n log n) prefill work (fixed head dimension and
budgets). A streaming hash index could remove sorting and binary searches, but
is not implemented. The eager Transformers pilot can still construct a dense
causal mask, and the router teacher loss computes dense scores; the
whole training loop is not subquadratic. The original learned-router pilot
was not integrated into HIP; the later IRA IVF runtime is described below.

`ira.py` implements the PyTorch router, teacher loss, and differentiable sparse
attention. `train_qwen.py` freezes the base weights, trains routers with the
dense teacher, and then learns rank-8 Q/K/V/O LoRA adapters under sparse
attention with next-token and teacher-logit loss. It supports unpadded single
sequence prefill only, not cached autoregressive decode. `pack_trace.py`
exports causal dense teacher mass over blocks from real Yuuka Q/K traces.
`train_trace.py` and `train_trace_numpy.py` train routers on packed traces;
the latter matches PyTorch gradients and avoids cross-machine data transfer.
`rerank_trace.py` tests a bounded history-spanning probe pool with original
Q/K centroid reranking; it is not yet part of the differentiable pilot or HIP.

## Qwen3.5-0.8B adaptation pilot (unist3)

RTX 3090, torch 2.14.1+cu126, Transformers 5.13.0, BF16 base revision
`2fc06364715b967f1860aea9cf38778875588b17`, seed 2026. Training on public Python
standard-library source, with disjoint files for evaluation. Six full attention
layers, 245,760 router parameters and 540,672 LoRA parameters. Sequence length
512, 32 router steps and 32 adaptation steps, batch one, maximum 208 exact
keys per query, peak CUDA allocation 5.44 GiB. Losses use sampled next-token
positions (stride 8), one held-out window per context length, not a general
language-model benchmark. The dense model is the original frozen base.

| Context | Dense CE | Sparse CE before | Sparse CE adapted | KL before | KL router | KL adapted | Adapted top1 agreement |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 2.9664 | 2.9353 | 2.8838 | .0423 | .0337 | .0322 | .9219 |
| 1024 | 1.5182 | 1.8083 | 1.7426 | .2658 | .1981 | .2120 | .8594 |
| 2048 | 1.1730 | 1.3101 | 1.2927 | .1626 | .1536 | .1360 | .8789 |

Model adaptation helps some windows, but increases 1024-token KL relative to
router-only training; this is a feasibility result rather than a quality gate.
Checkpoint on unist3: `~/cyh/yuuka-ssa-train/pilot-v1/ssa-adapters.pt`.

```sh
python -m unittest -v test_ira test_trace
python train_qwen.py --model /path/to/Qwen3.5-0.8B --out pilot \
  --seq 512 --router-steps 32 --adapt-steps 32 --eval-lengths 512 1024 2048
```

## Qwen3.6-35B-A3B real activations (aia1)

The actual IQ2_XXS GGUF (SHA-256
`2e8f5f705355c56311432d0a8a5d14a696dbb7e4b197d05c75ba805fc1857bef`)
ran on gfx1151. Captured two disjoint 32K prompts: Yuuka source and public Python
standard-library source. Ten dense layers, 16 Q heads and two KV heads, 256
head dimension, one sampled query row per 512 tokens. The packed teacher
uses F16-rounded keys and F32 softmax, storing block probability mass in F16.
The original flat-selector analysis of the first prompt (1024-token budget):
8K/32K retained mass 53.5%/38.8% Quest; 67.0%/47.3% contiguous centroid;
66.1%/42.7% semantic blocks; token oracle 93.6%/82.4%.

On the separate held-out prompt, train the router for 100 steps per layer
using the first prompt (32-token blocks, 64 buckets, eight probes, three
remote blocks per bucket, maximum 928 exact tokens). Mean across all ten
layers and 16 query heads, at the final query position for each context:

| Context | Untrained mass | Trained mass | Trained+rerank mass | Exact tokens after rerank | Rerank candidates | Equal-count block oracle |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2048 | .4939 | .3950 | .4274 | 216.6 | 1.77 | .8221 |
| 8192 | .6484 | .6240 | .6270 | 361.6 | 6.69 | .8479 |
| 32768 | .4472 | .4626 | .5336 | 927.4 | 89.39 | .7837 |

Rerank uses a maximum pool of 32 blocks per bucket. The baseline and trained
selectors have different actual selected counts, so the table is not an
equal-work comparison. In particular, the learned router has too few useful
short-prefix candidates and needs a better load-balance/selection objective.
At 32K, bounded rerank increases retrieval but still misses substantial mass;
the 35B base weights remain unchanged. Full-model behavior, long-context
quality, and actual wall-clock speedup are unverified. Do not enable this in
production; the current pilot has no GGUF exporter, native decode, or HIP kernel.

```sh
python pack_trace.py --trace /path/to/train-trace --out packed-train --block 32
python pack_trace.py --trace /path/to/holdout-trace --out packed-holdout --block 32
OPENBLAS_NUM_THREADS=3 python train_trace_numpy.py --train packed-train \
  --holdout packed-holdout --out qwen36-router-v1 --steps 100 \
  --buckets 64 --probes 8 --per-bucket 3
OPENBLAS_NUM_THREADS=3 python rerank_trace.py --holdout packed-holdout \
  --weights qwen36-router-v1 --pools 8 16 32
```

The 35B trained router checkpoints and logs are stored on aia1 under
`~/yuuka-research/qwen36-router-numpy-v1/` and `qwen36-router-numpy-v1.jsonl`.
The held-out reranking results are `~/yuuka-research/rerank-v1.jsonl`.
Do not commit the raw traces or model weights.

## Second pilot and causal IVF experiment (2026-12-03)

Resumed the 0.8B pilot on unist3, seed 2027, mixed 512/1024/2048-token
windows, 48 router and 96 adapter steps, LoRA LR 5e-5, KL weight .8.
Evaluation uses two disjoint windows per length, stride 16, still code-only.
Peak allocation 16.49 GiB. These are mean KL values across those windows:

| Context | Resumed checkpoint | Router + adapter v2 |
| ---: | ---: | ---: |
| 1024 | .12841 | .12884 |
| 2048 | .19050 | .18810 |
| 4096 | .27915 | .25642 |

At 4096, mean top-1 agreement rose from .84766 to .86914. The short-context
results are nearly unchanged; 4K improves modestly, not to dense-model parity.
Checkpoint: `~/cyh/yuuka-ssa-train/pilot-v2/ssa-adapters.pt` on unist3.

### Frozen spherical codebooks, bounded candidate refinement

`ivf_trace.py` fits two spherical k-means codebooks on the training trace only,
assigns each held-out block to one bucket per table, and ranks only nonempty
causal buckets. It samples a fixed number of historical postings, adds a
bounded uniform grid, and reranks by the original-space Q/K centroid score.
Unlike the older learned routing objective, this also fills the fixed budget
on short prefixes whenever enough remote blocks exist.

With 64 buckets per table, 16 probes per table, pool size 32, uniform grid 32,
32-token blocks and 1024 total exact tokens, the independent Python-stdlib
trace gives:

| Context | Retained mass | Equal-count block oracle | Exhaustive centroid control | Mean remote candidates reranked |
| ---: | ---: | ---: | ---: | ---: |
| 2048 | .9828 | .9905 | .9828 | 58.65 |
| 8192 | .9080 | .9403 | .9127 | 171.39 |
| 32768 | .7320 | .7941 | .7604 | 436.48 |

The codebooks were fitted on the Yuuka-source prompt, not the held-out
Python-stdlib prompt. These are the same final sampled query rows as the
previous experiments, averaged across ten layers and 16 heads. The candidate
pool incurs extra centroid scoring; it is not equivalent to the previous
~927-token router in cost. The flat centroid control scans the full history
and is evaluation-only. At 32K, 8/16/32-token blocks retain .5954/.6763/.7320
with otherwise identical budgets; finer blocks have a higher oracle but
worse recall under this routing budget.

```sh
python -m unittest -v test_ivf
OPENBLAS_NUM_THREADS=3 python ivf_trace.py --train packed-train \
  --holdout packed-holdout --tables 1 2 --probes 4 8 16 --budget 1024 --pool 32
```

The original Python reference creates posting lists over a whole sequence;
the new Go reference under `bench/sparse-attention/native` appends only
eligible completed remote blocks and supports suffix rollback. With fixed
codebook dimensions and budgets, append work is amortized constant and
query work is bounded independently of the number of stored blocks.
Space remains linear in the number of blocks. This does not guarantee
constant retrieval quality as the prefix grows. Codebooks are fixed;
a practical million-token model may need a larger or adaptive index.

Native race/correctness tests passed on aia1. CPU microbenchmark on Ryzen
AI Max+ 395, dimension 256, 2 tables, 64 buckets, 16 probes, pool 32:
1024/4096/16384/65536 historical blocks took 199/360/258/257 us per query
respectively. This is synthetic index timing, not a model speed benchmark.
The scalar CPU path has high per-head overhead and is unsuitable for the
production GPU-only prefill path without a batched/fused GPU implementation.

## Shared query tiles and GPU IVF/WMMA probe

The independent WikiText-103 test trace (32K tokens, frozen codebooks fit
only on Yuuka source) retains .9579/.7820/.7737 mass at 2K/8K/32K with
the previous per-head selector, 1024 exact tokens, 2 tables and 16 probes.
The WikiText block oracle at 32K is .8234. The held-out corpus consists
of one document stream, not a full perplexity or task-quality evaluation.

`group_trace.py` evaluates a common list for four query heads; group scores
use max original-space Q/K centroid dot across the four heads. With
2 tables, 64 buckets, 1024 exact tokens and 32-token blocks:

| Dataset | Context | 8 probes, pool 16 | 16 probes, pool 32 | Shared block oracle |
| --- | ---: | ---: | ---: | ---: |
| Python stdlib | 8192 | .8681 | .8979 | .9326 |
| Python stdlib | 32768 | .6500 | .7120 | .7748 |
| WikiText | 8192 | .7195 | .7757 | .8165 |
| WikiText | 32768 | .6989 | .7527 | .8048 |

These traces only contain sampled rows, so they do not quantify sharing
across query rows. `tile_ivf.py` uses the first row of each 16-query tile to
choose remote blocks and independently causal-masks exact attention for
every row; the selection is shared by four heads. It uses frozen calibrated
codebooks and bounded pools, rather than the old trainable bucket router.
The calibration and LoRA adaptation harness `train_ivf.py` supports the
dense and MoE Qwen3.5 architectures and GPU-only model sharding.
Causal future perturbation, duplicate/size checks, dense-limit parity and
gradient tests passed. A two-device reduced Qwen3.6-config MoE fixture
successfully calibrated and backpropagated to adapters on both devices.
This fixture uses random weights and is not evidence of full 35B quality.

The Qwen3.5-0.8B shared-tile pilot (unist3 RTX 3090) completed 64 LoRA
steps, mixed 1024/2048/4096-token training windows, 512 exact tokens, 32
buckets, 2 tables, 8 probes, pool 16, four 4096-token calibration windows,
seed 2028. A first attempt without layer checkpointing exhausted GPU memory
at 4K. Recomputing each decoder layer during backpropagation reduced peak
allocated memory to 4.916 GiB and completed successfully. Mean heldout
KL before/after adaptation, two code windows per length:

| Context | Calibrated | Adapted |
| ---: | ---: | ---: |
| 1024 | .001994 | .002549 |
| 2048 | .040773 | .039867 |
| 4096 | .039554 | .039635 |
| 8192 | .065868 | .059776 |

The 8K mean CE is 1.4653 dense vs 1.5136 adapted; mean top-1 agreement
is .9326. The new path has a larger exact budget than the old 208-token
pilot; do not interpret the comparison as equal-compute. Checkpoint:
`~/cyh/yuuka-ssa-train/ivf-pilot-v2/ssa-adapters.pt` on unist3.

### GPU-only operator probe on gfx1151

`bench/hip/sparse_attention_probe.hip` includes the original WMMA kernel
with an opt-in selected 16-token logical tile list (four heads, 16 query rows
per workgroup). `kernels/hip/attention/ira_index.cuh` implements GPU KV summarization,
frozen code assignment, incremental chronological bucket append, bounded
sampling/deduplication/rerank and causal list generation. It uses fixed
64-bucket, 2-table, 8-probe, 16-pool geometry and a 1024-token maximum.
The posting allocation is dense per bucket, O(n) with a large constant.
The benchmark uses synthetic Q/K/V and random unit centroids; trained
codebook integration is still pending. It is NOT enabled in runtime dispatch.

```sh
hipcc -O3 -std=c++17 --offload-arch=gfx1151 -Ibackend/hip/bridge \
  -Ikernels/hip -I/opt/rocm/include bench/hip/sparse_attention_probe.hip \
  kernels/hip/attention/attention.hip -o /tmp/sparse_attention_probe
/tmp/sparse_attention_probe
```

Second run, 128 query rows, 16 heads, FP16 paged KV, all timings HIP events:

| History | Dense WMMA ms | Sparse-only ms | Initial build ms | Incremental append ms | Route ms | Route + sparse ms | Dense / (append + route + sparse) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2048 | .6168 | .3390 | .0436 | .0253 | .0603 | .4029 | 1.441 |
| 8192 | 2.4983 | .3690 | .2421 | .0256 | .0638 | .4547 | 5.201 |
| 32768 | 11.6280 | .3713 | .6373 | .0289 | .0853 | .5756 | 19.235 |
| 131072 | 77.8326 | .5093 | 2.7339 | .0273 | .0943 | .6799 | 110.052 |

Full-list output is bit-identical to dense WMMA; selected-list output
matches an independent CPU reference (max absolute error <1e-5) for
sampled rows/heads. Tested 4:1 and 8:1 GQA, partial query tile, randomized
physical page mappings. GPU index lists are bounded, sorted, unique, causal,
include local query tiles, and agree exactly for rebuilt vs appended index,
also when not-yet-eligible appended blocks are hidden. Replaying the same
GPU-generated lists gives identical outputs. The existing HIP build and
dense fixture tests, Go test suite passed on aia1. These are attention
subsystem timings for one appended chunk, not whole-prefill or model speed.
The prototype uses sorted posting binary searches; do not claim strict
linear complexity for this GPU path. Native runtime session ownership,
rollback, decode, prefix reuse, dynamic shapes, graph dispatch, calibrated
codebook export and model quality gates are all still needed.

## Real Qwen3.6 runtime integration and BF16 adaptation

The experimental session prefill path now invokes the same GPU index and
sparse WMMA directly in the ordinary model execution plan. The session owns
separate unit/raw books, means, codes, postings, bucket counts and selected
tile buffers for each full-attention layer. Books are exported from the
training trace with `export_books.py`; no held-out keys are used to fit them.
The test-only enablement requires 16 query heads, 2 KV heads, head width 256,
FP16 KV, aligned 32-token capacity and prefill chunks. Normal dispatch is
unchanged. Decode, manual position changes, snapshot/restore and alternate
execution paths are explicitly unsupported; a failed execution requires
Reset before further prefill, and position-zero prefill resets index counts.
This is not yet an end-user CLI mode.

On aia1, Qwen3.6-35B-A3B UD-IQ2_XXS, F16 KV, 512-token chunks, one WikiText
test document stream, using codebooks calibrated on separate source code:

| Context | Dense tok/s | IRA tok/s | Speedup | KL dense to IRA | Dense CE | IRA CE | Top-1 agreement |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8192 | 1269.263 | 1529.609 | 1.2051 | .030878 | 2.235412 | 2.196572 | .937500 |
| 32768 | 704.448 | 1412.091 | 2.0045 | .077216 | 1.369229 | 1.416089 | .890625 |

Timing includes actual model prefill and index update/routing but excludes
model loading and offline codebook fitting. For matched compute, query
cropping is disabled on both paths and logits are requested at each 512
token boundary. One timing run per condition, dense first, with only
16/64 logit samples respectively; CE is not a full-corpus perplexity
measurement. No adapter weights were applied. The comparison is against
Yuuka's own dense runtime, not llama.cpp. HIP build, Go suite, HIP Go vet
and the existing dense/trace fixture tests passed. No production service
was changed.

```sh
python bench/sparse-attention/learned/export_books.py --train /path/packed-train --out /path/books
go test -c -tags hip -o /tmp/gpu-ira.test ./engine/gpu
YUUKA_TRACE_MODEL=/path/model.gguf YUUKA_TRACE_PROMPT=/path/holdout.txt \
YUUKA_IRA_BOOKS=/path/books YUUKA_TRACE_TOKENS=32768 \
LD_LIBRARY_PATH="$PWD/build:${LD_LIBRARY_PATH:-}" /tmp/gpu-ira.test \
  -test.v -test.run '^TestGPURealIRAPrefill$' -test.timeout=30m
```

On unist2, all 26 official BF16 shards were downloaded at pinned revision
345d467b117d1fd5eda9b879a5988de9ae5f47a7 and verified against SHA256.
Three A6000 devices successfully ran 16 LoRA adaptation steps at
1024/2048 tokens using the 512-token shared-tile budget, 1,720,320
trainable parameters, 10 full-attention layers. Peak allocated memory
24.868/26.257/22.600 GiB. One heldout code window per length:

| Context | Calibrated KL | Adapted KL | Adapted Top-1 |
| ---: | ---: | ---: | ---: |
| 1024 | .048112 | .034840 | .968750 |
| 2048 | .037422 | .029454 | 1.000000 |
| 4096 | .043611 | .047175 | .960938 |

Checkpoint: `~/cyh/yuuka-ssa-train/qwen36-ivf-pilot-v1/ssa-adapters.pt`.
A second run uses initialization from these adapter weights, recalibrates
frozen codebooks on training windows, and matches HIP's 1024-token budget,
64 buckets, 2 tables, 8 probes, pool 16, uniform grid 32 and four-head
sharing. It is an adaptation experiment, not an exact CPU/GPU selection
parity result; tie ordering and numerical precision may differ.
The adapted weights have not yet been converted or quantized into GGUF.

## BF16 adapter deployment and native decode

The second BF16 35B pilot completed all 48 steps on three A6000s with
the GPU-compatible 1024-token budget, mixed 2048/4096/8192-token training,
four 8192-token calibration windows, peak allocated memory
41.308/42.814/39.442 GiB. One held-out code window per length:

| Context | Calibrated KL | Adapted KL | Dense CE | Adapted CE | Adapted top-1 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4096 | .053337 | .053316 | .445999 | .512767 | .976562 |
| 8192 | .064572 | .047888 | .344591 | .349795 | .964844 |
| 16384 | .087310 | .081106 | .563226 | .589568 | .941406 |

Checkpoint: `~/cyh/yuuka-ssa-train/qwen36-ivf-pilot-v2/ssa-adapters.pt`
on unist2. `export_adapter.py` exports rank-8 FP32 Q/K/V/O factors and
frozen unit/raw codebooks, including per-file SHA256 and shape checks.
The HIP diagnostic adds the low-rank delta using two FP32 GEMMs on the
existing quantized base, before Q/K normalization and RoPE, and before
the output residual. A standalone GPU-vs-CPU FP32 adapter test passed.
No GGUF weight merging, requantization, or exact BF16/GGUF equivalence is
claimed. The 11 MB compressed sidecar was successfully transferred and
verified on aia1.

```sh
python bench/sparse-attention/learned/export_adapter.py \
  --checkpoint /path/ira-adapters.pt --config /path/config.json --out /path/export
```

The runtime diagnostic now supports unaligned chunks and native decode.
Only completed 32-token blocks are appended to the index; local coverage
extends to the last row of a query tile. Single-token attention reuses the
existing split-key Flash reduction with selected logical positions. The
session uses two decode plans, refresh and reuse, so consecutive decode
tokens in the same absolute 16-token tile reuse the first selected list.
At a KV-block completion the index still receives the new block. Prefill
and reset invalidate reuse; failed execution requires reset. Graph capture,
manual positions, snapshot/restore, speculative verification and scheduler
use remain unsupported. A nonaligned first decode token selects immediately
and shares only until the next absolute tile boundary.

Real Qwen3.6 IQ2_XXS/F16 KV on aia1, same WikiText stream and forced 64
continuation tokens, original trace-calibrated codebooks, no adapters:

| Decode implementation | Prefix | Dense tok/s | IRA tok/s | IRA / dense | Decode KL |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single-row WMMA | 8197 | 59.792 | 35.289 | .5902 | .016007 |
| Split-key Flash | 8197 | 59.350 | 47.102 | .7936 | .016122 |
| Split-key with tile reuse | 8197 | 59.983 | 58.079 | .9683 | .018173 |

At 8197 tokens, reused decode path prefill was 1465.705 versus 1236.184
tok/s (1.1857x), KL .030900 over 17 sampled positions. These are individual
wall-clock runs, not statistically repeated measurements.

The trained BF16 checkpoint was also tested on the same quantized base
at 32768 tokens with per-token retrieval (split-key, before tile reuse):
707.026 dense vs 1366.844 IRA+adapter tok/s (1.9332x); 44.891 dense vs
33.527 IRA+adapter decode tok/s. Prefill KL .088234, CE
1.369229/1.414556, top-1 .875; forced decode KL .150072, top-1 .84375.
The previous trace-calibrated codebook baseline had KL .077216, but
both codebook calibration and adapters changed, so this does not isolate
the effect of LoRA. A same-codebook ablation is necessary, including
decode behavior with tile reuse. These experiments do not yet establish
quality recovery on the IQ2_XXS model.

Set `YUUKA_IRA_DECODE_TOKENS=64` for the forced continuation test,
`YUUKA_IRA_ADAPTER=/path/export` to load both trained codebooks and LoRA,
or set only `YUUKA_IRA_BOOKS=/path/export` to evaluate the same codebooks
without adapters. `YUUKA_IRA_NO_REUSE=1` selects the per-token retrieval
control. Tests remain opt-in and production dispatch is unchanged.

## Budget and candidate-pool sweep

The optional diagnostic flags now support a fixed exact-attention budget
of 1024, 2048 or 4096 tokens, independent of the context length. The wide
selector probes 16 buckets per table, samples 32 postings per bucket and
128 uniformly spaced blocks, then deduplicates and reranks a fixed-size
pool. The original 1024-token, 8-probe, 16-posting, 32-uniform configuration
remains the default. The GPU selection list and split-key partial buffers
are sized from the chosen budget. The same codebooks are used for both
narrow and wide selectors. No LoRA is required.

Same quantized Qwen3.6 IQ2_XXS model on aia1, WikiText stream, BF16
codebooks exported from pilot v2, 512-token prefill chunks and 64 forced
continuation tokens, shared decode tile selection, no adapters:

| Context | Budget | Selector | Dense pp tok/s | IRA pp tok/s | Dense tg tok/s | IRA tg tok/s | Prefill KL | Decode KL |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32768 | 1024 | narrow | 702.150 | 1422.709 | 43.561 | 56.962 | .078112 | .165321 |
| 32768 | 1024 | wide | 704.645 | 1404.109 | 45.279 | 57.648 | .055713 | .176393 |
| 32768 | 2048 | wide | 701.859 | 1332.364 | 44.075 | 58.797 | .017859 | .056625 |
| 32768 | 4096 | wide | 659.336 | 1232.526 | 45.023 | 57.403 | .011005 | .041185 |
| 65536 | 1024 | narrow | 442.358 | 1418.195 | 35.643 | 63.239 | .177625 | .704053 |

The 64K run demonstrates 3.2060x prefill and 1.7742x decode throughput,
but the quality degradation is substantial. Prefill CE is 1.496851
dense vs 1.556746 sparse. At 32K, the 2048/4096 wide budget CE is
1.376695/1.370721, compared with the dense CE of 1.369229. Decode top-1
agreement is 96.875%/98.4375%, respectively. The 4096 run had a slower
dense timing; use the absolute throughputs rather than extrapolating a
precise comparative speedup. All measurements are single runs, not
statistically repeated results. The earlier 8K benchmark used
quantized-trace rather than BF16-calibrated books. These measurements
are not a task-level quality guarantee.

The matched-codebook ablation from the preceding run at 32K showed that
the BF16 codebooks alone outperform the quantized-trace books in forced
decode KL (.165321 versus .321623), while adding the BF16-trained LoRA
increases decode KL to .175100 and reduces throughput from 56.962 to
34.854 tok/s. Prefill KL with the adapter increases to .088234 from
.078112, although CE improves slightly (1.414556 vs 1.432886). These
results do not justify deploying the adapter by default.

Set `YUUKA_IRA_BUDGET=2048` or `4096` and `YUUKA_IRA_WIDE=1` to
reproduce the larger-budget comparisons. The normal inference path is
unchanged. The new opt-in `TestGPURealIRARetrieval` uses three distinct
six-digit values inserted at 10%, 50%, and 90% depth in independent
offsets of the held-out text stream. It applies the Qwen chat template,
uses greedy decode, scores exact stripped answers separately for each
path, and resets the same session between cases. This is a small
controlled retrieval diagnostic, not a standard RULER score.

A 64K/128K 2048-token quality sweep and the retrieval diagnostics have
been launched serially; the first 128K attempt at the original budget
stopped at the resource guard after completing 64K. No 128K result
is claimed yet.

## 128K scaling and head-balanced routing

The longer 2048-token wide-selector run completed with BF16-calibrated
books, no LoRA, the same IQ2_XXS GGUF and WikiText document stream:

| Context | Dense pp tok/s | IRA pp tok/s | Dense tg tok/s | IRA tg tok/s | Prefill KL | Decode KL |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32768 | 701.859 | 1332.364 | 44.075 | 58.797 | .017859 | .056625 |
| 65536 | 441.459 | 1333.085 | 35.177 | 57.872 | .068547 | .228485 |
| 131072 | 248.499 | 1337.649 | 22.766 | 59.598 | .242881 | .283709 |

The 128K speedup is 5.3829x prefill and 2.6178x decode; sampled prefill CE
increased from 1.558394 to 1.822517. Prefill top-1 agreement is .812500,
forced decode agreement .921875. All are single dense-first runs, sampled
every 512 tokens and 64 forced continuation steps, not full-corpus
perplexity or task-quality claims. The 8K exact-answer diagnostic passed
3/3 on both paths for 1024 and 2048 wide budgets; the 32K diagnostic
passed 3/3 on both paths for 2048 wide. All cases use different answers
and 10%, 50%, and 90% insertion depths on the same held-out source stream.

The new `head_balance.py` trace probe compares shared-head score
aggregation at all sampled positions from 8K through 32K. A mean of
the four per-head softmax distributions over eligible bucket centers
and then over the deduplicated bounded candidate pool is better than
the raw maximum dot score on the training trace and both held-out traces.
The BF16 pilot-v2 codebooks are frozen throughout; teacher attention mass
is used only to evaluate the selected block lists.

| Trace | Budget | Max-dot mean mass | Mixture mean mass | Max-dot mean weakest head | Mixture mean weakest head |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training source | 1024 | .56918 | .58338 | .41279 | .42504 |
| Training source | 2048 | .65822 | .67211 | .52643 | .54024 |
| Held-out code | 1024 | .75107 | .76132 | .61399 | .62414 |
| Held-out code | 2048 | .80811 | .81701 | .69699 | .70659 |
| WikiText | 1024 | .73679 | .74651 | .60649 | .61675 |
| WikiText | 2048 | .79230 | .80117 | .68592 | .69369 |

`YUUKA_IRA_BALANCED=1` enables the corresponding HIP implementation.
It uses the same bounded candidate count and exact-token budget, stable
FP32 max-subtracted normalization, and explicitly masked duplicates and
ineligible postings. This is an optional approximation to per-head
attention mass, not the dense teacher. The independent CPU selection
probe `bench/hip/ira_balance_probe.hip` uses double-precision scoring,
random deterministic inputs, empty buckets and future postings; all 12
position/budget combinations (0,127,8197,32768 crossed with
1024/2048/4096) matched exactly on all four groups on gfx1151.

```sh
hipcc -O3 -std=c++17 --offload-arch=gfx1151 \
  -Ibackend/hip/bridge -Ikernels/hip bench/hip/ira_balance_probe.hip \
  -o /tmp/ira_balance_probe
/tmp/ira_balance_probe
```

The diagnostic now also allows `YUUKA_IRA_DECODE_BUDGET=4096` independent
of the prefill budget and `YUUKA_IRA_REFRESH=1/2/4/8/16` (default 16).
The buffer capacity covers the maximum of the two budgets; selection
reuse is confined to one absolute refresh interval and never crosses a
16-token tile boundary. Prefill and reset invalidate reuse. This makes
it possible to trade decode quality for bounded extra computation without
making all prefill tokens more expensive. Original defaults and normal
dispatch remain unchanged. HIP compilation, Go tests/vet, adapter parity
and dense regressions passed; the end-to-end mixture/refresh sweep is a
separate experiment and should be evaluated before selecting new defaults.

## Full-model routing ablation, layer budgets, and explicit runtime

The balanced score that improved the offline mass proxy regressed full-model
quality. On the 32K WikiText stream, same BF16-calibrated codebooks and
2048 wide prefill budget, no adapters:

| Selector | Decode budget | Refresh | pp tok/s | tg tok/s | Prefill KL | Decode KL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Max dot | 2048 | 16 | 1332.364 | 58.797 | .017859 | .056625 |
| Head mixture | 2048 | 16 | 1153.002 | 58.674 | .060747 | .272779 |
| Head mixture | 4096 | 16 | 1250.529 | 57.656 | .060747 | .154580 |
| Head mixture | 4096 | 4 | 1318.461 | 48.500 | .060747 | .136022 |

Keep max-dot retrieval as the default. Higher teacher-mass proxy alone
does not justify deployment.

`layer_budget.py` solves the exact discrete allocation problem under a
fixed sum of budgets, using only the training trace. The DP and brute
force unit tests passed. For ten layers and total budget 20480, maximizing
mean attention mass over the available 1024/2048/4096 choices selected
2048 for every layer. Both held-out proxy scores were therefore unchanged.
Full-model equal-sum ablations (32K, max-dot wide, same books, both prefill
and decode layer overrides):

| Allocation | Dense pp tok/s | IRA pp tok/s | IRA tg tok/s | Prefill KL | Decode KL |
| --- | ---: | ---: | ---: | ---: | ---: |
| Uniform | 701.859 | 1332.364 | 58.797 | .017859 | .056625 |
| Early-heavy | 839.676 | 1338.806 | 55.433 | .020840 | .064628 |
| Late-heavy | 715.595 | 1337.863 | 58.807 | .027518 | .126521 |

Early-heavy raises layers 3,7 to 4096 and lowers 27,31,35,39 to 1024.
Late-heavy raises 35,39 to 4096 and lowers 3,7,11,15 to 1024.
All other layers use 2048. Neither heuristic improves KL. Individual
dense timings fluctuate substantially, so do not overinterpret their
ratios. These results do not rule out other model-loss-sensitive
allocations.

The HIP single-request `Runtime.EnableIRA(IRAOptions{...})` now allows
explicit opt-in with separately configurable prefill/decode layer maps.
It validates compatible geometry and finite FP32 books, copies the
caller-owned maps, allocates per-layer state transactionally, and builds
both refresh and reuse plans. It rejects changing the prefill chunk
after activation. The caller must supply codebooks from a compatible
model; file validation does not identify the training source or prove
quality. CLI `run` and `bench` expose `--ira-books`,
`--ira-prefill-budget`, `--ira-decode-budget`, `--ira-refresh`,
`--ira-wide`, and `--ira-balanced`. Explicit IRA CLI mode defaults
to 2048 wide, max-dot, refresh16, unlike the research diagnostic defaults.
F16 KV, a 32-aligned capacity and non-speculative generation are required.
No normal dense dispatch changes. The single-request API still does not
support snapshot/restore, graph capture, scheduler sessions or prefix
cache reuse. The actual 35B CLI smoke generated "Paris, a city renowned
for its iconic" for a short completion prompt. Go tests/vet and HIP
regressions passed. The optional partial-codebook activation rollback
test is included in the new repeated A/B job.

```sh
go build -tags hip -o /tmp/yuuka-ira ./cmd/yuuka
/tmp/yuuka-ira run --backend hip --ctx 32768 --model /path/model.gguf \
  --ira-books /path/books --ira-prefill-budget 2048 \
  --ira-decode-budget 4096 --prompt 'The capital of France is'
```

The research test environment accepts `YUUKA_IRA_LAYER_BUDGETS` and
`YUUKA_IRA_LAYER_DECODE_BUDGETS`, comma-separated zero-based layer:budget
pairs. `YUUKA_IRA_VALIDATE_FAILURE=1` attempts activation with a partial
book directory before enabling the valid books.

## Independent llama.cpp same-token reference

Built public pinned revision b1b770d90d94cad9e9ea5b993bdbc383a522fb28
from archive SHA256
ae8556670b17c25931cd39eb7c95617650eaf6091bbcff206750583ddde1acb4
on aia1 using GGML_HIP=ON, AMDGPU_TARGETS=gfx1151. No changes to the
other user's llama.cpp installation or serving process. The reference
driver consumes exactly the Go-tokenized WikiText token IDs (297054
little-endian int32 IDs, SHA256
b0765fc731784d40d50e0396cac5f14b3f6f7892453f7495e99dcbddbdc2aef3).
Same GGUF, GPU, F16 KV, 512-token logical/physical batch, logits copied
at every 512-token boundary, 64 forced continuation tokens, all 41
model layers GPU-offloaded. Reference Flash Attention enabled. Model
loading and context setup excluded from timing; logits copy included.

| Context | llama pp tok/s | llama tg tok/s | llama pp CE | IRA pp tok/s (prior run) | IRA tg tok/s (prior run) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8192 | 1310.749 | 52.973 | 2.153086 | not yet matched | not yet matched |
| 32768 | 922.660 | 53.323 | 1.342242 | 1332.364 | 58.797 |
| 65536 | 658.259 | 45.812 | 1.492121 | 1333.085 | 57.872 |

The first reference results give approximately 1.44x/2.03x prefill
and 1.10x/1.26x decode at 32K/64K against the prior 2048-wide max-dot
IRA runs, but different measurement rounds and approximate attention
mean this is not a repeated quality-matched performance result.
Llama and Yuuka also differ in their dense numerical behavior.
Matched serial repeat runs are separate ongoing experiments.

```sh
# Export IDs without GPU execution.
YUUKA_TRACE_MODEL=/path/model.gguf YUUKA_TRACE_PROMPT=/path/text.txt \
YUUKA_IRA_IDS=/tmp/tokens.i32 go test -tags hip ./engine/gpu \
  -run '^TestIRAExportReferenceTokens$' -v
# Use the pinned llama.cpp source and its HIP build.
REF=/path/to/llama.cpp
LIB=$REF/build/bin
g++ -O3 -std=c++17 -I"$REF/include" -I"$REF/ggml/include" \
  bench/hip/ira_llama_reference.cpp -L"$LIB" -Wl,-rpath,"$LIB" \
  -lllama -o /tmp/ira_llama_reference
LD_LIBRARY_PATH="$LIB:${LD_LIBRARY_PATH:-}" /tmp/ira_llama_reference \
  /path/model.gguf /tmp/tokens.i32 64 8192 32768 65536 32768
```

## Long-context quality adaptation (2026-12-04)

The larger adaptation run uses `train_quality.py` and `streaming_ivf.py`.
The training student matches the CUDA wide selector geometry: two tables,
64 buckets, 16 probes, 32 postings per probe, 128 uniform candidates,
64 exact blocks, shared four-head/16-token tiles, and a dense prefix
of 16384 tokens. The full-rank base remains frozen; Q/K/V/O rank-32
LoRA has 2,162,688 trainable parameters in Qwen3.5-0.8B. Sparse backward
recomputes each bounded tile chunk and scatters FP32 gradients rather than
retaining all gathered K/V activations. CPU forward/backward parity and
hybrid causality tests passed.

The data manifest pins Salesforce/wikitext, configuration
wikitext-103-raw-v1, revision b08601e04326c79dfdd32d625aee71d232d685c3.
Training text is the first 32 MiB (complete rows) of train-00000-of-00002;
validation is the entire validation-00000-of-00001 shard. Serialize each
text field followed by a newline. The resulting text hashes are
5fe117750e23552a962968f2c255745eec9edafdb1b3c9577fe9fe70641b2325
and a42356f6a8ff1d25daf25ec9db49e10a537c265581b61c74604bb63231dee719.
The script also uses separate standard-library file lists for code and
independent random seeds for synthetic retrieval training and validation.
The training corpus has 7,674,846 text and 220,185 code tokens; validation
has 261,285 text and 68,968 code tokens on Python 3.12.

The frozen teacher uses the original dense weights. Logit supervision
samples mostly sparse-tail positions, with dense-prefix retention
positions and increased weight on synthetic answer tokens. Checkpoints
store router/adapter/optimizer/RNG states and the corpus manifest.
The synthetic answer metric is teacher-forced exact token agreement,
not free-generation accuracy. The base 0.8B model itself answered none
of the six baseline synthetic questions exactly, so this is not a
sufficient standalone measure of long-context capability.

Run on ise2 GPU 0 (RTX 3090, Torch 2.6.0+cu124, Transformers 5.13.0):
pinned public Qwen3.5-0.8B revision
2fc06364715b967f1860aea9cf38778875588b17, weight SHA256
04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696.
The initial run uses BF16, seed 2041, 1000 planned steps, lengths
20480/24576/32768, calibration 4x16384, learning rate 5e-5,
192 sampled logit positions plus terminal/answer positions.
Evaluation is scheduled every 100 steps. A separate 4-step 6144-token
smoke run on GPU 1 verified real model backward and optimizer updates.

| Held-out case | Dense CE | Unadapted IRA CE | KL | Sparse-tail KL |
| --- | ---: | ---: | ---: | ---: |
| 20480 text | 2.692966 | 2.749599 | .038078 | .050683 |
| 20480 code | .978860 | 1.002814 | .036031 | .047958 |
| 32768 text | 2.815582 | 2.883086 | .051240 | .068202 |
| 32768 code | 1.185248 | 1.192931 | .028258 | .037612 |

These are pre-adaptation measurements, not evidence of improved quality.
Training and evaluation use an aligned dense-prefix policy and full
sequence attention, not cached decode. The current experiment does not
establish 35B, 128K, quantized, or free-generation quality. Exporting
rank-32 adapted weights for vLLM and evaluating the identical checkpoint
on long-context benchmarks remain necessary.
