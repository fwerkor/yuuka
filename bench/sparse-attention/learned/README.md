# Learned content-routed sparse attention

This independent research implementation follows the public properties of
[Subquadratic Sparse Attention](https://subq.ai/introducing-subq-savant):
content-dependent selection whose cost is subquadratic, then exact softmax over
selected tokens, with learned routing and model adaptation. SubQ has not
published the proprietary selector, so this is not a reproduction of it.
See also the independent [content-routed SSA research](https://github.com/jonsmirl/ssa).

## Implementation

Each GQA KV head has a learned projection assigning causal key-block summaries
to a bucket; each query head probes a bounded number of buckets. A sorted
(bucket, position) index and binary search select eligible completed blocks.
Local blocks and the first attention-sink block are disjoint from the remote
selection; the final mask prevents access to future tokens. The exact attention
budget is constant for a fixed configuration. The selector plus sparse
attention reference has O(n log n) prefill work (fixed head dimension and
budgets). A streaming hash index could remove sorting and binary searches, but
is not implemented. The eager Transformers pilot can still construct a dense
causal mask, and the router teacher loss computes dense scores; neither the
whole training loop nor the existing Yuuka HIP runtime is subquadratic yet.

`ssa.py` implements the PyTorch router, teacher loss, and differentiable sparse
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
python -m unittest -v test_ssa test_trace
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
