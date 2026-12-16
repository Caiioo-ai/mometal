# Qwen4-35B-A3B Architecture & Features

`mometal` provides first-class native Metal + ANE support for `mlx-community/Qwen4-35B-A3B-4bit` (and `mlx-vlm` variants such as abliterated checkpoints), including its hybrid recurrent/sparse-attention backbone, 256-expert MoE, 3-gram PLE table, DFlash 2 speculative decoding, Open-Channel recurrent-depth looping, and exact FP32 runtime output editing.

## Model Execution Pipeline

- **40-layer hybrid trunk (`30` Gated DeltaNet + `10` QSA attention):**
  - **Gated DeltaNet (GDN):** Chunkwise FP32 WY recurrence on prefill; fused ping-pong FP32 verify tape on speculative decode (`M = 1..8`).
  - **Qwen Sparse Attention (QSA):** Exact causal dense attention up to `indexer_budget` (`2048` tokens); past `2048`, each query attends to the top-512 four-token blocks scored by the QSA indexer plus its own partial block, supporting up to `1,048,576` tokens on paged `KV8`/`KV4`/`KV16` Radix KV slabs.
  - **Register-direct zero-`sKV` QSA kernels:** Unpacks paged KV directly into registers without threadgroup KV staging (`2.9–5.2 KB` TG memory), using `BK=16` 2-way ILP for decode/splits and `BK=32` for prefill.
- **4-stream HyperConnections (`HC=4`) & 256-expert MoE (`K=8` + shared):**
  - Register-direct MMA kernels eliminate the `M = 3..8` speculative verification cliff across PLE (`M=5..8`), fused multi-segment branch inputs, fused output+HC inject, LM head (`M=3..8`), and fused MoE router + shared SwiGLU (`q4d_moe_router_nb`, flat `~0.34 ms` across 40 cold layers for `M = 3..8`).
  - HyperConn uses the widest small-batch row block supported by both projections for their respective weight alignments and quantization schemes. On the M1 Max, the unaligned two-row Q4 down projection allows 448 threads per threadgroup and needs 512, so it runs as two single-row blocks. The aligned pair can still run together. Set `MOMETAL_HC_SMALL_BLOCK=1` to force single-row blocks or use a limit of 2–4 (default 4). This limit applies only to batches routed to the small path by `MOMETAL_HC_SMALL_MAX` (default 2). Different widths can round differently.
- **3-gram Per-Layer Embeddings (PLE):** The `~11.5 GB` n-gram table stays unwired via CPU `mmap(MADV_RANDOM)` so wired GPU weights remain `~18.2 GB`.

## Speculative Decoding (DFlash 2 + DynHorizon + PLD + MTP)

- **DFlash 2 (`--dflash auto`, default):** Auto-discovers `RadixArk/Qwen4-35B-A3B-Dflash2` (causal block-8 drafter tapping `[19, 23, 27, 31, 35]`).
- **Bayes-optimal dynamic verify horizon (`DynHorizon`, `M* ∈ [1..8]`):** Because 256-expert MoE verify cost scales sublinearly with `M`, fixed `M=8` wastes expert bandwidth when acceptance drops (e.g., sampled decoding at `T=0.7` or prose). `DynHorizon` calibrates per-position survival probabilities with a deterministic 16-bin Beta estimator and picks the throughput-maximizing verify width `M*` every round — 100% lossless.
- **GPU sampled candidate compaction:** `q4_vcompact_clear` (overlapped with `lm_head`) and `q4_vcompact_scan` filter target logits on GPU before exact Leviathan rejection sampling, eliminating 8 MiB CPU logit scans on sampled rounds.
- **Adaptive hybrid 1-bit BitScreen draft head:** Uses Q4 MMA on the active 98k vocabulary subset and automatically switches to exact-reranked 1-bit sign BitScreen (`61 MiB` vs `285 MiB`) for full 248k vocabulary coverage with zero decode penalty (`232.6 tok/s` greedy / `224.7 tok/s` sampled at full 248k).
- **SuffixCache & Wide-DAG (`PLD`):** Drafts verbatim spans from prompt/history and indexed `--suffix-dir` files; disable with `--no-pld`.
- **1-layer MTP fallback (`--mtp auto` / `--no-dflash`):** Falls back to the built-in 1-layer MTP head when DFlash 2 is absent. Because `mlx-community/Qwen4-35B-A3B-4bit` omits `mtp.*` tensors, `scripts/qwen4_mtp_fetch.py` and `scripts/qwen4_mtp_quantize.py` can fetch and quantize them from the upstream checkpoint into `~/.cache/mometal/mtp/<name>/`.

## 3-Slot ANE Prefill & Loop `T=3`

- **3-slot two-phase CoreML ANE prefill:** Works out of the box with macOS SIP enabled (builds `L_in`, `L_sh`, `L_out` packs into `~/.cache/mometal/ane/` on first run; FP16 default, `--ane-tag i8` for int8, verified via 64-bit `mometal.sum`).
- **Open-Channel Recurrent-Depth Looping (`--loop`):** Auto-discovers `sliderforthewin/Looped-Qwen4-35B-A3B` (`T=3`, looping `L12..27` for 72 effective layer visits; pass `--loop-depth 2` for 56 visits or `--loop-cd-omega 0.15` for `LoopCD-Hidden`).
  - Uses Metal 3.1 `simdgroup_bfloat8x8` MMA on M3/M4/M5 (automatic Metal 3.0 `simdgroup_half8x8` fallback on M1/M2) with a load-time folded 5-way `[S, 640]` entry+mixer projection.
  - **Loop-Aware ANE prefill** accelerates all 72 looped visits (`1,348–1,499 tok/s` at 4k, `1,365 tok/s` at 16k, `mean_kl = 7.3e-9` vs GPU).

## Runtime Output Editing (`--edit`)

Apply exact FP32 low-rank orthogonal output projections at runtime without rewriting checkpoint weights:

```bash
./build/mometal serve qwen4 \
  --edit ~/models/Qwen4-35B-A3B-OpenUncensored-edit.safetensors \
  --edit-scale 1.0
```

## Memory Sizing Guide

| Mac Unified RAM | Recommended Configuration |
|---|---|
| **32 GB – 128 GB+** | Default (`mometal serve qwen4`) — ANE prefill + DFlash 2 + KV8 out of the box (`~18.2 GB` wired GPU weights) |
| **24 GB** | GPU-only (`--ane-models off`, optionally `--no-dflash`); may need `sudo sysctl iogpu.wired_limit_mb=21504` |

## Reasoning Effort Mapping

Qwen4 maps `reasoning_effort` onto four discrete modes: `none`/`off` → `off`, `minimal`/`low` → `low`, `medium`/`high` → `high`, `xhigh` → `xhigh`.
