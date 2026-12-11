# mometal (Caiioo Fork)

[![CI](https://github.com/Caiioo-ai/mometal/actions/workflows/ci.yml/badge.svg)](https://github.com/Caiioo-ai/mometal/actions/workflows/ci.yml)
![Platform](https://img.shields.io/badge/macOS-15%2B%20Apple%20Silicon%20(M1%E2%80%93M5)-black)
![Language](https://img.shields.io/badge/C%2B%2B20%20%2F%20Metal%20%2F%20ANE-blue)
![License](https://img.shields.io/badge/license-MIT-green)

> **Fork Notice & Attribution:** This repository is the **Caiioo fork** of [`tinjakr/mometal`](https://github.com/tinjakr/mometal) by **Rijad Tinjak** ([starmo.ai](https://starmo.ai)), released under the [MIT License](LICENSE). All fork additions are structured as clean, incremental MIT-licensed commits on top of upstream `main` (`afdfa90`) for easy review or selective upstreaming. See [`CAIIOO_FORK_NOTES.md`](CAIIOO_FORK_NOTES.md) for full architecture notes, commit breakdown, and verification results.

A zero-dependency C++20, Objective-C++, Metal, and Apple Neural Engine (ANE) inference engine for Apple Silicon.

`mometal` pairs **Apple Neural Engine prompt prefill** with **offline-compiled Metal GPU decode kernels**, **lossless DFlash 2 speculative decoding**, and **paged Radix KV prefix caching** — serving both **OpenAI** and **Anthropic** HTTP APIs in a single native binary with sub-second startup.

---

## What This Fork Adds

On top of upstream [`tinjakr/mometal`](https://github.com/tinjakr/mometal) (`afdfa90`, which includes Qwen4 multimodal vision/3D M-RoPE and `<think>` repetition-loop protection), this fork adds seven self-contained, cherry-pickable commits:

1. **Long-Stream Metal Memory Leak Fix (`@autoreleasepool`):** Wraps Qwen4 forward and speculative command-buffer hot paths in `@autoreleasepool`, eliminating a 40+ GB `IOAccelerator` leak on long multi-hour `mometal serve` streams.
2. **Agentic Prefix-Cache Pinning & Always-Split `N-1`:** Pins hot RAM snapshots as `MTLPurgeableStateNonVolatile` under normal memory pressure (reverting immediately under `WARN`/`CRITICAL`), persists explicit `cache_breakpoints` to disk, and splits `N-1` on short follow-up turns for low-latency multi-turn prefix reuse.
3. **Public-Frameworks-Only Build (`-DMOMETAL_PUBLIC_FRAMEWORKS_ONLY=ON`):** Opt-in CMake flag (`make release-public`) compiling out all Apple `PrivateFrameworks` `dlopen` calls, `csr_get_active_config`, and `com.apple.aned` probing for notarized distribution and Mac App Store compliance.
4. **Per-Tensor Dynamic / Mixed-Bit MLX Affine Quantization (Qwen4-35B-A3B):** Full support for `bits ∈ {3, 4, 5, 6, 8} × group_size ∈ {32, 64, 128}` plus unquantized `BF16`/`F16` across GDN, QSA/Full Attention, HyperConnections, routed/shared MoE, mmap PLE n-gram tables, LM head/BitScreen, MTP, DFlash 2, and Looped `T=3` — enabling dynamic-quant checkpoints such as `unsloth/Qwen4-35B-A3B-MLX-4bit`, `mlx-community/Qwen4-35B-A3B-oQ4e-mtp`, and `mlx-community/Qwen4-35B-A3B-oQ3e-mtp` while preserving upstream's exact `Q4_G64` fast path.
5. **Apple M5 Metal 4.0 NAX Dynamic-Quant Prefill Kernels:** Extends `mpp::tensor_ops::matmul2d` beyond `Q4_G64` to all 15 affine schemes plus `BF16`/`F16` for dense linear, mixed-scheme SwiGLU, LM head argmax, and routed/shared MoE prefill (with automatic Metal 3.0 fallback).
6. **`Qwen4Model::rewind_to` Exact-Snapshot Guard:** Verifies an exact, non-purged snapshot at `target_pos` before calling `restore_best_ram_snapshot`, preventing unsnapshotted `rewind_to` calls from silently rolling back state to an earlier snapshot.
7. **CLI `--image` / `-i` & Qwen4 Vision/M-RoPE Test Suite:** Adds repeatable `--image` / `-i` support to `mometal run` and a 34-assertion GPU & integration suite (`tests/test_qwen4_vision.mm`) covering lazy ViT layouts, 3D M-RoPE FP64 parity & 1D bit-identity, multimodal scatter, snapshots, `rewind_to`, and `MICACHE3` v2 round-trips.

See [`CAIIOO_FORK_NOTES.md`](CAIIOO_FORK_NOTES.md) for the complete technical breakdown.

---

## Core Engine Highlights (Upstream `tinjakr/mometal`)

- **Fast out of the box on Qwen4-35B-A3B (4-bit, KV8, M4 Max):** up to **`235 tok/s`** greedy (`315 tok/s` high-accept coding), **`227 tok/s`** sampled (`T=0.7`), **`2,606 tok/s`** ANE prefill, and **`144 tok/s`** sampled with `--loop T=3` (72 effective layers) — with **100% lossless** distribution (`eval-ppl = 2.7444`, GPU-vs-ANE `KL = 7.3e-9`).
- **Heterogeneous ANE + GPU execution:** Runs bulk prefill projections on Apple's Neural Engine overlapped with Metal GPU attention and MoE compute (`IOSurface ↔ MTLBuffer`, `MTLSharedEvent`). Works with macOS SIP enabled; optional experimental single-copy ANE-Share eliminates duplicate weights on Qwen3.8.
- **Lossless speculative decoding:** Block-8 DFlash 2 with Bayes-optimal dynamic verify horizon (`DynHorizon`), GPU sampled candidate compaction, adaptive 1-bit BitScreen full-vocabulary head, SuffixCache / Wide-DAG prompt lookup, and 1-layer MTP fallback.
- **Zero runtime dependencies:** Pure C++20 / Objective-C++ against Apple system frameworks (`Metal`, `Foundation`, `CoreML`, `IOSurface`, `ImageIO`). No Python, no MLX, no external JSON/HTTP libraries, `< 0.8 s` cold start.
- **Drop-in OpenAI, Anthropic & Open WebUI server:** `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/v1/messages`, `/v1/messages/count_tokens`, `/v1/messages/prewarm`, streaming `reasoning_content`, tool calls, vision, RAM COW snapshots (`0.8–2.9 ms` restore), and checksummed `MICACHE3` disk prefix caching.

---

## Quickstart

Requires **macOS 15.0+** on **Apple Silicon (M1–M5)**, Xcode Command Line Tools, and CMake `>= 3.24`. (Install Apple's offline Metal toolchain via `xcodebuild -downloadComponent MetalToolchain` to embed precompiled `.metallib` shaders into the binary; otherwise shaders compile and cache at runtime.)

### 1. Build

```bash
git clone https://github.com/Caiioo-ai/mometal.git
cd mometal
make                 # Default Release build (ANE + Metal) into build/mometal
make release-public  # Optional: public Apple frameworks only into build-public/mometal
make test            # Run the full CPU + Metal GPU ctest suite
make test-cpu        # Run pure-C++20 CPU & invariant tests only
```

Optional system install (`mometal` + precompiled shaders into `/usr/local`):

```bash
make install
```

### 2. Download a Qwen4 MLX Checkpoint

```bash
# Dynamic mixed-bit quant (recommended on 48 GB+ Macs for tool use & reasoning):
hf download unsloth/Qwen4-35B-A3B-MLX-4bit

# Or uniform 4-bit (runs with ANE prefill + Tile288 fast path):
hf download mlx-community/Qwen4-35B-A3B-4bit

# DFlash 2 speculative drafter (auto-discovered from HF cache):
hf download RadixArk/Qwen4-35B-A3B-Dflash2

# Optional: recurrent-depth loop adapter (T=2 / T=3):
hf download sliderforthewin/Looped-Qwen4-35B-A3B
```

### 3. Run or Serve

`mometal` resolves local paths, locally cached HuggingFace `org/repo` IDs, and built-in aliases (`qwen4`, `qwen3.8`):

```bash
# Serve Unsloth dynamic-quant Qwen4 + auto-discovered DFlash 2 on :8089
./build/mometal serve unsloth/Qwen4-35B-A3B-MLX-4bit \
  --cache-dir ~/.cache/mometal-prefix \
  --port 8089

# Serve uniform 4-bit Qwen4 (with ANE prefill + DFlash 2)
./build/mometal serve qwen4 \
  --cache-dir ~/.cache/mometal-prefix \
  --port 8089

# With T=3 recurrent-depth looping (72 effective layers)
./build/mometal serve unsloth/Qwen4-35B-A3B-MLX-4bit --loop --port 8089

# Multimodal one-shot inference with local image(s)
./build/mometal run unsloth/Qwen4-35B-A3B-MLX-4bit -i /path/to/image.png -p "Describe this image." --temp 0

# Interactive terminal chat, one-shot prompt, or benchmark
./build/mometal chat  unsloth/Qwen4-35B-A3B-MLX-4bit --temp 0.7 --top-p 0.95
./build/mometal run   qwen4 -p "Write a C++20 SPSC ring buffer." --temp 0.7
./build/mometal bench unsloth/Qwen4-35B-A3B-MLX-4bit --prompt-tokens 256 --gen-tokens 128 --temp 0
```

---

## Benchmarks (Upstream Baseline — Apple M4 Max, 48 GiB, KV8)

### Qwen4-35B-A3B (`mlx-community/Qwen4-35B-A3B-4bit` + `RadixArk/Qwen4-35B-A3B-Dflash2`)

| Workload | Mode | Throughput | Quality / Notes |
|---|---|---:|---|
| Plain `M=1` Decode (no drafter) | `--no-loop`, greedy | **`161–168 tok/s`** | `5.75 ms` min/tok |
| C++ Code — Greedy (`T=0`) | `--no-loop`, DFlash 2 | **`231–235 tok/s`** | `2.63 tok/rnd`, bit-exact |
| C++ Code — Sampled (`T=0.7, p=0.95`) | `--no-loop`, DFlash 2 | **`225–227 tok/s`** | Exact target distribution |
| C++ Code — Instruct (`T=0.7, p=0.8, pp=1.5`) | `--no-loop`, DFlash 2 | **`197 tok/s`** | Penalized GPU verify |
| Prose (`mometal bench`, 256p/256g) | `--no-loop`, DFlash 2 | **`213 tok/s`** | `2.37 tok/rnd` |
| Python LRU (high-accept coding) | `--no-loop`, DFlash 2 | **`304–315 tok/s`** | `4.96 tok/rnd` |
| Full 248k Vocab (`DF_VOCAB=0`) | `--no-loop`, BitScreen | **`233 / 225 tok/s`** | Zero full-vocab penalty |
| Looped `T=3` (72 visits), Sampled (`T=0.7`) | `--loop auto`, DFlash 2 | **`144 tok/s`** | `2.83 tok/rnd` (`158–182` greedy LRU) |
| 4k / 16k Prefill (3-Slot ANE) | `--no-loop`, FP16 ANE | **`2,606 / 2,482 tok/s`** | `mean_kl = 7.25e-9`, `100%` top-1 |
| 4k / 16k Prefill (Loop-Aware ANE) | `--loop T=3`, FP16 ANE | **`1,348–1,499 / 1,365 tok/s`** | `mean_kl = 7.29e-9`, `100%` top-1 |

See [`docs/benchmarks.md`](docs/benchmarks.md) for the complete upstream Qwen4 breakdown and Qwen3.8 head-to-head comparison against `mlx-lm` and `Splash`, and [`CAIIOO_FORK_NOTES.md`](CAIIOO_FORK_NOTES.md) for fork verification metrics across dynamic-quant checkpoints.

---

## Using with Open WebUI & API Clients

### Open WebUI

Start `mometal serve` (binding `0.0.0.0` if Open WebUI runs in Docker):

```bash
./build/mometal serve qwen4 --host 0.0.0.0 --port 8089 --temp 0.7 --top-p 0.95
```

Connect Open WebUI to `http://127.0.0.1:8089/v1` (native `uvx open-webui serve`) or `http://host.docker.internal:8089/v1` (Docker) with any dummy API key (`local`). Thinking blocks stream via `delta.reasoning_content` and can be switched per chat or per model preset with `reasoning_effort` (`none`, `low`, `high`, `xhigh`).

### curl (OpenAI & Anthropic APIs)

```bash
# OpenAI chat completions (with reasoning effort)
curl http://127.0.0.1:8089/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen4-35B-A3B-4bit","reasoning_effort":"low","messages":[{"role":"user","content":"Explain Radix KV caching."}]}'

# Anthropic Messages API
curl http://127.0.0.1:8089/v1/messages \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen4-35B-A3B-4bit","max_tokens":256,"messages":[{"role":"user","content":"Hello!"}]}'
```

---

## Supported Models

| Family | Architecture | Acceleration | Max Context |
|---|---|---|---|
| **Qwen4-35B-A3B** (`qwen4`) | 40L hybrid (30 GDN + 10 QSA), 256-expert MoE, HC=4, 3-gram PLE, Vision | Uniform 4-bit: 3-slot CoreML ANE + DFlash 2 + `DynHorizon` + Loop `T=3` + `--edit`; Dynamic mixed-bit (`3/4/5/6/8-bit` + `BF16`/`F16`): Metal 3.0 / M5 Metal 4.0 NAX + DFlash 2 + Loop `T=3` + Vision | 1M (paged Radix KV8/4/16) |
| **Qwen3.5 / Qwen3.8** (`qwen3.8`) | Dense hybrid linear/full-attention + Vision encoder | CoreML ANE or single-copy ANE-Share + DFlash 2 + optional Quest | 128k+ (paged Radix KV8/4/16) |
| **Inkling 2 Mini** | Dense hybrid + NVFP4 activation rounding | Metal 3.0/4.0 + MTP-3 | 128k |
| **Liquid LFM3 1.7B** | Hybrid conv/attention | Metal 3.0 | 128k |

---

## Project Layout & Documentation

```text
mometal/
├── src/
│   ├── cli/        # CLI entry point, HF cache/alias resolution, --image handling
│   ├── server/     # OpenAI & Anthropic HTTP server, SSE, prewarm
│   ├── core/       # Metal runtime, dynamic quant specs, sampler, Radix KV, MICACHE3, vision
│   ├── blocks/     # Shared LinearExec, GdnExec, AttnExec execution blocks
│   ├── spec/       # BitScreenHead, SpecRunner, SuffixCache, DynHorizon
│   ├── text/       # Pure-C++20 tokenizer, chat templates, output FSM
│   ├── ane/        # CoreML ANE prefill, single-copy ANE-Share, NEON pack builder
│   └── models/     # qwen4/, qwen38/, inkling2/, lfm3/, dflash.mm
├── shaders/        # Offline-compiled Metal 3.0 / 3.1 / 4.0 shaders
├── tests/          # CPU + Metal GPU ctest regression & numerical-parity suite
├── benchmarks/     # Reproducible head-to-head and Quest quality harnesses
├── docs/           # Architecture, Qwen4, ANE-Share, benchmarks, configuration, reference configs
└── CAIIOO_FORK_NOTES.md  # Detailed Caiioo fork stack, verification & audit notes
```

- [Caiioo Fork Notes](CAIIOO_FORK_NOTES.md) (7-commit stack on `afdfa90`, dynamic quant, M5 NAX, `rewind_to` fix, `--image` + vision test suite, public-frameworks audit)
- [Architecture Overview](docs/architecture.md)
- [Qwen4-35B-A3B Guide](docs/qwen4.md) (QSA, GDN, DFlash 2, `DynHorizon`, Loop `T=3`, `--edit`, RAM sizing)
- [ANE Prefill & Single-Copy ANE-Share](docs/ane-share.md) (SIP-safe CoreML, `model.hwx` sharing, M1–M5 `nf4`/`hf4`/`lut4`)
- [Full Benchmarks & Head-to-Head](docs/benchmarks.md) (Qwen4 full matrix & Qwen3.8 vs `mlx-lm` / `Splash`)
- [CLI, HTTP API & Environment Reference](docs/configuration.md)
- [Contributing](CONTRIBUTING.md)

## License

Released under the [MIT License](LICENSE) (Copyright © 2026 Rijad Tinjak / starmo.ai; all Caiioo fork additions contributed under the same MIT License).
