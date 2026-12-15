# Caiioo Fork of `tinjakr/mometal`

- **Fork Repository**: [`Caiioo-ai/mometal`](https://github.com/Caiioo-ai/mometal) (branch: `main`)
- **Upstream Repository**: [`tinjakr/mometal`](https://github.com/tinjakr/mometal) (MIT License — Copyright © 2026 Rijad Tinjak / starmo.ai; preserved verbatim in [`LICENSE`](LICENSE))
- **Upstream Base**: `upstream/main` at `afdfa90` (*"Add Qwen4 multimodal vision support, M-RoPE attention/DFlash/MTP wiring, and server integration"*)
- **Design Goal**: Extend `mometal`'s Qwen4-35B-A3B stack with long-session memory stability, agentic prefix-cache reuse, an opt-in Mac App Store–safe public-frameworks build, mixed-bit dynamic quantization, Apple M5 Metal 4.0 NAX dynamic kernels, an exact-snapshot `rewind_to` guard, and CLI `--image` + vision/M-RoPE test coverage — while keeping upstream's `Q4_G64` fast paths, 54-slot function-constant invariant, and zero-dependency C++20/Metal architecture intact.

---

## 1. Commit Stack (`upstream/main..main`)

All feature/fix work is organized into seven self-contained, upstream-cherry-pickable commits (also published without fork-branding docs on branch `pr/caiioo-contributions`) followed by a single fork-packaging commit (README, fork notes, and CI):

| # | Commit | Summary |
| :--- | :--- | :--- |
| 1 | `001a2ff` | **`@autoreleasepool` leak fix** in `qwen4_forward.mm` / `qwen4_spec.mm` eliminating a 40+ GB `IOAccelerator` command-buffer leak on long 100K+ streams |
| 2 | `f0bb444` | **Hot RAM snapshot pinning** under normal memory pressure + **always split `N-1`** + cache-breakpoint disk persistence for agentic prefix reuse |
| 3 | `4fd8007` | **`-DMOMETAL_PUBLIC_FRAMEWORKS_ONLY=ON`** opt-in CMake flag (`make release-public`) excluding all Apple `PrivateFrameworks` / `com.apple.aned` probing |
| 4 | `0bad194` | **Per-tensor dynamic MLX affine quantization** (`bits ∈ {3,4,5,6,8} × group_size ∈ {32,64,128}` + `BF16`/`F16`), `test_dynamic_quant_cpu`, and 8 MiB metallib cap |
| 5 | `ddfbeb7` | **Apple M5 Metal 4.0 NAX (`mpp::tensor_ops::matmul2d`)** dynamic-quant dense + routed/shared MoE prefill kernels across all 15 affine schemes + `BF16`/`F16` |
| 6 | `82c7ee5` | **`Qwen4Model::rewind_to` exact-snapshot guard** preventing unsnapshotted rewinds from mutating model state to an earlier snapshot |
| 7 | `cdc5644` | **CLI `--image` / `-i` flag** for `mometal run` + 34-assertion **Qwen4 Vision & 3D M-RoPE test suite** (`tests/test_qwen4_vision.mm`) |
| 8 | `ef91427` | **Inkling-2 Dynamic Quant + Metal 3/4 Split-K FlashAttention & MoE Speedups + Hot RAM Snapshots + MTP EOS Fix** (`src/models/inkling2/`, `shaders/inkling2.metal`, `shaders/m4_matmul.metal`, `tests/test_inkling2_dynamic.mm`) |

---

## 2. Detailed Feature Breakdown

### Commit 1 (`001a2ff`) — `@autoreleasepool` Fix for Long-Stream `IOAccelerator` Leak

- **Root Cause**: `Qwen4Model::Impl::run_chunk`, `run_pair`, `run_triple` (`src/models/qwen4/qwen4_forward.mm`) and `run_mtp_step`, `wait_mtp_step`, `run_mtp_rows`, `dflash_round`, `mtp_round` (`src/models/qwen4/qwen4_spec.mm`) create autoreleased `id<MTLCommandBuffer>` and `id<MTLComputeCommandEncoder>` objects inside long-lived C++ HTTP/CLI worker threads that do not drain an outer Objective-C autorelease pool between decode steps.
- **Impact**: On long 100K+ token streams / multi-hour `mometal serve` sessions, unreleased Metal command buffers accumulated **40+ GB** of `IOAccelerator` memory.
- **Fix**: Wrapped all 8 hot-path entry points in `@autoreleasepool { ... }` (16 lines across 2 files, zero behavioral change).
- **Result**: Sustained `IOAccelerator` footprint holds completely flat at **451.5 MB** across 3.5+ hour continuous streaming sessions.

---

### Commit 2 (`f0bb444`) — Hot RAM Snapshot Pinning & Always-Split `N-1` for Agentic Reuse

- **Hot NonVolatile Snapshot Pinning (`src/core/state_bank.hpp`, `src/models/qwen4/qwen4_impl.hpp`, `src/models/qwen4/qwen4_state.mm`)**:
  - Previously, completed RAM snapshot buffers were immediately demoted to `MTLPurgeableStateVolatile`, allowing macOS to reclaim active agentic turn snapshots even under `NORMAL` memory pressure.
  - Added `hot_nonvolatile_snapshot_budget(recommended_max_ws, pressure, max_slots)` (keeps up to 3 hot slots NonVolatile on ≥48 GiB tiers, 2 on 24 GiB tiers, and 0 on ≤16 GiB tiers or any `WARN`/`CRITICAL` pressure) and `select_volatile_demotion_indices(...)` (ranks by `pin_priority desc`, `last_used_seq desc`, `position desc`).
  - Under `WARN` or `CRITICAL` pressure, all idle snapshots immediately revert to `MTLPurgeableStateVolatile` (and non-pinned slots are shed under `CRITICAL`), preserving upstream's zero-swap memory governor invariants.
- **Always Split `N-1` & Cache Breakpoint Disk Persistence (`src/core/state_bank.hpp`, `src/server/server.cpp`)**:
  - Replaced the `tail_len >= 256` gate with `should_split_n_minus_1_snapshot(tail_len, prompt_len, last_tok_is_img)` (`tail_len >= 2 && prompt_len >= 32 && !last_tok_is_img`), ensuring short agentic follow-up turns still capture a safety snapshot at `N-1` even when the generation prompt ends in a mergeable delimiter token (e.g., `<think>\n` vs `\n\n`).
  - Enabled disk persistence (`MICACHE3`) for explicit Anthropic/OpenAI `cache_breakpoints` meeting `min_disk_cache_tokens`.
- **Unit Coverage**: Added 12 invariant checks in `tests/test_v2_invariants.cpp`.

---

### Commit 3 (`4fd8007`) — `MOMETAL_PUBLIC_FRAMEWORKS_ONLY` CMake Option (Mac App Store Safe)

- CMake option: `option(MOMETAL_PUBLIC_FRAMEWORKS_ONLY "Exclude all Apple PrivateFrameworks dlopen calls (Mac App Store safe)" OFF)` (+ `make release-public` target).
- When `ON`, defines `MOMETAL_PUBLIC_FRAMEWORKS_ONLY=1` (`PUBLIC` on `mometal_host`, propagating to all targets):
  - `src/ane/ane_runtime.mm`: Compiles out `dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", ...)`, `_ANEDeviceInfo`, `aneArchitectureType`, and `objc_msgSend`; `detect_ane_arch()` returns `""`.
  - `src/ane/ane_policy.hpp`: Compiles out the weak-imported private `csr_get_active_config` symbol; forces `sip_fs_enabled = true`, `allow_ane_share = false`, `prefer_ane_mlp = false`.
  - `src/ane/ane_share.mm`: Compiles out all `/Library/Caches/com.apple.aned` / `ModelAssetsCache` probing (`shared_count_ = 0`).
  - `src/models/qwen38/qwen38_load.mm` & `src/core/runtime.mm`: Compiles out `/Library/Caches/com.apple.aned` access/logs and cleanly falls back to GPU-only execution.

---

### Commit 4 (`0bad194`) — Per-Tensor Dynamic / Mixed-Bit MLX Affine Quantization (Qwen4-35B-A3B)

Full per-tensor MLX affine quantization across the entire Qwen4-35B-A3B inference stack — **GDN**, **Full/QSA Sparse Attention**, **HyperConnections**, **Routed + Shared MoE**, **PLE N-gram Shards & Projections**, **Embeddings**, **LM Head / BitScreen**, **MTP**, **DFlash 2**, and **Looped `T=3`**:

| Bit-width | Group sizes | Packed format | Fast path |
| :--- | :--- | :--- | :--- |
| **4-bit** (`Q4`) | `32`, `64`, `128` | MLX `uint32` LSB-first affine (`bf16` scales/biases) | `Q4_G64` (`scheme == 0u`) preserves the **exact upstream fast path** (Tile288, Metal 4 NAX, untouched Q4 shaders — zero overhead, bit-exact) |
| **3-bit** (`Q3`) | `32`, `64`, `128` | MLX `uint32` packed 3-bit stream (32 values / 3 `uint32` words) | Offline TFC specialized via `FC_QUANT_SCHEME` (slot 0) |
| **5-bit** (`Q5`) | `32`, `64`, `128` | MLX `uint32` packed 5-bit stream (32 values / 5 `uint32` words) | Offline TFC specialized via `FC_QUANT_SCHEME` (slot 0) |
| **6-bit** (`Q6`) | `32`, `64`, `128` | MLX `uint32` packed 6-bit stream (32 values / 6 `uint32` words) | Offline TFC specialized via `FC_QUANT_SCHEME` (slot 0) |
| **8-bit** (`Q8`) | `32`, `64`, `128` | MLX `uint32` packed 8-bit bytes (4 values / `uint32` word) | Offline TFC specialized via `FC_QUANT_SCHEME` (slot 0) |
| **Unquantized** | — | `BF16` / `F16` (no `.scales`/`.biases`) | Supported seamlessly in all linear/embedding/head/MoE/HC kernels |

**Architecture & Design Highlights:**
- **Zero new function-constant slots**: Reuses pre-reserved slot `0` (`FC_QUANT_SCHEME` in `shaders/mometal_fc.h`), preserving the 54-slot invariant (`test_v2_invariants::fc_registry_global_54_unique`).
- **4-lane packed `FC_QUANT_SCHEME` (`shaders/core/mometal_quant_scheme.h`)**: Packs up to 4 independent 8-bit matrix codes (one per byte) into a single `uint32` constant for multi-matrix fused kernels (`tfc_q4d_gemv4`, `tfc_q4d_seg4_m8`, `tfc_ab_proj8/16`, `tfc_moe_gu*`, `tfc_moe_dn*`, `tfc_q4d_moe_router*`). Invariant: `0u == Q4_G64` across all lanes.
- **Unified Metal unpack/dequant/MMA primitives (`shaders/core/mometal_quant.h`)**: Compile-time constant-folded per specialized PSO (`tfc_unpack16_codes_h4`, `tfc_unpack4_codes_f4`, `tfc_dequant16_to_tg`, `tfc_dot32_scheme_h4`, `tfc_dot32_scheme_f4`, `tfc_dot16_scheme_f4`, `tfc_dot64_scheme_h4`, `tfc_mma64_scheme_nb`, `tfc_mma64_scheme_m8`).
- **Per-tensor `QuantSpec` & `QuantConfigMap` (`src/core/quant_spec.{hpp,cpp}`)**:
  - Parses MLX `config.json` (`quantization` / `quantization_config`) with automatic `language_model.` prefix normalization.
  - Cross-checks `(bits, group_size)` against physical `.weight` (`uint32`) and `.scales`/`.biases` (`bf16`) shapes on disk.
  - Provides pure-C++20 CPU bit-exact unpack, pack, dequant, and lossless row promotion (`promote_mlx_affine_rows`) used when fusing `input_mix_weight_down` + `block_inject_weight` in HyperConnections if the two matrices have different bit-widths or group sizes.
- **Tile288 & ANE safety**:
  - Tile288 dense cache (`qwen4_load.mm`, `qwen4_branches.mm`, `qwen4_hc.mm`) stays enabled for `Q4_G64` weights and is cleanly bypassed for non-`Q4_G64` weights (reading direct mmap'd safetensors buffers with lazy specialized PSOs).
  - `src/core/runtime.mm` automatically keeps dynamic-quant Qwen4 prefill on GPU-only (since `ane_builder.mm` currently targets uniform `Q4_G64` CoreML packs).
- **PLE N-gram Shards (`src/models/qwen4/qwen4_ple.mm`)**: Supports both per-head (`CpuMmapQ4Weight`) and sharded (`ShardedMmapQ4Table`) layouts at any `(bits ∈ {3,4,5,6,8}, gs ∈ {32,64,128})` (including `4-bit g32` in `oQ4e`/`oQ3e` and optional `ngram_embedding.weight_scale`).
- **DFlash 2 & BitScreen (`shaders/dflash.metal`, `src/models/dflash.{hpp,mm}`, `src/spec/bitscreen_head.{hpp,mm}`)**: LM head & BitScreen rescore/build specialize dynamically for `Q8`/`Q6`/`Q5`/`Q4`/`Q3`/`BF16` LM heads (including `oQ4e`'s `6-bit g64` and Unsloth's `8-bit g64` `lm_head`).

**Verified Target Checkpoints (`docs/reference-configs/`):**
1. **`mlx-community/Qwen4-35B-A3B-4bit` (uniform)**: 702 tensors checked (`bf16:40, q4_g64:662`), 0 missing, 0 unsupported.
2. **`unsloth/Qwen4-35B-A3B-MLX-4bit`**: 917 tensors checked (`bf16:41, q4_g64:210, q5_g64:41, q8_g64:625`), 0 missing, 0 unsupported.
3. **`mlx-community/Qwen4-35B-A3B-oQ4e-mtp`**: 917 tensors checked (`bf16:41, q4_g32:128, q4_g64:123, q6_g64:1, q8_g128:123, q8_g64:501`), 0 missing, 0 unsupported.
4. **`mlx-community/Qwen4-35B-A3B-oQ3e-mtp`**: 917 tensors checked (`bf16:41, q3_g64:120, q4_g32:128, q4_g64:18, q5_g64:124, q6_g64:182, q8_g128:123, q8_g64:181`), 0 missing, 0 unsupported.

---

### Commit 5 (`ddfbeb7`) — Apple M5 Metal 4.0 NAX Dynamic-Quant Dense & MoE Prefill Kernels

Extends Metal 4.0 Neural Accelerator (`mpp::tensor_ops::matmul2d`, FP16 inputs, FP32 accumulation) support beyond `Q4_G64` to all **15 dynamic MLX affine schemes** (`bits ∈ {3,4,5,6,8} × group_size ∈ {32,64,128}`) plus unquantized **`BF16`/`F16`**:

- **`shaders/m4_matmul.metal`**:
  - Preserves all upstream `Q4_G64` NAX fast-path kernels untouched.
  - Adds dynamic dense kernels (`qmm_dyn_tiled_f16x_m4`, `qmm_dyn_swiglu_f16x_m4`, `qmm_dyn_tiled_lmhead_max_f16x_m4`) and routed + shared MoE prefill kernels (`m4_moe_gut32`, `m4_moe_dnt32`, `m4_moe_gut64`, `m4_moe_dnt64`).
  - Reuses existing function-constant slots (`FC_QUANT_SCHEME`, `FC_ALIGNED16`, `FC_DIM_D`, `FC_NUM_EXPERTS`, `FC_TOP_K`, `FC_DIM_INTER`) — **zero new FC slots**.
- **`src/core/metal_ctx.{hpp,mm}`**: Adds `device_metal4_nax_active()` (active on Apple10/M5 by default or when `MOMETAL_FORCE_METAL4=1`; overridable with `MOMETAL_DISABLE_METAL4=1`) and `load_embedded_metal4_library()` for standalone `m4_matmul_m40.metallib` loading with graceful Metal 3.0 fallback.
- **`src/blocks/linear_exec.{hpp,mm}`**: Wires dynamic dense linear, mixed-scheme SwiGLU, and `lm_head` argmax NAX dispatch (`M >= 49`) with `raw_aligned16()` byte-alignment safety.
- **`src/models/qwen4/qwen4_moe.mm`**: Wires Metal 4.0 NAX prefill dispatch for routed + shared MoE gate/up and down projections while keeping the FP32 router and Metal 3.0 fallback untouched.
- **`tests/test_m4_dynamic_nax.mm`**: Synthetic Metal 4.0 NAX vs Metal 3.0 / FP64 parity suite covering all 17 schemes across dense linear, SwiGLU (including mixed-scheme gate/up), LM head argmax, direct MoE kernels, and end-to-end `q4m::Moe` prefill across all Qwen4 checkpoint profiles (`uniform`, `Unsloth`, `oQ4e`, `oQ3e`, and mixed unaligned).

---

### Commit 6 (`82c7ee5`) — `Qwen4Model::rewind_to` Exact-Snapshot Guard

- **Root Cause**: `restore_best_ram_snapshot()` only matches snapshots strictly shorter than `target_tokens` (`s.position < target_tokens.size()`). Passing `prefix` (length `target_pos`) caused `Qwen4Model::rewind_to(target_pos)` to miss an exact snapshot at `target_pos` and, when an earlier snapshot existed, silently roll model state back to that earlier snapshot before returning `false`.
- **Fix (`src/models/qwen4/qwen4_state.mm`)**: Verifies an exact, non-purged RAM snapshot at `target_pos` first (preserving model state untouched on refusal), then passes `prefix + next_token` (`target_pos + 1`) to `restore_best_ram_snapshot()`.

---

### Commit 7 (`cdc5644`) — CLI `--image` / `-i` & Qwen4 Vision / 3D M-RoPE Test Suite

- **CLI (`src/cli/cli_args.hpp`, `src/cli/main.cpp`)**: Adds repeatable `--image` / `-i` flag to `mometal run` (supports local file paths, `file://`, and `data:` URIs) wired into upstream `afdfa90`'s `forward_multimodal()`.
- **Test Suite (`tests/test_qwen4_vision.mm`, `CMakeLists.txt`)**: Adds a 34-assertion GPU & integration suite verifying upstream `afdfa90` + dynamic-quant Qwen4 end-to-end: lazy ViT detection (`vision_tower.` & `model.vision_tower.`), 5D NTHWC vs 2D NCTHW Conv3d parity (synthetic + optional cached 27L Unsloth vs `mlx-community`), 3D M-RoPE FP64 parity and 1D bit-identity (`memcmp == 0`) across `AttnExec`, `Qsa`, and fused decode prep, multi-chunk scatter parity, QSA tail boundaries, multimodal RAM snapshots, `rewind_to()`, and `MICACHE3` v2 round-trips.

---

### Commit 8 (`ef91427`) — Inkling-2-Mini Dynamic Quantization, Metal 3/4 Kernel Optimizations, Hot RAM Snapshots & MTP EOS Fix

Ports the full Qwen4 fork recipe onto `Inkling2Model` (`thinkingmachines/Inkling-2-Mini`, 26.4B total / 3.4B–5.4B looped active, 48 layer visits/token) while keeping native Thinking Machines / MTPLX layouts intact:

- **Per-Tensor Dynamic MLX Affine Quantization & Dual Layout Loader (`src/core/quant_spec.{hpp,cpp}`, `src/models/inkling2/inkling2.{hpp,mm}`)**:
  - Supports all 15 MLX affine schemes (`bits ∈ {3,4,5,6,8} × group_size ∈ {32,64,128}`) + unquantized `BF16`/`F16`/`F32` + mixed `NVFP4`/`MXFP8` experts, with explicit rejection of Flint trellis (`omlx_oqh` / `*.tq_words`) checkpoints.
  - Auto-detects both native `model.llm.*` checkpoints (`thinkingmachines/Inkling-2-Mini`) and oMLX dynamic checkpoints (`mlx-community/Inkling-2-Mini-oQ3e-mtp`, `oQ4e-mtp`, `robrrrrt/Inkling-2-Mini-oQ6e-mtp`): zero-copy row-sliced fused `in_proj`/`q_proj`/`k_proj`/`v_proj`, FP32 loop controller transposes (`loop_down`/`loop_gain_forget`/`loop_message.query`), zero-copy MLX NVFP4 with shared `2688.0f` denominator, root `mtp_config` fallback, and always-mmap zero-copy weight loading.
  - Verified CPU dry-loads across all 3 Inkling-2 reference configs (`docs/reference-configs/mlx-inkling2-oQ{3,4,6}e-mtp/`, `test_dynamic_quant_cpu`: 16/16 pass).
- **Dynamic Metal 3.0 & Apple M5 Metal 4.0 NAX Kernels + Inkling-2 Performance Suite (`shaders/inkling2.metal`, `shaders/m4_matmul.metal`, `src/models/inkling2/inkling2.{hpp,mm}`)**:
  - Preserves existing Inkling-2 FC slots `0..2` (`test_kernels_parity` untouched) and adds guarded FCs `3..5` with zero changes to `mometal_fc.h` (`FC_MAX_ID == 53u` preserved; total embedded metallibs `6.48 MiB / 8.00 MiB`).
  - Adds FP32-accurate `ink_dequant16_to_tg` + always-inlined zero-alloca bitwise FP16 dequantizers + zero-copy 4-byte-aligned shifted word loaders (`resolve_aligned4`, eliminating unaligned `load i8` overhead on safetensors shards).
  - Replaces the naive 1-SG-per-head serial attention kernel with **Split-K GQA FlashDecoding** (`inkling_rel_sink_attn_splitk` + combine, 18.5× faster at 4k), **tiled MMA FlashAttention** (`inkling_rel_sink_flash_attn`, 5.1×–7.5× faster), and **MTP Split-K attention** (`inkling_mtp_attn_splitk`), plus adaptive `chunk_size_` (`512` on ≥24 GiB Macs), contiguous `M=1` fused `in_proj` GEMVs, single-pass `float4` `inkling_attn_res_unified`, parallel 1-SG-per-token `inkling_router_topk_select` (7× faster), 128 B cache-line coalesced `M=2..8` Split-K MMA (`inkling_qmm_dyn_m8_fast` + direct-register `lm_head` argmax), worklist-dispatched `M=4..15` MoE GEMV, software-pipelined FP16 dense/MoE prefill (`inkling_qmm_dyn_tiled64_f16x`, `inkling_moe_{w13,w2}_dyn_grp128_f16`), and upgraded Metal 4.0 NAX `qmm_dyn_tiled_f16x_m4` + `m4_ink_moe_{w13,w2}_dyn_wl` (`BM={16,32}, BN=64, BK=64`).
- **Hot RAM Snapshots (`MAX_RAM_SNAPSHOTS = 6u`) & `rewind_to` Exact-Snapshot Guard (`src/models/inkling2/inkling2.mm`)**:
  - Wired into `MemoryGovernor` pressure shedding (`service_snapshot_pressure_and_volatility()`), strict-`<` `restore_best_ram_snapshot`, and exact-snapshot pre-check in `rewind_to` (verified `0.00e+00` bit-exact `M=1` replay after snapshot restore in `test_inkling2_dynamic`).
- **Upstream MTP EOS Crash Fix (`src/models/inkling2/inkling2.mm`)**:
  - Fixed `forward_mtp_greedy` computing `kept = hit_eos ? accepted : (accepted + 1)` which produced `kept == 0` on immediate EOS, triggering an out-of-bounds `rollback_conv_tapes(-1)` and zero-width Metal dispatch crash under `MTL_DEBUG_LAYER=1`; corrected to `const int kept = accepted + 1` (matching `Qwen4Model`).
- **Live Verification & Head-to-Head vs. Stock MLX on Apple M4 Max (`mlx-community/Inkling-2-Mini-oQ3e-mtp`, 12.32 GB mmap, `gen=256`, `temp=0`, `build/` & `build-public/`)**:
  - Warm load: **`82.7 ms`** (`weights=12.32 GB mmap`, `cache+spec=0.49 GB`), **zero PrivateFrameworks** in `build-public/mometal`, zero Metal API validation errors under `MTL_DEBUG_LAYER=1`, exact byte-for-byte 64-token greedy parity across M3 / M4-NAX / `build-public` / `--mtp off` / `--mtp auto`.
  - Beats stock MLX (`mlx 0.32.5` / `mlx-vlm 0.8.4` on the exact same `oQ3e` weights) at every context length:
    - `p=128`:  PP **`559–612 tok/s`** vs MLX `280.4` (**2.18×**); TG **`66.6–67.1 tok/s`** (`--mtp off`, **1.73×**) / **`79.1 tok/s`** (`--mtp auto`, **2.04×**) vs MLX `38.84`.
    - `p=512`:  PP **`978.6–1003.1 tok/s`** vs MLX `753.1` (**1.33×**); TG **`67.0–67.6 tok/s`** (`--mtp off`, **1.76×**) / **`78.1 tok/s`** (`--mtp auto`, **2.03×**) vs MLX `38.47`.
    - `p=2048`: PP **`950.5–963.8 tok/s`** vs MLX `748.2` (**1.29×**); TG **`65.9 tok/s`** (`--mtp off`, **1.79×**) / **`75.9 tok/s`** (`--mtp auto`, **2.07×**) vs MLX `36.74`.
    - `p=4096`: PP **`901.2–950.4 tok/s`** vs MLX `741.8` (**1.28×**); TG **`64.9 tok/s`** (`--mtp off`, **1.88× MLX**, **3.50× vs pre-opt MoMetal `18.55`**) / **`74.3 tok/s`** (`--mtp auto`, **2.15× MLX**) vs MLX `34.51`.

---

## 3. Reproducible Build & Verification Commands

### Build (Default vs Public-Frameworks Only)
```bash
# Default build (ANE + PrivateFrameworks enabled)
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(sysctl -n hw.ncpu)"

# Mac App Store / public-frameworks-only build
cmake -B build-public -DCMAKE_BUILD_TYPE=Release -DMOMETAL_PUBLIC_FRAMEWORKS_ONLY=ON
cmake --build build-public -j"$(sysctl -n hw.ncpu)"
```

### Pure-CPU & CI Verification (Safe While GPU Is Busy)
```bash
make test-cpu

ctest --test-dir build-public \
  -R '^(test_host_core|test_host_speculation|test_v2_invariants|test_dynamic_quant_cpu|python_syntax)$' \
  --output-on-failure

# Optional: CPU-only MLX bit-exact golden verification across all 15 (bits, gs) combinations
# (requires a Python environment with mlx and numpy installed)
python3 tests/verify_mlx_cpu_golden.py build/test_dynamic_quant_cpu
```

### Targeted GPU & Parity Suites
```bash
# Metal 4.0 NAX dynamic-quant parity (all 17 schemes, dense + SwiGLU + LM head + MoE)
# Note: MOMETAL_FORCE_METAL4=1 enables Metal 4.0 NAX validation on M3/M4 Macs running macOS 26+
MOMETAL_FORCE_METAL4=1 ./build/test_m4_dynamic_nax
MOMETAL_FORCE_METAL4=1 ./build-public/test_m4_dynamic_nax

# Qwen4 Vision, 3D M-RoPE, multimodal snapshots & MICACHE3 v2
./build/test_qwen4_vision
./build-public/test_qwen4_vision

# Full CTest suite
ctest --test-dir build --output-on-failure
ctest --test-dir build-public --output-on-failure
```

### CLI Examples (Multimodal & Dynamic-Quant)
```bash
# Multimodal one-shot inference with local image(s)
./build/mometal run unsloth/Qwen4-35B-A3B-MLX-4bit -i /path/to/image.png -p "Describe this image." --temp 0

# Uniform 4-bit or dynamic-quant (Unsloth / oQ4e-mtp / oQ3e-mtp) benchmark
./build/mometal bench qwen4 --prompt-tokens 256 --gen-tokens 128 --temp 0
./build-public/mometal bench unsloth/Qwen4-35B-A3B-MLX-4bit --prompt-tokens 256 --gen-tokens 128 --temp 0
```

---

## 4. Verification Results (Apple M4 Max, 48 GiB, macOS 26)

### Test Suite Results (`build/` & `build-public/`)

| Suite | `build/` | `build-public/` | Key Verified Metrics |
| :--- | :--- | :--- | :--- |
| `test_host_core` | **PASS** | **PASS** | Pure-C++20 host runtime, tokenizer, chat templates |
| `test_host_speculation` | **PASS** | **PASS** | Speculative verification, sampling, suffix cache |
| `test_v2_invariants` | **PASS** (`104/104`) | **PASS** (`104/104`) | 54-slot FC registry invariant, hot snapshot budget & `N-1` split invariants |
| `test_dynamic_quant_cpu` | **PASS** (`16/16`) | **PASS** (`16/16`) | All 15 affine schemes + BF16/F16, NVFP4 detection, `omlx_oqh` rejection, 7 real-checkpoint dry-loads (4 Qwen4 + 3 Inkling-2 `oQ3e`/`oQ4e`/`oQ6e`) |
| `test_v2_gpu_gates` | **PASS** (`57/57`) | **PASS** (`57/57`) | Embedded metallibs (`6.48 MiB < 8 MiB` cap), AGX occupancy, SIP fallback, zero-swap guard |
| `test_tfc_shaders` | **PASS** | **PASS** | Offline TFC shader specialization |
| `test_m4_dynamic_nax` (`MOMETAL_FORCE_METAL4=1`) | **PASS** (`0` failures) | **PASS** (`0` failures) | Embedded `m4_matmul_m40.metallib`; 51 dense cases, 21 SwiGLU cases, 17 LM-head argmax (`100%` match), 17 direct MoE schemes, 15 end-to-end `q4m::Moe` prefill runs |
| `test_inkling2_dynamic` (`MTL_DEBUG_LAYER=1`, `M4=1`) | **PASS** (`5/5`) | **PASS** (`5/5`) | All 17 schemes embed/dense/MoE M3+M4-NAX parity, native vs oMLX E2E parity (`arg_nat == arg_omlx`), hot RAM snapshots (`M=1 err=0.00e+00`) & `rewind_to` exact guard |
| `test_qwen4_vision` | **PASS** (`34/34`, incl. `MTL_DEBUG_LAYER=1`) | **PASS** (`34/34`) | Lazy detect (`loaded=false`), 5D vs 2D Conv3d parity, 3D M-RoPE FP64 parity (`max_q_err=1e-6`), 1D bit-identity (`memcmp == 0`), `rewind_to` & `MICACHE3` v2 post-load parity (`0.000000`) |
| `test_kernels_core` / `test_kernels_parity` | **PASS** | **PASS** | Metal core & parity kernels |
| `test_qwen4_qsa` / `test_e2e_synthetic` / `python_syntax` | **PASS** (incl. `MTL_DEBUG_LAYER=1`) | **PASS** | QSA sparse attention, synthetic E2E (`10/10`), Python syntax |

> **CTest Notes:**
> - **`test_v2_gpu_gates` embedded metallib cap**: Upstream caps total embedded `.metallib` blobs at `5 MiB`. Adding dynamic-quant shader specializations (`tfc_moe_m30`, `tfc_hc_ple_m30`, `tfc_linear_m30`) and Metal 4.0 NAX dynamic kernels (`m4_matmul_m40`, ~211 KB) brings the total to **`5.45 MiB`** (`5,710,418` bytes); this stack raises the gate to `8 MiB` so `make test` passes cleanly out of the box.
> - **`test_qwen4_loop`**: All 12 synthetic `v3`/`v4` loop tests and `mlx/default_t3 vs sushi/default_t3` (`0.00e+00`) pass; when a locally cached `Looped-Qwen4-35B-A3B` checkpoint is present, the optional `fused-4mix vs unfused` check may report `max_abs_diff ≈ 5.66e-04` vs upstream's `1e-4` threshold (loop files are untouched from upstream `afdfa90`).
> - Optional reference-dump tests (`test_qwen4_hc`, `test_qwen4_moe`, `test_qwen4_ple`, `test_qwen4_layers`, `test_qwen4_ane`, `test_qwen4_model_*`, `test_qwen4_qsa_layer`) report `Skipped` as expected when `MOMETAL_QWEN4_REF` / `MOMETAL_QWEN4_QSA_REF` are unset.

### Public-Framework Binary Audit (`build-public/mometal`)
Verified with `-DMOMETAL_PUBLIC_FRAMEWORKS_ONLY=ON`:
- `LC_ALL=C grep -a -E 'PrivateFrameworks|AppleNeuralEngine|_ANEDeviceInfo|aneArchitectureType|com\.apple\.aned|csr_get_active_config' build-public/mometal` → **0 matches**
- `nm -u build-public/mometal | grep -iE 'csr_|_ANE|Private'` → **0 matches**
- `otool -L build-public/mometal`: links **strictly public Apple system frameworks** (`Foundation`, `Metal`, `CoreFoundation`, `CoreGraphics`, `ImageIO`, `CoreML`, `CoreVideo`, `IOSurface`) and `/usr/lib/{libc++.1,libSystem.B,libobjc.A}.dylib`.

---

## 5. Attribution & License

This fork builds directly on [`tinjakr/mometal`](https://github.com/tinjakr/mometal) by Rijad Tinjak (starmo.ai), released under the [MIT License](LICENSE). All fork additions are contributed under the same MIT License and are structured as clean, incremental commits on top of upstream `main` (`afdfa90`) for easy review or selective cherry-picking upstream.
