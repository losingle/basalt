# ROCm / HIP (`gfx1201` / Radeon AI PRO R9700) Port Status

Status of the `feat/rocm-gfx1201` branch on AMD Radeon AI PRO R9700 (`gfx1201`, RDNA4 wave32, `32624 MiB` total VRAM per card, 64 KiB LDS per CU). All original NVIDIA CUDA codepaths remain preserved under `#else` / `#if !defined(BASALT_HIP)`.

## 1. Environment & Build

- **Target architecture**: `gfx1201` (`AMD Radeon AI PRO R9700`)
- **ROCm toolchain verified**: ROCm `7.2.4` (`hip-runtime-amd`, `rocm-llvm` / Clang HIP, `rocm-device-libs`, `rocminfo`)
- **External BLAS dependency**: None required (`rocBLAS` / `hipBLAS` are not installed or linked; `vision_cuda` uses self-contained `gfx1201` WMMA + FP32 kernels)

Configure and build:

```bash
cmake -S . -B build-hip -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DBASALT_BACKEND=HIP -DBASALT_HIP_ARCH=gfx1201 -DBASALT_MODELS=inkling2
cmake --build build-hip -j16
```

## 2. Ported Components

### Phases 0–1 (`c9e87fb5`)
- CMake `BASALT_BACKEND=HIP` (`BASALT_HIP=1`, `__HIP_PLATFORM_AMD__=1`, `-DOCML_BASIC_ROUNDED_OPERATIONS`) and compatibility shim under `include/basalt/hip_shim/` (`cuda_runtime.h`, `cuda_fp16.h`, `cuda_bf16.h`, `cuda_fp8.h`, `cuda.h`, `cooperative_groups.h`).
- Device selection (`src/program/gpu_select.cpp`), runtime memory/stream/event/HIP-graph wrappers (`src/core/`), and Inkling 2 decode parity (`inkling2_kernels_parity`, `inkling2_dspark_parity`).

### Phases 2A–2B (`77678cba`)
- **RDNA4 wave32 WMMA helper layer (`include/basalt/kernels/hip_wmma.cuh`)**: `mma_m16n8k16_s8`, `mma_m16n8k32_s8`, `mma_m16n8k32_u8s8`, `mma_m16n8k16_f16`, `mma_m16n8k16_f16_h`, `mma_m16n8k16_bf16`, and `ldsm_x2` / `ldsm_x4` / `ldsm_x2_t` / `ldsm_x4_t`.
- **HIP shim extensions**: `__dp4a` via `__builtin_amdgcn_sudot4`, device-scope GL2-coherent `__ldcg` (`__scoped_atomic_load_n(..., __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE)`), `__hmax2`, host/device FP8/BF16 helpers.
- **MMQ & Inkling 2 prompt prefill**: `src/prefill/mmq/{mma.cuh,mmq_common.cuh,mmq_host.cu}`, `src/models/inkling2/kernels/attn_prompt.cu`, and `PromptRunner` (`src/models/inkling2/prompt.cpp`) enabled on HIP across all 19 MMQ formats (with NVFP4 experts routed to MMQ via `fp4_shape() = false`).
- **GQA attention, narrow BF16, window GEMM, DSpark**:
  - `include/basalt/kernels/narrow_bf16.cuh`: F16-routed `bf16x2_mul`, `f16x2_bf16x2`, `e4m3x2_bf16x2_via_f16`, `e2m1x8_bf16x2_via_f16`.
  - `src/kernels/cuda/gqa_attn.cu`: `hip_wmma` MMA/ldsm + synchronous copies (`PNW=3` / `59,136 B` LDS for FP16 prompt; single-stage `W=4` / `50,176 B` LDS for INT8 prompt).
  - `src/kernels/cuda/{window_gemm.cuh,window_gemm_sliced.cuh,window_gemm_f8.cu,window_gemm_nvfp4.cu}`: `hip_wmma::mma_m16n8k16_bf16` and single-stage LDS (`ST=1`, `SST=1`).
  - `src/models/inkling2/dspark.cpp`: un-gated full `kDsBlock` speculative drafting window (`--spec 8` default).

### Phase 2C (Vision + Real Model End-to-End, `6c7aee6d`)
- **`vision_cuda` (`src/vision/vision_kernels.{cuh,cu}`, `src/vision/encoder_cuda.cu`)**:
  - `attention_k` ported via `hip_wmma::mma_m16n8k16_f16`, `ldsm_x2_t`, and `__half2_raw` bitcast.
  - Self-contained `launch_gemm_bf16` (`__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12`, zero warp shuffles) and `launch_gemm_f32` replacing cuBLAS.
  - Enabled `basalt-vision`, `vision_cuda_parity`, `hy4_encoder_parity`, `cls_encoder_parity`, `inkling2_vision_parity`, and in-engine `basalt --vision`.

### Phases 3A–3B (Native `gfx1201` WMMA MMQ / `attn_prompt`, `v_perm_b32`, Decode Cleanup)
- **Hardware byte permutation (`src/prefill/mmq/vecdotq.cuh`, `src/kernels/cuda/iq_kernels.cu`, `src/kernels/cuda/native_mmvq.cu`)**:
  - Replaced `get_int_from_table_16` / `iq4_table_lookup` / `mv_iq4_lookup` emulated lookups on HIP with native `__builtin_amdgcn_perm` (`v_perm_b32`).
  - Relaxed wave32 occupancy bounds (`__launch_bounds__(WARPS * WARP)`) in `native_small_q80_kernel` and `native_small_q80_seg_kernel`.
- **Native `gfx1201` `16x16x16` `iu8` WMMA in MMQ (`src/prefill/mmq/{mmq_vec_dot.cuh,mmq.cuh,mmq_host.cu}`)**:
  - Added direct `wC` accumulation kernels (`ggml_cuda_mmq_vec_dot_wmma_gfx12_impl` and coalesced `ggml_cuda_mmq_write_back_wmma_gfx12`) for `J % 16 == 0`, with `#pragma clang loop unroll(disable)` on `k01` and `__builtin_amdgcn_sched_barrier(0)` eliminating private scratch spilling (`0 B` spill across `J = 16..128`).
  - Doubled `d.nsm *= 2` on `gfx12` in `mmq_host.cu` to map all 64 physical CUs (instead of 32 WGP count) in stream-K occupancy planning.
  - Matched `Q8_0_16` per-k16 scale-addition order to CUDA `mma` so NVFP4 expert chunks match bitwise across chunk splits.
- **Native `gfx1201` FP16 WMMA `attention_prompt` (`src/models/inkling2/kernels/attn_prompt.cu`)**:
  - Added transposed LDS `v_t[kHeadDim][kKeys + 8]` + native `gfx1201` FP16 WMMA `16x16x16` QK/PV tiles (`kGLd = 48`, `60,416 B` LDS) and 16-lane XOR softmax reductions, reaching `32.8 / 43.8 / 49.0 TFLOP/s` (window / 8K / 32K, 2048 rows).
- **Decode no-op side-stream removal (`src/models/inkling2/session.cpp`)**:
  - Guarded no-op `kv_read_ahead`, `expert_prefetch`, `expert_read_ahead`, and `guess_next` side-stream forks/events under `#if !defined(BASALT_HIP)`.

### Phase 4A (Single-R9700 Core Kernels: 0-Spill Attention/Experts, BF16 WMMA Controllers, FP16 WMMA NVFP4 MoE)
- **0-spill decode attention (`src/models/inkling2/kernels/attn.cu`)**:
  - Streamed `attn_split_kernel` loads one `uint4` at a time with `#pragma clang loop unroll(disable)`, eliminating `1,552 B` / `1,128 B` scratch spills (`vgpr=136/152`, `0` spill; window `15.9 us / 264 GB/s`, full 3k FP16 `28.3 us / 434 GB/s`, E4M3 `27.5 us / 224 GB/s`).
- **0-spill / lower-VGPR decode experts (`src/kernels/cuda/iq_kernels.cu`)**:
  - Replaced `nvfp4_scale_dev` with branchless select and capped full unrolling in `row_dot_multi` / `row_dot_sub8` (`vgpr` reduced from `135–244` to `72–104`, `0` spill; `native_expert_grouped` `15.3–15.4 us / 179–180 GB/s`).
- **Native `gfx1201` 2-term BF16 WMMA loop controllers (`src/kernels/cuda/dense_ops.cu`)**:
  - Added `bf16_rows_dot_wmma_gfx12_kernel` (`BM=32, BN=64, BK=64`) and `bf16_rows_dot_small_n_wmma_gfx12_kernel` (`BM=16, BN=16, BK=64`, 4-warp K-split for `N <= 64 && K >= 512 && K % 64 == 0`), `0` spill, `74.3 us` at 300 rows with bitwise parity vs one-warp reference.
- **Native `gfx1201` FP16 WMMA fused NVFP4 MoE (`src/prefill/moe_fp4_hip.cu`, `include/basalt/prefill/moe_fp4.hpp`, `src/models/inkling2/prompt.cpp`)**:
  - Enabled `fp4_shape()` and `experts_fp4()` on HIP with `BM=128`, bitwise-exact NVFP4-to-FP16 dequant (`v_perm_b32` + `v_pk_mul_f16`), XOR-swizzled `32 KiB` LDS, peeled software prefetch, inline `fast_tanhf`, and `amdgpu_waves_per_eu(8, 8)` (`vgpr=150/189`, `0` spill, `8 waves/SIMD`).
  - Reaches `80.9 TFLOP/s` (`3227 us`) on `hip_run_nvfp4_moe` and `71.7 TFLOP/s` (`3641 us`) end-to-end (`sort`..`combine`) at `2048` rows (`max rel 3.898e-04`, `rms 3.658e-04`, `rows 0..99` bitwise).

### Phase 4B (Native `gfx1201` FP16 WMMA `Q8_0` Dense/MoE, Batched DSpark Commit, 0-Spill `window_gemm`)
- **Native `gfx1201` Magic-FP16 WMMA `Q8_0` dense GEMM & fused MoE (`include/basalt/prefill/q8_0_hip.hpp`, `src/prefill/q8_0_hip.cu`, `src/models/inkling2/prompt.cpp`)**:
  - Replaced MMQ prefill on `Q8_0` dense projections (`w.proj`, `w.out`) and `Q8_0` MoE with 4-byte-aligned paired `BlockQ8_0` loads (`__builtin_amdgcn_alignbyte`) and bitwise-exact `v_perm_b32 + v_pk_add_f16 + v_pk_mul_f16` (`(s8 ^ 0x80) | 0x6400 + (-1152.0_h2) * d_h2`, `0/256` mismatches vs reference).
  - `128x128` and `64x64` dense GEMM (`q8_0_gemm_fp16_{128x128,64x64}_kernel`) reach `64.1–91.0 TFLOP/s` at `2048` rows (`107.7–123.9 TFLOP/s` at `4096` rows); fused `Q8_0` MoE (`q8_0_moe_{gu_swiglu,down}_fp16_kernel`) reaches `68.5 TFLOP/s` (`q8hip::run_moe`) and `62.5 TFLOP/s` end-to-end at `2048` rows; all 6 HIP `Q8_0` kernels compile with `0` spill (`vgpr=112–183`).
- **Batched `DsparkHook::commit` on HIP (`src/models/inkling2/dspark.{hpp,cpp}`, `src/models/inkling2/kernels/dspark.cu`)**:
  - Batched prefill `rows > 8` (`kCommitBatchMax = 512`) through `dspark_mix` + `q8hip::f32_to_fp16` + `q8hip::gemm` + `attn_qk_prepare` with a race-free `fr_` ring guard in `mix_kernel` (`blockIdx.y == kDsMixes - 1 && blockIdx.x + fr_cap < gridDim.x`), while preserving `rows <= 8` decode `mmvq`.
- **0-spill `window_gemm_nvfp4` on HIP (`src/kernels/cuda/window_gemm.cuh`)**:
  - Added direct `e4m3_to_fp16_hip` and `e2m1x8_bf16x2_scaled_from_e4m3_hip` (`0/65536` mismatches vs `narrow_bf16.cuh`), disabled `kAhead`, and moved per-`b` activation loads inside the `b`-loop; all 6 `window_gemm_nvfp4` instantiations compile with `0` spill (`vgpr=96–226`, down from `233–256` with `133–321` spills).

### Phase 5A (Dual-R9700 `2× R9700` TP2+EP2 Parallelism over PCIe P2P)
- **Coherent P2P communicator (`include/basalt/models/inkling2/tp2_comm.hpp`, `src/models/inkling2/kernels/tp2_comm.cu`, `CMakeLists.txt`)**:
  - Uses `hipDeviceMallocUncached` (`hipExtMallocWithFlags`) 4-slot P2P receive buffers and `hipHostMallocCoherent | hipHostMallocMapped` cacheline-separated barrier flags so direct execution and `hipGraph` capture/replay avoid R9700 L2 P2P read staleness (`0` errors across 10k direct and 9,600 captured graph AllReduces; graph AllReduce latency `6.036 us` at 9 KiB, `8.164 us` at 36 KiB, `10.970 us` at 72 KiB).
  - Symmetric 2-slot ping-pong prefill AllReduce (`ev_copy[2][2]` + `ev_done[2][2]`) with FP32 default (`1494.2 us` at `3952x2304`) and opt-in FP16 (`BASALT_TP2_PREFILL_FP16=1`, `860.8 us`), plus `tp2_alloc_uncached` for GPU 0 `logits_` and softcapped rank-0 scatter / rank-1 P2P head push + signal. All 8 `tp2_comm.cu.o` kernels compile with `0` spills (`vgpr=2–13`, wave32).
- **Parameterized kernels & dual-GPU sharding (`src/models/inkling2/{model.hpp,model.cpp,prompt.hpp,prompt.cpp,session.cpp}`, `src/models/inkling2/kernels/{prep.cuh,glue.cu,attn.cu,attn_prompt.cu,ops.cu,prompt_ops.cu}`)**:
  - Added `--gpu 0,1` sharding across both R9700 cards: `kv_heads = 4/card` (`12` query heads, `proj` halved to `4332` rows, `attn_output` halved to `1536` cols), EP2 even/odd expert split (`64` experts/card, `moe_sort_ep2`, `moe_combine_ep2`, `moe_post_conv_decode`), vocab-split `lm_head` (`100000 + 100058`), lockstep direct `direct_` execution, and dual `hipGraph` capture/replay with `save_cells`/`restore_cells` 4+4 KV-head merge/split and `running_state` peer regions.
  - Preserves all single-GPU `--gpu 0` and NVIDIA CUDA codepaths unchanged under `#if defined(BASALT_HIP)`.

## 3. Verification Summary

### Unit & Parity Tests
- **CPU `ctest` (`ctest -L cpu -j8`)**: `84/84` Passed (`0` failures).
- **GPU `ctest` (`HIP_VISIBLE_DEVICES=0,1 ctest -L gpu -j1 --output-on-failure`)**: `41/41` Passed (`0` failures), including `#30 window_gemm_two_gpu` (`CUDA0 32 SMs, CUDA1 32 SMs`, `0 of 160 windows differ from CUDA0`, `all passed`).
- **Key Phase 4A–4B parity targets (`HIP_VISIBLE_DEVICES=0`)**:
  - `inkling2_prompt_parity`: `0` failures (`experts FP4 HIP` max rel `3.898e-04`, rms `3.658e-04`, `rows 0..99` bitwise; `Q8_0` dense `6552x2304` / `1056x2304` / `2304x3072` & `experts Q8_0 HIP` max rel `2.967e-04..5.204e-04`, `rows 0..99` bitwise).
  - `window_gemm_parity`: `all passed`.
  - `inkling2_dspark_parity`: `0` failures.
  - `inkling2_kernels_parity`: `0` failures.
  - `native_expert_parity --synthetic nvfp4/nvfp4 nvfp4/nvfp4`: `0` failures.
- **Dual-GPU `window_gemm_two_gpu` (`HIP_VISIBLE_DEVICES=0,1`)**: `CUDA0 32 SMs, CUDA1 32 SMs`, `160/160` windows bitwise identical (`0 of 160 windows differ from CUDA0`, `all passed`).
- **Vision parity (`HIP_VISIBLE_DEVICES=0`)**:
  - `vision_cuda_parity kernels`: `all passed` (LayerNorm, Embed/RoPE/QKV, Bias+Residual/GELU, Attention `16x72` & `16x64`).
  - `hy4_encoder_parity`: `all ok` (21 checks including bilinear position interpolation, `6x8` & `24x40` CPU parity, double merge/projection).
  - `cls_encoder_parity`: `all ok` (`1840x1840` / `2116 cells` output vs CPU rel L2 `1.703e-03`, vs double `2.230e-03`; `4120x4120` kernel microbench `565–612 GB/s`).
  - `inkling2_vision_parity --cpu --reps 3` on real 23-layer `Inkling-2-Mini-NVFP4-q8.basalt` (`1368 MiB` device region, `610 MiB` weights):
    - `assets/basalt-lockup-light.png` (`930x262` -> `24x7` cells, `673` tower tokens): GPU `21.11 ms` vs CPU `478 ms`, `out rel L2 = 6.424e-03`, `min row cosine = 0.999479`.
    - `docs/assets/basalt-format.png` (`1600x900` -> `40x23` cells, `3681` tower tokens): GPU `262.98 ms` vs CPU `3740 ms`, `out rel L2 = 1.005e-02`, `min row cosine = 0.997182`.

### Real Model End-to-End Check (`Inkling-2-Mini-NVFP4-q8.basalt`, `19,734,300,566` bytes)
- Single R9700 (`HIP_VISIBLE_DEVICES=0`) loaded `16.79 GiB` in `7.7 s` (`13712 MiB` VRAM free after load, `100.0%` decode expert cache hits `38784 / 38784`).
- In-engine `--vision` protocol: `ENC assets/basalt-lockup-light.png ...` -> `ENC OK 168 24 7 54` (`168` tokens, `24x7` grid, `54 ms`).
- 43-token prompt prefill + 64-token greedy decode (`--max-context 8192`):
  - `--spec 1`: `228.7 ms` prefill, `1481.6 ms` decode.
  - `--spec 8` (DSpark): `232.3 ms` prefill, `1012.5 ms` decode (`63.2 tok/s`, `drafts accepted 31 of 68`), **64/64 generated token IDs bitwise identical to `--spec 1`**.
- **Dual R9700 TP2+EP2 (`--gpu 0,1`)**: loaded `dense 0.78 GiB, experts 14.71 GiB` (`kv_heads=4/card, experts=64/card, head_vocab=100000+100058`).
  - Greedy parity (`--max-new 64 --greedy`): 40-token & 300-token prompts matched `64/64` exact vs `--gpu 0 --spec 1` (both FP32 and `BASALT_TP2_PREFILL_FP16=1`) and `64/64` between `--gpu 0,1 --spec 8` and `--spec 1` (`0 picks differ from the oracle`).
  - `data/bench/inkling2/struct.ids` 256-token greedy parity: `194`-token exact prefix (`195/256` total) vs `--gpu 0 --spec 1`, `256/256` between `--gpu 0,1 --spec 8` (`1254 ms`, `drafts accepted 186 of 483`, `0 picks differ`) and `--spec 1` (`2360 ms`, vs `2809 ms` on `--gpu 0`).

## 4. `basalt-bench` Throughput (Single & Dual R9700 vs `docs/models/inkling2.md` Reference)

Command (`/mnt/nvme-ai/models/Inkling-2-Mini-NVFP4-q8.basalt`, `Inkling-2-Mini-NVFP4-DQ8`, uncontended idle GPUs):
`bin/basalt-bench --model Inkling-2-Mini-NVFP4-q8.basalt -t conv,struct,prose -p 16384 --seed 42`
(Phase 2C–5A used default KV; Wave B14–B18 DSpark dual-card benchmarks used `-c 8320 --gpu 0,1 --kv fp8 --spec 8`; Wave B20 DFlash 2 dual-card benchmarks used `--gpu 0,1 --gpu-mode tensor --kv fp8/fp16 --spec 8` across `-r 3` / `-r 5`).

| Test | Phase 2C (1× R9700) | Phase 4B (1× R9700) | Phase 5A (2× R9700) | Wave B18 `pro` (`DSpark`) | Wave B18 `flash` (`DSpark`) | **Wave B20 `pro` (`DFlash 2`, `fp8` / `fp16`)** | **Wave B20 `flash` (`DFlash 2`)** | RTX 5090 400W ([docs/models/inkling2.md](models/inkling2.md)) | `llama.cpp` IQ4_NL ([docs/models/inkling2.md](models/inkling2.md)) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pp16384` | `550 tok/s` | `5,057 tok/s` | `6,330 / 6,943 tok/s` | `16,153.5 tok/s` | `16,098.3–16,113.4 tok/s` | **`15,944.6 / 15,428.9 tok/s`** | **`15,981.6 tok/s`** | `12,310 tok/s` (16K) | `3,093` (`pp512`) |
| `tg conv` (`--spec 8`) | `70.3 tok/s` | `133.3 tok/s` | `159.8 tok/s` | `219.94 tok/s` | `249.18–251.22 tok/s` | `219.56 / 227.91 tok/s` | **`263.75 tok/s`** | `347 tok/s` | `94.5 tok/s` |
| `tg conv` (`--spec 1`) | `38.7 tok/s` | `89.6 tok/s` | `108.4 tok/s` | — | — | — | — | - | - |
| `tg struct` (`--spec 8`) | `126.1 tok/s` | `256.2 tok/s` | `326.7 tok/s` | `471.88` (peak `486.98`) | **`499.60`** (`-r 3`, peak `522.12`) / `482.85` (`-r 5`) | `441.16 / 439.23 tok/s` | `473.13 tok/s` | `628 tok/s` | `92.5 tok/s` |
| `tg prose` (`--spec 8`) | `57.6 tok/s` | `100.2 tok/s` | `127.5 tok/s` | `181.39 tok/s` | `196.17–199.82 tok/s` | `193.57 / 197.94 tok/s` | **`223.85 tok/s`** | `296 tok/s` | `94.5 tok/s` |

### Wave B14–B18 Highlights (Dual R9700 `TP2+EP2`, 1M Context & Audit)
- **Physical Roofline & 512K Odd-`units` Fix (`--spec 1`)**: Measured `mclk = 1258 MHz` gives `1,288.2 GB/s` dual-card pin bandwidth. Fixing `attn_wmma` `units = 64` channel camping (exact `2.000 MiB` CTA stride) via odd-`units` alignment flattened `64K → 256K → 512K → 960K` FP8 KV slopes to **`1,214.1 / 1,217.9 / 1,229.1 GB/s`** (`1,284.6 GB/s` FP16 @ 256K). Zero-cache high-entropy `pp16384` scales from `9,792.6 tok/s` (`1.687s`, `1× R9700`) to **`16,432.3 tok/s`** (`1.015s`, `2× R9700`).
- **1M Context & Precision Verification**: Non-repetitive **`975,140`-token** corpus achieved **3/3 verbatim needle recall** (`367.17s`); `1M fp8 --spec 8` sustains `124.2 tok/s` @ `512K` and `81.0 tok/s` @ `960K`; `fp16` vs `fp8` KV KLD is `4.531e-06` (`@34K`) and `1.190e-05` (`@256K`, both `64/64` Top-1).
- **RDNA4 Decode Kernels & `T=8` Verify KL / 30-Task Eval**: Single-pass `NC=8` NVFP4 MoE, 4-expert single-pass router (`router_ep_stage_128_4exp_hip`), `attn_helper_combine` (with helper CTA arrival-count fix `db1ec1fe`), and redundant `SCOPE_SYS` L3 flush removal reduce `1×T=8` outer verify from `14.223 ms` (`WB16 pro`) → `14.126 ms` (`WB18 pro`) → `13.074 ms` (`WB18 flash`). Teacher-forced `--spec 8 --diag-teacher --spec-oracle` (`1b07914a`, `64` rows vs `g0_all_off`) measures `Verify Mean KL = 0.001890` (`P95 = 0.003500`, `63/64` Top-1; `b18_pro` `0.003698`, `P95 = 0.001453`, `64/64`), isolated `singleton=0.35 + rank=6` adds `0.002790` (`64/64`), and 30-task automated eval (`temp=0.6`, Math/Code/JSON/Logic) scores **`30/30` vs `30/30`** (`+12.6%` faster).
- **Continuous Batching & Stability**: Fused multi-slot P2P AllReduce and batched attention cut `6×T=1` nodes from `1,687` (`25.17 ms`) → `631` (`15.49 ms`, `-38.5%`); `fp8_192k_par6` reaches `356.40 t/s` (`B16`) / `333.86 t/s` (`B18`) at `c=6` and **`324.71 t/s`** (`think_c6`) with `0` errors. Full audit: `0` register spills across core `.cu.o` binaries, `128/128` CTest PASS (+ explicit `inkling2_batch_decode_test`), `0` kernel GPU faults.

### Wave B19–B20 Highlights (v0.5.7 Sync, DFlash 2, Dynamic Vision & Full Audit)
- **Upstream v0.5.7 + DFlash 2 + `vision=dynamic` (`a7ea50c5`, `f6b2a0ff`, `0c6a25fc`)**: Synced upstream `d0f35a8f` onto HIP with `--gpu-mode tensor` (`{0, 0, 2}`), DFlash 2 5-layer `win=2048` block-diffusion drafting (`src/models/inkling2/dflash2.{hpp,cpp}`, `src/models/inkling2/kernels/dflash2.cu`), `T>32` batched `window_gemm` chunking in `src/kernels/cuda/window_gemm.cu`, and `m_.vision_room()` deduction in `Prompt::init_pp2()` so dynamic vision encoding (`vision=dynamic`, `612 MiB` mmproj) coexists cleanly with `256K FP16` PP2 split-KV shadows.
- **Wave B20 Padded `head_fp4`, Single Fused Graph & Ring-Skip Prefill (`eebee3e5`, `324c2c3c`)**:
  - Restored `--spec-oracle` / `--diag-teacher` forwarding in `src/models/inkling2/adapter.cpp` and added HIP determinism sweeps in `tests/kernels/gqa_window_parity.cpp` (`max_abs <= 2e-3` gate intact).
  - Zero-padded `nvfp4p::from_q8(..., src_rows)` (`200,058 → 200,064`) for DFlash 2 full-vocab NVFP4 `head_fp4` with masked `top16_part` (`ld_logits`) + lossless `Q8_0` top-64 rescore (head projection cut from `885.25 us` to `~486 us`; freed `~220 MiB` VRAM at 1M context), and fused `stage(0..5)` + 5× `gqa_window_attn_dev` into a single 78-node HIP graph `g_full_[n]` (`~1.98 ms` outer / `2.04–2.05 ms` at `512K`/`960K`, down from `2.46–2.47 ms`).
  - Added `Dflash2Hook::commit_prompt_window` and ring-tail pruning in `commit_prompt` (`prompt_end - 2112` ring capacity skip + `kSoloCommitMax = 32`), recovering `pp16384` from `14,289.8` → **`15,944.6 tok/s`** (`pro fp8`, `+11.6%`) and `14,466.9` → **`15,981.6 tok/s`** (`flash`, `+10.5%`).
  - Eliminated dead HIP `NT=8` template instantiations in `src/kernels/cuda/window_gemm_f8.cu` (`0` spills across all 15 kernels; `max_vgpr=174`) and added zero-spill multi-segment `decode_wmma_fast_hd128_segs_hip_kernel` in `src/kernels/cuda/gqa_attn.cu` (`0` runtime hot-path spills across `16/17` core `.cu.o` objects).
- **Verified Wave B20 Audit Metrics**:
  - **64-Row `T=8` Verify KL & Eval**: Bit-exact `0.000000` drift vs Wave B18 (`b20_pro` `0.003698`, `64/64` Top-1; `b20_flash` `0.001890`, `63/64` Top-1); `30/30` objective eval hits new highs (`pro 254.81 tok/s`, `flash 278.24 tok/s`).
  - **1M Context (`1,048,576` ctx, `fp8`, `--spec 8`, zero env)**: Constant $O(1)$ draft latency (`2.04 ms` @ `512K` → `2.05 ms` @ `960K`) yields **`117.8 tok/s`** at `512K` (`3,048.7 / 4,369.2 MiB` free) and **`104.9 tok/s`** at `960K` (`+29.5%` vs Wave B18 `81.0`, `acc=37.7%`, `dl=3.64`, `ram_experts_mib=0`, verbatim Passkey recall).
  - **`Dflash2Batch` Concurrency (`--vision dynamic`) & `a3_ram` Prefix Cache**: `fp8_192k_par6` reaches `318.69 tok/s` (`c=6`) and **`326.76 tok/s`** (`think_c6`, exceeding B18 DSpark); `fp16_256k_par4` hits **`296.27 tok/s`** (`think_c4`); `a3_ram` Prefix Cache (`32K`/`128K` × `fp16`/`fp8`, VRAM/RAM/Disk) passes **`20/20`** (`8.8×–91.3×` TTFT speedup, `0 SIGPIPE/SIGABRT`); `inkling2_batch_decode_test` (`[1-GPU]` & `[TP2]`), `inkling2_vision_parity`, and `0` kernel GPU faults.

### Wave B21 Highlights (`Dflash2Batch` Wiring, Attention Splits=16 & Dual-GPU Vocab-Parallel `head_fp4`)
- **Multi-Stream `Dflash2Batch` & Concurrency Cap (`src/models/inkling2/session.cpp`, `src/program/serve/batch_round.cpp`)**: Wired `Dflash2Batch` into `Session::draft_batch()` / `Dflash2Hook::draft_end()`, tightened `slot_cap_by_n()` (`n_act >= 2 ? 4`) to keep multi-stream verify width in the MoE sweet zone, and scaled batch attention splits dynamically (`std::max(1, 16 / cn)`):
  - `fp8_192k_par6` (`--vision dynamic`): `c=1` `297.57` (`dec=337.22`), `c=2` `277.91` (`+12.3%` vs B20 `247.47`, steady decode `dec*2=370.22 > c=1`), `c=4` **`331.27 tok/s`** (`+17.8%`), `c=6` **`396.41 tok/s`** (`+24.4%`, `dec*6=474.48`), `think_c6` **`403.18 tok/s`** (`+23.4%`).
  - `fp16_256k_par4`: `c=4` **`333.62 tok/s`** (`+21.0%`), `think_c4` **`350.75 tok/s`** (`+18.4%`), with `0 SIGPIPE / 0 SIGABRT / 0 errors`.
- **DFlash 2 Attention `splits=16` & Dual-GPU Vocab-Parallel `head_fp4` (`src/kernels/cuda/gqa_attn.cu`, `src/models/inkling2/dflash2.cpp`, `src/models/inkling2/kernels/dflash2.cu`)**:
  - Set `df2_attn_splits()` default to `16` on HIP (`64` CTAs saturating 64 gfx1201 CUs for `gqa_window_attn_dev` + segmented batch attention), cutting DFlash 2 attention cost from `496.37 us` → `264.81 us`.
  - Split `head_fp4` across GPU 0 (`102,400` rows, `25 × 4096` chunks via `wgemm::Matrix.scales` view with zero extra GPU 0 weight allocation) and GPU 1 (`97,658` + `6` pad rows, `24 × 4096` chunks) using `dflash2_top16_part` / `dflash2_top16_rescore` and coherent `uncached` P2P dual HIP graphs (`g_full_[n]` + `g_peer_head_[n]`), controlled by `BASALT_DF2_TP2_HEAD` (default `1`).
  - **`1×T=8` outer profiling**: Fused DEV0 draft graph dropped from `1,980.52 us` (B20) → **`1,527.62 us`** (`-452.9 us`, **`-22.9%`**, DEV1 peer shard finishing in `1,393.78 us` inside DEV0's window); **`128/128` bit-exact identical output tokens** (`TP2_HEAD=1 vs 0`), `64`-row `T=8` Verify KL unchanged (`0.003698` `pro` `64/64`, `0.001890` `flash` `63/64`).
- **Throughput, Eval & 1M Verification**:
  - `basalt-bench` (`-p 16384 -t conv,struct,prose --seed 42`): `pro fp8` `tg struct 456.61` (`+3.50%`), `tg prose 198.45` (`+2.52%`); `pro fp16` `pp16384 15,923.2`, `tg struct 464.95` (`+5.86%`), `tg prose 200.49`; `flash` `tg conv 261.05`, `tg struct 474.11`, `tg prose 226.03`; `1× R9700 pro fp8` improved across all decode suites (`154.46 / 303.79 / 136.37 tok/s`). Confirmed `--spec 8` beats `--spec 16 --suffix-draft 3` (`struct 451 vs 444`, `conv 227 vs 226`, `prose 198 vs 195`).
  - `30/30` objective eval (`pro 260.14 tok/s`, `flash 282.28 tok/s`), `1M fp8` @ `512K` (`118.6 tok/s`, draft `1.80 ms`) & `960K` (`100.7 tok/s`, draft `1.65 ms`, verify `32.61 ms`, `3,048.7 / 4,242.1 MiB` free), `128K` `fp16+fp8` Prefix Cache (`6.5×–85.9×`), `7/7` targeted GPU parity CTests, `inkling2_batch_decode_test` (`[1-GPU]` & `[TP2]`), `inkling2_vision_parity`, `0` register spills across `dflash2.cu.o` (`13` kernels, max `52` VGPR) and `16/17` core `.cu.o` objects, and `0` kernel GPU faults.

### Wave B22 Highlights (P0–P2: Engine, Kernel Occupancy, DFlash 2 TP2 Layers & PR #823/#824)
- **Engine, Scheduling & Speculative Sampling (`src/models/inkling2/{model.cpp,session.cpp,prompt.cpp}`, `src/program/serve/{batch_round.cpp,session_engine.cpp}`, `src/spec/draft_policy.cpp`, `src/kernels/cuda/sampler.cu`)**:
  - Shared per-slot `PromptRunner` buffers, rebalanced `head_v0=69984` across GPU 0/1, dropped redundant `logits_` D2D copy, relaxed the `c=2` concurrency slot cap (`slot_cap_by_n()`), and enabled `BASALT_ROUTER_BF16=1` by default (`pro` `basalt-bench` `+16.4 / +13.4 / +15.4 tok/s` vs `ROUTER_BF16=0`, `KL = 3.57e-4`, `64/64` Top-1).
  - Added chunked-prefill decode interleaving (`BASALT_PREFILL_INTERLEAVE_MS=25` default) and `BYIELD` polling, reducing active decode max-ITL during concurrent `16K` prefill from `2,122.3 ms` → **`104.1 ms`** (`-95%` stall).
  - Ported PR #823 hierarchical `DraftPolicy` tuned for DFlash 2 and PR #824 wide-path stochastic speculative sampling (`sampler_parity` `--selftest`/`--split`/`--drawn`: `0` failures): non-greedy `temp=0.7, top_k=0` (`--spec 8` vs `--spec 1`) delivers **`248.37` vs `147.77` dec tok/s** (`+68.1%`; **`263.96 tok/s`** with `DF2_TP2=1`), plus `flash` `conv/struct/prose +16.5/+31.7/+15.2 tok/s`.
- **Target Decode Kernels (`src/models/inkling2/kernels/{glue_common.cuh,glue.cu,ops.cu,tp2_comm.cu}`)**:
  - Overhauled `ctrl_all_wmma_hip_kernel` (`BASALT_CTRL_GRID36=2` default → `72` CTAs on `s=1` / `108` on `s=3`, single-pass Stage 1, unified 2-barrier flush, separated `gf/tbuf` LDS `<= 9.3 KiB`, `float4` `SCOPE_AGENT` `dot_part`, `fast_tanhf`): **`963.5 → 789.2 us`** (`-174.2 us`); plus 256-thread `router_moe_plan_ep2_balanced_kernel` (`487.4 → 447.7 us` pre-BF16). Combined `1×T=8` `pro` Verify dropped `13,842.8 → 13,583.8 us` in Gate 2 and **`13,566.5 / 13,562.3 us`** (DEV0/1) in Gate 3 (`flash` `1×T=8` Verify **`12,677.3 us`**).
  - Audited `BASALT_TP2_SKIP_ACK` across decode AllReduce kernels (`default=0`) and kept `BASALT_DECODE_SOA_DENSE_MAX_T=4` / `OUT_DIRECT_PUSH=0` default (`native_q80_mma` + `AR1` remains faster and lower-KL at `T=8` than Dense Q8 SoA).
- **DFlash 2 Batch Graphs, Solo Kernels & TP2 5-Layer Sharding (`src/models/inkling2/dflash2.{hpp,cpp}`, `src/models/inkling2/kernels/{dflash2.cu,dspark.cu}`, `src/kernels/cuda/gqa_attn.cu`)**:
  - Added `Dflash2Batch::draft()` dual-GPU vocab-parallel NVFP4 head + HIP Graph capture, fused `conv_gemm_pack_kernel`, fused `out_bf16` in `gqa_window_attn*`, uint4 P2P push in `norm_draft_pack_kernel`, and multi-CTA `top16_rescore_kernel`, reducing `1×T=8` Draft from `1,527.6 us` (B21) → `1,372.8 us` (`DF2_TP2=0`).
  - Enabled TP2 sharding across all 5 DFlash 2 layers (`BASALT_DF2_TP2_LAYERS=1` default-on with VRAM headroom check & graceful TP2 head-only fallback in `Dflash2Weights::init_peer()`), cutting `1×T=8` Draft to **`1,243.0 us`** (`step 1,289.1 us`, `-129.7 us` vs `DF2_TP2=0`, `-284.6 us` vs B21).
- **Verified Integration Metrics (Dual R9700, Default Env)**:
  - `basalt-bench` (`-p 16384 -r 3`): `pro` (`fp8`) `pp16384 = 15,910.8`, `conv = 232.41` (`+12.3` vs B21), `struct = 494.03` (`+37.4`), `prose = 211.66` (`+13.2`) tok/s; `flash` (`fp8`) `pp16384 = 15,856.2`, `conv = 283.80` (`+22.7` vs B21), `struct = 516.41` (`+42.3`), `prose = 241.68` (`+15.7`) tok/s.
  - `flash 393K par=6` (`replicated-balanced`, `6144` slots, `0` RAM experts, `PP2 prefill ready`, `dflash2: TP2 5-layer`): `c=1` `339.35` (`ttft 75.4 ms`), `c=2` `317.43` (`155.2 ms`), `c=4` `399.79` (`211.1 ms`), `c=6` **`457.29 tok/s`** (`279.3 ms`, vs B21 `396.4`), `think_c6` **`452.69 tok/s`** (`303.0 ms`).
  - `1M fp8` passkey OK at `512K` (`pp 4319 / tg 112.1`) and `960K` (`pp 2681 / tg 89.4`, `98.2` with `DF2_TP2=0`); `T=8` Verify KL vs `g0_all_off` `pro` `mean=0.002667` (`63/64` Top-1), `flash` `mean=0.002214` (`63/64` Top-1); `154/154` ELF kernels with `0` core spills; `sampler_parity`, `inkling2_dflash2_parity`, `inkling2_kernels_parity`, `inkling2_batch_decode_test` (`[1-GPU]` & `[TP2]`), and `7/7` CPU CTests PASS; `0` kernel GPU faults.

### Wave B23 (Upstream `bd01438b` Sync, HIP VMM + TP2 `KvPool` & Native `gfx1201` MXFP8 MoE)
- **Native HIP VMM & Dual-GPU TP2 Lockstep `KvPool` (`src/core/vmm.cpp`, `src/core/region_copy.cu`, `src/models/inkling2/{model.cpp,session.cpp,dspark.cpp,dflash2.cpp}`)**:
  - Replaced `BASALT_HIP` VMM stubs with `<hip/hip_runtime.h>` virtual memory management (`granularity()` clamped `>= 2 MiB`, `reserve()` aligned to `2 MiB`, `(void) hipGetLastError()` on all failure paths, `uintptr_t` handle casts, `hipErrorOutOfMemory`/`hipErrorMemoryAllocation` OOM detection).
  - Worked around ROCm 7.2.4 `hipMemSetAccess()` `subBuffers_` size-sum check (`hip_vm.cpp:354-372`) by backing VMM mappings in uniform `granularity()` (`2 MiB`) pieces via `HandleGroup`, and included all peer-accessible devices (`hipDeviceCanAccessPeer`) in `hipMemAccessDesc` so TP2 `SDMA0` / `hipMemcpyPeerAsync` accesses VMM-backed `ElasticArray`s with `0` page faults.
  - Enabled `src/core/region_copy.cu` (`LANGUAGE HIP`), dual-GPU lockstep `kv_pool_[0]`/`kv_pool_[1]` across `VisitCache`, `Dflash2Hook`, and `DsparkHook`, and single-session `plan_pool_on(c)` + `attach()` `kv_res` headroom reservation so `1M fp8` falls back cleanly to EP2 sharded (`64` experts/card).
- **Native `gfx1201` MXFP8 MoE Prefill (`src/prefill/moe_mxfp8_hip.cu`, `CMakeLists.txt`, `src/models/inkling2/{model,prompt,session}.cpp`)**:
  - Added RDNA4 wave32 `__builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12` MXFP8 MoE prefill (`BM=128, BN=128, BK=128`, `0` register spills, `225–226` VGPRs, UE8M0 `scale != 0.0f` `fmaf` guard) and wired `kTypeMxfp8 = 46` across prefill, decode (`native_expert_grouped`), and `BASALT_FLASH_CODA_NVFP4`.
  - Official-format MX8 pack (`layers 20–23` `block_mxfp8`): `moe_mxfp8_test` `max_h_rel = 4.839e-04`, `max_down_rel = 5.398e-06` (`52.1 TOP/s` `--bench`); greedy 64-tok parity vs DQ8 **`64/64`** across `--gpu 0`, `--gpu 0,1 --gpu-mode tensor --kv fp8 --spec 8` (`242 ms`), and `--flash-coda-layers 7` (`231 ms`); `basalt-bench -p 16384`: `pp16384 = 13,890 tok/s` (`13,627` wall), `tg conv 205`, `tg struct 455`, `tg prose 200`.
- **Upstream `bd01438b` Integration (`src/program/serve/{batch_round.cpp,session_engine.cpp}`, `src/models/inkling2/{dflash2,dspark}.*`, `src/kernels/cuda/*`)**:
  - Integrated PR #808 (`KvPool`, `w.reading` `<= 128`-tok windowed prompt read, `w.confident`, `more=1` admission, `--checkpoint-pool-mib`, dynamic-width batched DFlash 2 up to `64` slots), #831 thinking budget cap, #832 vision sidecar restart, and the Web Requests monitor while preserving Wave B21/B22 HIP assets (`slot_cap_by_n()` `c=2` relaxation, `Dflash2Batch` dual-GPU vocab-parallel head & `BASALT_DF2_TP2_LAYERS=1`, `BASALT_PREFILL_INTERLEAVE_MS=25` + `BYIELD` polling, and `s_sleep 1` P2P spin-wait backoff).
- **Verified Wave B23 Audit Metrics (`Inkling-2-Mini-NVFP4-q8.basalt`, Dual R9700, `0` GPU/KFD faults)**:
  - **Static, ELF & Unit Gates**: `check_model_layering.sh` PASS; `0` vgpr/sgpr spills across `69` `.cu.o` objects / `3,151` device kernels; CPU `ctest -L cpu`: `101/102` passed (`1` skipped without `BASALT_TOKENIZER_DIR`); GPU `ctest -L gpu`: `50/54` passed (`2` skipped, `2` waived CUDA-driver behavior differences noted below) + all targeted parity binaries (`elastic_array_test`, `region_copy_test`, `moe_mxfp8_test`, `native_expert_parity` MXFP8/NVFP4, `sampler_parity`, `gqa_window_parity`, `inkling2_{kernels,prompt,dflash2,dspark}_parity`, `inkling2_tp2_{comm,kv_transfer}_test`, `inkling2_batch_decode_test` `[1-GPU]` & `[TP2]`, `inkling2_vision_parity`) PASS.
  - **Seeded 16K `-r 3 --seed 42`**: `pro` `pp16384 = 15,985 ± 51`, `tg conv = 238 ± 9` (`64.5%`, `2.29`), `tg struct = 495 ± 8` (`92.8%`, `6.59`), `tg prose = 207 ± 3` (`60.4%`, `1.63`); `flash` `pp16384 = 16,006 ± 17`, `tg conv = 279 ± 3` (`66.8%`, `2.90`), `tg struct = 512 ± 27` (`92.8%`, `6.33`), `tg prose = 246 ± 4` (`58.5%`, `2.44`).
  - **`flash` 393K `KvPool` Concurrency (`--vision dynamic`)**: `par=6` `c=1 204.01` (`dec 217.99`), `c=2 267.03` (`280.34`), `c=4 347.67` (`367.41`), `c=6 429.00` (`453.14`), `think_c6 439.95` (`474.01`); `par=12` `wave1 dec 411.25 / wave2 wall 416.19` (`dec 510.17`, `0` err); `par=16` `wave1 dec 396.89 / wave2 wall 428.47` (`dec 499.68`, `0` err).
  - **1M `fp8` Passkey (`--max-context 1048576`)**: `@512K` (`591,623` tok → `'7394128'`) **PASS** (`pp 3,984.1 tok/s`, `tg 55.5 tok/s`, `17,578 MiB` free); `@960K` (`959,888` tok → `'5829461'`) **PASS** (`pp 2,735.9 tok/s`, `tg 42.4 tok/s`, `100%` cache hit).

## 5. Known HIP Limitations & Interconnect Probe

### Remaining Limitations
- `MMVQ_MMA` remains disabled on HIP (`mmvq_mma_sms() == 0`).
- `vmm::host_granularity()` / `vmm::alloc_host()` return `0` / `nullptr` on HIP (device VMM in `src/core/vmm.cpp` is fully enabled).
- `vision::current_context()` returns `nullptr` on HIP (`nvdec`/hardware video interop omitted; video decoding falls back to CPU).
- `gqa_attn_parity` and `gqa_window_parity` skip CUDA frozen decode hashes on HIP and verify HIP determinism and numerical parity (`<= 2e-3`) instead.
- Two pre-existing upstream CUDA-driver-behavior tests remain waived on ROCm (`ctest -L gpu`): `batch_graph_memory_test` (`hipGraphInstantiate` succeeds even when `cudaMalloc` drains VRAM down to `64 KiB` chunks) and `host_registration_test` (`hipHostRegister` allows superset re-registration over an already-registered tail instead of failing overlap like CUDA).

### Dual-R9700 Interconnect Probe (`HIP_VISIBLE_DEVICES=0,1`)
- GPUs: `dev 0` (`pci=0000:03:00`) and `dev 1` (`pci=0000:07:00`), both `gfx1201`, `hipDeviceCanAccessPeer = 1` bidirectionally, `hipDeviceEnablePeerAccess` succeeds both ways.
- `hipMemcpyPeerAsync` unidirectional (`0 -> 1`) / bidirectional (`0 <-> 1` aggregate):
  - `8 KiB`: `5.90 us (1.39 GB/s)` uni / `5.62 us (2.92 GB/s agg)` bidir
  - `64 KiB`: `8.27 us (7.92 GB/s)` uni / `10.26 us (12.78 GB/s agg)` bidir
  - `1 MiB`: `51.08 us (20.53 GB/s)` uni / `54.16 us (38.72 GB/s agg)` bidir
  - `16 MiB`: `600.31 us (27.95 GB/s)` uni / `607.65 us (55.22 GB/s agg)` bidir
