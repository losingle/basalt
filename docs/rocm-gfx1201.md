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

## 3. Verification Summary

### Unit & Parity Tests
- **CPU `ctest` (`ctest -L cpu -j8`)**: `84/84` Passed (`20.02 sec`, 0 failures).
- **GPU `ctest` (`HIP_VISIBLE_DEVICES=0 ctest -L gpu --output-on-failure`)**: `40/41` Passed, `1` Skipped (`#30 window_gemm_two_gpu`, expected single-GPU skip), `0` Failures (`124.97 sec`).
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

## 4. `basalt-bench` Throughput (Single R9700 vs `docs/models/inkling2.md` Reference)

Command (`HIP_VISIBLE_DEVICES=0`, `/mnt/nvme-ai/models/Inkling-2-Mini-NVFP4-q8.basalt`):
`bin/basalt-bench --model Inkling-2-Mini-NVFP4-q8.basalt -t conv,struct,prose -p 16384 --seed 42`
(and `-t conv --seed 42 --spec 1` for plain decode).

| Test | Phase 2C Baseline | Phase 3A+3B Measured | Speedup vs 2C | RTX 5090 400W ([docs/models/inkling2.md](models/inkling2.md)) | `llama.cpp` IQ4_NL ([docs/models/inkling2.md](models/inkling2.md)) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `pp16384` | `550 tok/s` | **1889 tok/s** (`15810` tok, `1884` wall) | **3.43x** | 12,310 tok/s (16K) | 3,093 (`pp512`) |
| `tg conv` (`--spec 8` DSpark) | `70.3 tok/s` (`54.9%` / `2.22`) | **108.2 tok/s** (`58.9%` / `2.07`) | **1.54x** | 347 tok/s | 94.5 tok/s |
| `tg conv` (`--spec 1` plain) | `38.7 tok/s` | **80.0 tok/s** (`1200` tok) | **2.07x** | - | - |
| `tg struct` (`--spec 8` DSpark) | `126.1 tok/s` (`93.8%` / `5.36`) | **191.8 tok/s** (`96.1%` / `5.75`) | **1.52x** | 628 tok/s | 92.5 tok/s |
| `tg prose` (`--spec 8` DSpark) | `57.6 tok/s` (`38.1%` / `1.92`) | **88.2 tok/s** (`47.4%` / `1.23`) | **1.53x** | 296 tok/s | 94.5 tok/s |

## 5. Known HIP Limitations & Phase 4–5 Optimization Roadmap

### Current Limitations
- `prefill_fp4` (`src/kernels/hip_stubs/prefill_fp4_stub.cpp`) is stubbed; NVFP4 prompt experts currently route to INT8 MMQ (`33 / 29 TOP/s`) instead of `gfx1201` BF16 WMMA tensor cores.
- `bf16_rows_dot` (`src/kernels/cuda/dense_ops.cu`) still uses a naive 1-token scalar HIP fallback (`158 us` at 300 rows) for loop controllers.
- Decode attention (`attn_split_kernel`) and decode experts (`native_down_sub8_kernel`, `native_gu_multi_kernel`) have high VGPR pressure / scratch spills on `gfx1201`; `MMVQ_MMA` is disabled on HIP.
- `src/core/vmm.cpp` returns `supported() = false` on HIP (32 GiB R9700 holds `Inkling-2-Mini-NVFP4-q8.basalt` with `13.7 GiB` headroom without expert spill, though extreme multi-hundred-K contexts that require VMM expert spilling remain gated until HIP virtual memory management is wired).
- `vision::current_context()` returns `nullptr` on HIP (`nvdec`/hardware video interop omitted; video decoding falls back to CPU).
- `gqa_attn_parity` skips CUDA frozen decode hashes on HIP and verifies HIP sweep determinism instead.

### Optimization Roadmap Toward Surpassing RTX 5090
1. **Phase 4A — Single-R9700 Core Kernels**:
   - Eliminate `attn_split_kernel` `1,552 B` / `1,120 B` scratch spill (`attn.cu`).
   - Branchless `nvfp4_scale_dev` & VGPR/occupancy fix for `native_expert_grouped` (`iq_kernels.cu`).
   - Native `gfx1201` 2-term BF16 WMMA `bf16_rows_dot` for loop controllers (`dense_ops.cu`).
   - Native `gfx1201` BF16 WMMA fused NVFP4 MoE GEMM (`moe_fp4_hip.cu`, un-stubbing `experts_fp4` for prompt prefill).
2. **Phase 4B — Remaining Single-R9700 Wins**:
   - Port `Q8_0` dense/MMQ prefill projections (`product()`), `dspark.commit`, `MMVQ_MMA`, and `window_gemm` to native `gfx1201` WMMA layouts with zero VGPR spills.
3. **Phase 5 — Dual-R9700 (`2× R9700`) TP/EP Parallelism**:
   - Shard `inkling2` decode & prefill across both R9700 cards (`2× 640 GB/s = 1.28 TB/s` aggregate bandwidth, `2× 241 TFLOP/s BF16 / 482 TOP/s INT8` aggregate compute) to challenge/surpass single RTX 5090 throughput.
