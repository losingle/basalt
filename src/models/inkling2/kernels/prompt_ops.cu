// src/models/inkling2/kernels/prompt_ops.cu - the prompt path's small kernels: the experts' plan as a stable counting sort
// of a chunk's (row, slot) pairs by expert, and the staged sliding-window keys moved into the window rings.
#include "basalt/models/inkling2/prompt_kernels.hpp"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace basalt::models::inkling2 {
namespace {

#if defined(__HIP_PLATFORM_AMD__)
constexpr int kSortPairs = 256;    // pairs a counting block takes (more CTAs fill CUs on RDNA4)
#else
constexpr int kSortPairs = 1024;   // pairs a counting block takes
#endif
constexpr int kMaxExpert = 512;

__device__ __forceinline__ void lds_barrier() {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait 0xffff" ::: "memory");
#else
    __syncthreads();
#endif
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("inkling2 ") + what + ": " + cudaGetErrorString(e));
}

int sort_blocks(int pairs) { return (pairs + kSortPairs - 1) / kSortPairs; }

// Block b counts the experts of pairs [b kSortPairs, (b + 1) kSortPairs).
__global__ void __launch_bounds__(256) sort_count_kernel(const int32_t* __restrict__ ids, int pairs, int n_expert,
                                                         int32_t* __restrict__ counts) {
    __shared__ int32_t hist[kMaxExpert];
    for (int e = threadIdx.x; e < n_expert; e += blockDim.x) hist[e] = 0;
    lds_barrier();
    const int lo = blockIdx.x * kSortPairs, hi = min(pairs, lo + kSortPairs);
    for (int i = lo + threadIdx.x; i < hi; i += blockDim.x) atomicAdd(&hist[ids[i]], 1);
    lds_barrier();
    for (int e = threadIdx.x; e < n_expert; e += blockDim.x) counts[(size_t) blockIdx.x * n_expert + e] = hist[e];
}

// One block: each expert's first entry (bounds) and each counting block's first entry of each expert (counts, in place).
__global__ void __launch_bounds__(kMaxExpert) sort_scan_kernel(int32_t* __restrict__ counts, int n_blocks, int n_expert,
                                                               int pairs, int32_t* __restrict__ bounds) {
    const int e = threadIdx.x;
    int run = 0;
    if (e < n_expert)
        for (int b = 0; b < n_blocks; ++b) {
            const int c = counts[(size_t) b * n_expert + e];
            counts[(size_t) b * n_expert + e] = run;
            run += c;
        }
#if defined(__HIP_PLATFORM_AMD__)
    static_assert(kMaxExpert == 512, "sort_scan_kernel assumes 512 threads (16 warps)");
    const int warp = e >> 5, lane = e & 31;
    const int32_t t = (e < n_expert) ? run : 0;
    int32_t inc = t;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int32_t v = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += v;
    }
    __shared__ int32_t wsum[16];
    if (lane == 31) wsum[warp] = inc;
    lds_barrier();
    int32_t w_pref = (lane < warp) ? wsum[lane] : 0;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) w_pref += __shfl_xor_sync(0xffffffffu, w_pref, o);
    const int32_t excl = w_pref + inc - t;
    if (e < n_expert) {
        bounds[e] = excl;
        for (int b = 0; b < n_blocks; ++b) counts[(size_t) b * n_expert + e] += excl;
    }
    if (e == 0) bounds[n_expert] = pairs;
#else
    __shared__ int32_t total[kMaxExpert];
    total[e] = e < n_expert ? run : 0;
    __syncthreads();
    if (e == 0) {
        int at = 0;
        for (int x = 0; x < n_expert; ++x) {
            const int t = total[x];
            total[x] = at;
            at += t;
        }
    }
    __syncthreads();
    if (e < n_expert) {
        bounds[e] = total[e];
        for (int b = 0; b < n_blocks; ++b) counts[(size_t) b * n_expert + e] += total[e];
    }
    if (e == 0) bounds[n_expert] = pairs;
#endif
}

// One warp a counting block: its pairs in order, 32 at a time; a pair's place is its expert's next entry plus the lanes
// before it with the same expert, so the entries of an expert keep the pairs' order.
__global__ void __launch_bounds__(32) sort_scatter_kernel(const int32_t* __restrict__ ids, int pairs, int k, int n_expert,
                                                          const int32_t* __restrict__ counts, int32_t* __restrict__ tok,
                                                          int32_t* __restrict__ dst, int32_t* __restrict__ exp) {
    __shared__ int32_t next[kMaxExpert];
    const int lane = threadIdx.x;
    for (int e = lane; e < n_expert; e += 32) next[e] = counts[(size_t) blockIdx.x * n_expert + e];
    __syncwarp();
    const int lo = blockIdx.x * kSortPairs, hi = min(pairs, lo + kSortPairs);
    for (int i0 = lo; i0 < hi; i0 += 32) {
        const int i = i0 + lane;
        const int e = i < hi ? ids[i] : -1;
        const unsigned same = __match_any_sync(0xffffffffu, e);
        const int rank = __popc(same & ((1u << lane) - 1u));
        if (e >= 0) {
            const int at = next[e] + rank;
            tok[at] = i / k;
            dst[at] = i;
            exp[at] = e;
        }
        __syncwarp();
        if (e >= 0 && rank == 0) next[e] += __popc(same);
        __syncwarp();
    }
}

__global__ void __launch_bounds__(256) sort_count_ep2_kernel(const int32_t* __restrict__ ids, int pairs, int n_local, int rank,
                                                             int32_t* __restrict__ counts) {
    __shared__ int32_t hist[kMaxExpert];
    for (int e = threadIdx.x; e < n_local; e += blockDim.x) hist[e] = 0;
    lds_barrier();
    const int lo = blockIdx.x * kSortPairs, hi = min(pairs, lo + kSortPairs);
    for (int i = lo + threadIdx.x; i < hi; i += blockDim.x) {
        const int ge = ids[i];
        if ((ge & 1) == rank) atomicAdd(&hist[ge >> 1], 1);
    }
    lds_barrier();
    for (int e = threadIdx.x; e < n_local; e += blockDim.x) counts[(size_t) blockIdx.x * n_local + e] = hist[e];
}

__global__ void __launch_bounds__(kMaxExpert) sort_scan_ep2_kernel(int32_t* __restrict__ counts, int n_blocks, int n_local,
                                                                   int32_t* __restrict__ bounds) {
    __shared__ int32_t total[kMaxExpert];
    __shared__ int32_t tot_local;
    const int e = threadIdx.x;
    int run = 0;
    if (e < n_local)
        for (int b = 0; b < n_blocks; ++b) {
            const int c = counts[(size_t) b * n_local + e];
            counts[(size_t) b * n_local + e] = run;
            run += c;
        }
    total[e] = e < n_local ? run : 0;
    lds_barrier();
    if (e == 0) {
        int at = 0;
        for (int x = 0; x < n_local; ++x) {
            const int t = total[x];
            total[x] = at;
            at += t;
        }
        tot_local = at;
    }
    lds_barrier();
    if (e < n_local) {
        bounds[e] = total[e];
        for (int b = 0; b < n_blocks; ++b) counts[(size_t) b * n_local + e] += total[e];
    }
    if (e == 0) bounds[n_local] = tot_local;
}

__global__ void __launch_bounds__(32) sort_scatter_ep2_kernel(const int32_t* __restrict__ ids, int pairs, int k, int n_local, int rank,
                                                              const int32_t* __restrict__ counts, int32_t* __restrict__ tok,
                                                              int32_t* __restrict__ dst, int32_t* __restrict__ exp) {
    __shared__ int32_t next[kMaxExpert];
    const int lane = threadIdx.x;
    for (int e = lane; e < n_local; e += 32) next[e] = counts[(size_t) blockIdx.x * n_local + e];
    __syncwarp();
    const int lo = blockIdx.x * kSortPairs, hi = min(pairs, lo + kSortPairs);
    for (int i0 = lo; i0 < hi; i0 += 32) {
        const int i = i0 + lane;
        const int ge = i < hi ? ids[i] : -1;
        const int e = (ge >= 0 && (ge & 1) == rank) ? (ge >> 1) : -1;
        const unsigned same = __match_any_sync(0xffffffffu, e);
        const int rank_in_warp = __popc(same & ((1u << lane) - 1u));
        if (e >= 0) {
            const int at = next[e] + rank_in_warp;
            tok[at] = i / k;
            dst[at] = i;
            exp[at] = e;
        }
        __syncwarp();
        if (e >= 0 && rank_in_warp == 0) next[e] += __popc(same);
        __syncwarp();
    }
}

__global__ void __launch_bounds__(256) sort_count_ep2_asym_kernel(const int32_t* __restrict__ ids, int pairs,
                                                                  int n0_experts, int n_local, int rank,
                                                                  int32_t* __restrict__ counts) {
    __shared__ int32_t hist[kMaxExpert];
    for (int e = threadIdx.x; e < n_local; e += blockDim.x) hist[e] = 0;
    lds_barrier();
    const int lo = blockIdx.x * kSortPairs, hi = min(pairs, lo + kSortPairs);
    for (int i = lo + threadIdx.x; i < hi; i += blockDim.x) {
        const int ge = ids[i];
        if (rank == 0) {
            if (ge >= 0 && ge < n0_experts) atomicAdd(&hist[ge], 1);
        } else {
            if (ge >= n0_experts && ge - n0_experts < n_local) atomicAdd(&hist[ge - n0_experts], 1);
        }
    }
    lds_barrier();
    for (int e = threadIdx.x; e < n_local; e += blockDim.x) counts[(size_t) blockIdx.x * n_local + e] = hist[e];
}

__global__ void __launch_bounds__(32) sort_scatter_ep2_asym_kernel(const int32_t* __restrict__ ids, int pairs, int k,
                                                                   int n0_experts, int n_local, int rank,
                                                                   const int32_t* __restrict__ counts,
                                                                   int32_t* __restrict__ tok, int32_t* __restrict__ dst,
                                                                   int32_t* __restrict__ exp) {
    __shared__ int32_t next[kMaxExpert];
    const int lane = threadIdx.x;
    for (int e = lane; e < n_local; e += 32) next[e] = counts[(size_t) blockIdx.x * n_local + e];
    __syncwarp();
    const int lo = blockIdx.x * kSortPairs, hi = min(pairs, lo + kSortPairs);
    for (int i0 = lo; i0 < hi; i0 += 32) {
        const int i = i0 + lane;
        const int ge = i < hi ? ids[i] : -1;
        const int le = (rank == 0) ? ge : (ge - n0_experts);
        const int e = (ge >= 0 && ((rank == 0 && ge < n0_experts) || (rank == 1 && ge >= n0_experts)) && le < n_local)
                          ? le
                          : -1;
        const unsigned same = __match_any_sync(0xffffffffu, e);
        const int rank_in_warp = __popc(same & ((1u << lane) - 1u));
        if (e >= 0) {
            const int at = next[e] + rank_in_warp;
            tok[at] = i / k;
            dst[at] = i;
            exp[at] = e;
        }
        __syncwarp();
        if (e >= 0 && rank_in_warp == 0) next[e] += __popc(same);
        __syncwarp();
    }
}

#if defined(BASALT_HIP)
__global__ void __launch_bounds__(kMaxExpert) sort_scan_ep2_balanced_kernel(int32_t* __restrict__ counts, int n_blocks,
                                                                            int n_expert_total, int rank,
                                                                            int32_t* __restrict__ bounds,
                                                                            uint32_t* __restrict__ owner_mask) {
    __shared__ int32_t total[kMaxExpert];
    __shared__ int32_t sh_idx[kMaxExpert];
    __shared__ int32_t sh_cnt[kMaxExpert];
    __shared__ uint32_t sh_mask[16];
    __shared__ int32_t tot_local;
    const int e = threadIdx.x;
    int run = 0;
    if (e < n_expert_total) {
        for (int b = 0; b < n_blocks; ++b) {
            const int c = counts[(size_t) b * n_expert_total + e];
            counts[(size_t) b * n_expert_total + e] = run;
            run += c;
        }
    }
    total[e] = e < n_expert_total ? run : 0;
    if (e < 16) sh_mask[e] = 0u;
    lds_barrier();
    if (e == 0) {
        int m = 0;
        for (int x = 0; x < n_expert_total; ++x) {
            const int c = total[x];
            if (c > 0) {
                sh_idx[m] = x;
                sh_cnt[m] = c;
                ++m;
            }
        }
        for (int i = 1; i < m; ++i) {
            const int32_t ke = sh_idx[i];
            const int32_t kc = sh_cnt[i];
            int j = i - 1;
            while (j >= 0 && (sh_cnt[j] < kc || (sh_cnt[j] == kc && sh_idx[j] > ke))) {
                sh_idx[j + 1] = sh_idx[j];
                sh_cnt[j + 1] = sh_cnt[j];
                --j;
            }
            sh_idx[j + 1] = ke;
            sh_cnt[j + 1] = kc;
        }
        int load0 = 0, load1 = 0;
        for (int i = 0; i < m; ++i) {
            const int32_t ke = sh_idx[i];
            const int32_t kc = sh_cnt[i];
            const int32_t cost = (((kc + 63) >> 6) * 64) + kc + 64;
            if (load0 <= load1) {
                load0 += cost;
            } else {
                load1 += cost;
                sh_mask[ke >> 5] |= (1u << (ke & 31));
            }
        }
        int at = 0;
        for (int x = 0; x < n_expert_total; ++x) {
            const bool mine = ((sh_mask[x >> 5] >> (x & 31)) & 1u) == (uint32_t) rank;
            const int t = mine ? total[x] : 0;
            total[x] = at;
            at += t;
        }
        tot_local = at;
    }
    lds_barrier();
    if (e < 16) owner_mask[e] = sh_mask[e];
    if (e < n_expert_total) {
        bounds[e] = total[e];
        const bool mine = ((sh_mask[e >> 5] >> (e & 31)) & 1u) == (uint32_t) rank;
        if (mine) {
            for (int b = 0; b < n_blocks; ++b) counts[(size_t) b * n_expert_total + e] += total[e];
        }
    }
    if (e == 0) bounds[n_expert_total] = tot_local;
}

__global__ void __launch_bounds__(32) sort_scatter_ep2_balanced_kernel(
    const int32_t* __restrict__ ids, int pairs, int k, int n_expert_total, int rank, const int32_t* __restrict__ counts,
    int32_t* __restrict__ tok, int32_t* __restrict__ dst, int32_t* __restrict__ exp,
    const uint32_t* __restrict__ owner_mask) {
    __shared__ int32_t next[kMaxExpert];
    __shared__ uint32_t sh_mask[16];
    const int lane = threadIdx.x;
    for (int e = lane; e < n_expert_total; e += 32) next[e] = counts[(size_t) blockIdx.x * n_expert_total + e];
    if (lane < 16) sh_mask[lane] = owner_mask[lane];
    __syncwarp();
    const int lo = blockIdx.x * kSortPairs, hi = min(pairs, lo + kSortPairs);
    for (int i0 = lo; i0 < hi; i0 += 32) {
        const int i = i0 + lane;
        const int ge = i < hi ? ids[i] : -1;
        const int e = (ge >= 0 && (((sh_mask[ge >> 5] >> (ge & 31)) & 1u) == (uint32_t) rank)) ? ge : -1;
        const unsigned same = __match_any_sync(0xffffffffu, e);
        const int rank_in_warp = __popc(same & ((1u << lane) - 1u));
        if (e >= 0) {
            const int at = next[e] + rank_in_warp;
            tok[at] = i / k;
            dst[at] = i;
            exp[at] = e;
        }
        __syncwarp();
        if (e >= 0 && rank_in_warp == 0) next[e] += __popc(same);
        __syncwarp();
    }
}
#endif

// One 16-byte piece of one position's cell (its key or value rows of every head): x = position, y = (value).
__global__ void stage_to_ring_kernel(const uint4* __restrict__ k_stage, const uint4* __restrict__ v_stage, int64_t stage_cap,
                                     uint4* __restrict__ k_ring, uint4* __restrict__ v_ring, int64_t ring_cap, int64_t first,
                                     int pieces) {
    const int64_t p = first + blockIdx.x;
    const uint4* src = (blockIdx.y ? v_stage : k_stage) + (size_t) (p % stage_cap) * pieces;
    uint4* dst = (blockIdx.y ? v_ring : k_ring) + (size_t) (p % ring_cap) * pieces;
    for (int i = threadIdx.x; i < pieces; i += blockDim.x) dst[i] = src[i];
}

__global__ void prompt_rows_kernel(int32_t* __restrict__ pos, int64_t pos0, int rows, int32_t* __restrict__ bounds) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows) pos[i] = (int32_t) (pos0 + i);
    if (i == 0) {
        bounds[0] = 0;
        bounds[1] = rows;
    }
}

}  // namespace

void prompt_rows(int32_t* pos, int64_t pos0, int rows, int32_t* bounds, void* stream) {
    if (rows <= 0) return;
    prompt_rows_kernel<<<(rows + 255) / 256, 256, 0, (cudaStream_t) stream>>>(pos, pos0, rows, bounds);
    check("prompt_rows");
}

size_t moe_sort_scratch(int pairs, int n_expert) { return (size_t) sort_blocks(pairs) * (size_t) n_expert * sizeof(int32_t); }

void moe_sort(const int32_t* ids, int rows, int k, int n_expert, void* scratch, int32_t* bounds, int32_t* tok, int32_t* dst,
              int32_t* exp, void* stream) {
    const int pairs = rows * k;
    if (pairs <= 0) return;
    if (n_expert > kMaxExpert) throw std::runtime_error("inkling2 moe_sort: more than 512 experts");
    cudaStream_t s = (cudaStream_t) stream;
    int32_t* counts = static_cast<int32_t*>(scratch);
    const int nb = sort_blocks(pairs);
    sort_count_kernel<<<nb, 256, 0, s>>>(ids, pairs, n_expert, counts);
    check("moe_sort/count");
    sort_scan_kernel<<<1, kMaxExpert, 0, s>>>(counts, nb, n_expert, pairs, bounds);
    check("moe_sort/scan");
    sort_scatter_kernel<<<nb, 32, 0, s>>>(ids, pairs, k, n_expert, counts, tok, dst, exp);
    check("moe_sort/scatter");
}

void moe_sort_ep2(const int32_t* ids, int rows, int k, int n_expert_total, int rank, void* scratch, int32_t* bounds,
                  int32_t* tok, int32_t* dst, int32_t* exp, void* stream) {
    const int pairs = rows * k;
    if (pairs <= 0) return;
    if ((n_expert_total & 1) != 0) throw std::runtime_error("inkling2 moe_sort_ep2: odd n_expert");
    const int n_local = n_expert_total / 2;
    if (n_local > kMaxExpert) throw std::runtime_error("inkling2 moe_sort_ep2: more than 512 local experts");
    cudaStream_t s = (cudaStream_t) stream;
    int32_t* counts = static_cast<int32_t*>(scratch);
    const int nb = sort_blocks(pairs);
    sort_count_ep2_kernel<<<nb, 256, 0, s>>>(ids, pairs, n_local, rank, counts);
    check("moe_sort_ep2/count");
    sort_scan_ep2_kernel<<<1, kMaxExpert, 0, s>>>(counts, nb, n_local, bounds);
    check("moe_sort_ep2/scan");
    sort_scatter_ep2_kernel<<<nb, 32, 0, s>>>(ids, pairs, k, n_local, rank, counts, tok, dst, exp);
    check("moe_sort_ep2/scatter");
}

void moe_sort_ep2_asym(const int32_t* ids, int rows, int k, int n_expert_total, int n0_experts, int rank,
                       void* scratch, int32_t* bounds, int32_t* tok, int32_t* dst, int32_t* exp, void* stream) {
    const int pairs = rows * k;
    if (pairs <= 0) return;
    if (n0_experts <= 0 || n0_experts >= n_expert_total)
        throw std::runtime_error("inkling2 moe_sort_ep2_asym: invalid n0_experts");
    if (rank != 0 && rank != 1) throw std::runtime_error("inkling2 moe_sort_ep2_asym: invalid rank");
    const int n_local = (rank == 0) ? n0_experts : (n_expert_total - n0_experts);
    if (n_local > kMaxExpert) throw std::runtime_error("inkling2 moe_sort_ep2_asym: more than 512 local experts");
    cudaStream_t s = (cudaStream_t) stream;
    int32_t* counts = static_cast<int32_t*>(scratch);
    const int nb = sort_blocks(pairs);
    sort_count_ep2_asym_kernel<<<nb, 256, 0, s>>>(ids, pairs, n0_experts, n_local, rank, counts);
    check("moe_sort_ep2_asym/count");
    sort_scan_ep2_kernel<<<1, kMaxExpert, 0, s>>>(counts, nb, n_local, bounds);
    check("moe_sort_ep2_asym/scan");
    sort_scatter_ep2_asym_kernel<<<nb, 32, 0, s>>>(ids, pairs, k, n0_experts, n_local, rank, counts, tok, dst, exp);
    check("moe_sort_ep2_asym/scatter");
}

#if defined(BASALT_HIP)
void moe_sort_ep2_balanced(const int32_t* ids, int rows, int k, int n_expert_total, int rank, void* scratch,
                           int32_t* bounds, int32_t* tok, int32_t* dst, int32_t* exp, uint32_t* owner_mask,
                           void* stream) {
    const int pairs = rows * k;
    if (pairs <= 0) return;
    if (n_expert_total > kMaxExpert) throw std::runtime_error("inkling2 moe_sort_ep2_balanced: more than 512 experts");
    cudaStream_t s = (cudaStream_t) stream;
    int32_t* counts = static_cast<int32_t*>(scratch);
    const int nb = sort_blocks(pairs);
    sort_count_kernel<<<nb, 256, 0, s>>>(ids, pairs, n_expert_total, counts);
    check("moe_sort_ep2_balanced/count");
    sort_scan_ep2_balanced_kernel<<<1, kMaxExpert, 0, s>>>(counts, nb, n_expert_total, rank, bounds, owner_mask);
    check("moe_sort_ep2_balanced/scan");
    sort_scatter_ep2_balanced_kernel<<<nb, 32, 0, s>>>(ids, pairs, k, n_expert_total, rank, counts, tok, dst, exp,
                                                       owner_mask);
    check("moe_sort_ep2_balanced/scatter");
}
#endif

namespace {
__global__ void remap_ids_kernel(int32_t* __restrict__ ids, int n, const int32_t* __restrict__ map) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) ids[i] = map[ids[i]];
}
}  // namespace

void remap_ids(int32_t* ids, int n, const int32_t* map, void* stream) {
    if (n <= 0) return;
    remap_ids_kernel<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(ids, n, map);
    check("remap_ids");
}

void stage_to_ring(const void* k_stage, const void* v_stage, int64_t stage_cap, void* k_ring, void* v_ring, int64_t ring_cap,
                   int64_t pos0, int rows, int keep, int elem, void* stream, int kv_heads) {
    const int64_t end = pos0 + rows, first = end - keep > pos0 ? end - keep : pos0;
    const int n = (int) (end - first);
    if (n <= 0) return;
    const int pieces = kv_heads * kHeadDim * elem / 16;
    stage_to_ring_kernel<<<dim3((unsigned) n, 2), 128, 0, (cudaStream_t) stream>>>(
        static_cast<const uint4*>(k_stage), static_cast<const uint4*>(v_stage), stage_cap, static_cast<uint4*>(k_ring),
        static_cast<uint4*>(v_ring), ring_cap, first, pieces);
    check("stage_to_ring");
}

}  // namespace basalt::models::inkling2
