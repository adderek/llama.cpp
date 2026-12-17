#pragma once

#include "common.cuh"
#include "quantize.cuh"

#if defined(GGML_USE_HIP)
// grid-wide barrier of the fused kernels (hc-mix.cu, shexp-fused.cu): all blocks of the grid must be resident;
// bar[0] counts arrivals, bar[1] is the generation
static __device__ __forceinline__ void hc_mix_grid_barrier(unsigned int * bar, unsigned int * mark = nullptr) {
    __syncthreads();
    if (threadIdx.x == 0) {
        if (mark != nullptr) {
            mark[0] = (unsigned int) wall_clock64();
        }
        const unsigned int gen = __hip_atomic_load(bar + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        if (__hip_atomic_fetch_add(bar, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == gridDim.x - 1) {
            __hip_atomic_store(bar, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_fetch_add(bar + 1, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        } else {
            // relaxed in the loop: an acquire load invalidates L0 and GL1 on every iteration (the fence below acquires)
            while (__hip_atomic_load(bar + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) == gen) {
                __builtin_amdgcn_s_sleep(1);
            }
        }
        if (mark != nullptr) {
            mark[1] = (unsigned int) wall_clock64();
        }
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
}

// max over the 32 lanes with DPP and one swizzle, as warp_reduce_sum does: warp_reduce_max goes through
// __shfl_xor (ds_bpermute, 5 a value through the LDS crossbar), which made the batched quantize of 8 values take
// ~3 us with ~22 waves per CU doing it (measured). max is exact, so the result is the same.
static __device__ __forceinline__ float hc_warp_reduce_max32(float x) {
#if defined(GGML_USE_HIP) && WARP_SIZE == 32
    x = fmaxf(x, ggml_hip_dpp_update<GGML_HIP_DPP_QUAD_PERM_1032>(x));
    x = fmaxf(x, ggml_hip_dpp_update<GGML_HIP_DPP_QUAD_PERM_2301>(x));
    x = fmaxf(x, ggml_hip_dpp_update<GGML_HIP_DPP_ROW_HALF_MIRROR>(x));
    x = fmaxf(x, ggml_hip_dpp_update<GGML_HIP_DPP_ROW_ROR_8>(x));
    return fmaxf(x, ggml_hip_swizzle<GGML_HIP_SWIZZLE_SWAP16>(x));
#else
    return warp_reduce_max<32>(x);
#endif
}

// quantize_q8_1_warp_store for n values a lane (n blocks of 32 of y), with the same arithmetic: the warp reductions
// of all n are issued together, so their latencies overlap instead of adding up
template <int n>
static __device__ __forceinline__ void quantize_q8_1_warp_store_n(block_q8_1 * y, const int (&i)[n], const float (&x)[n]) {
    float  amax[n];
    float  d[n];
    int8_t q[n];
    int    sum[n];
#pragma unroll
    for (int k = 0; k < n; ++k) {
        amax[k] = hc_warp_reduce_max32(fabsf(x[k]));
    }
#pragma unroll
    for (int k = 0; k < n; ++k) {
        d[k] = amax[k] / 127.0f;
        q[k] = amax[k] == 0.0f ? 0 : roundf(x[k] / d[k]);
    }
#pragma unroll
    for (int k = 0; k < n; ++k) {
        sum[k] = warp_reduce_sum<QK8_1, true>((int) q[k]);
    }
#pragma unroll
    for (int k = 0; k < n; ++k) {
        y[i[k] / QK8_1].qs[i[k] % QK8_1] = q[k];
        if (i[k] % QK8_1 == 0) {
            y[i[k] / QK8_1].ds = make_half2(d[k], d[k] * sum[k]);
        }
    }
}

// Block barriers for waves that keep weight loads in flight. Vector loads complete in issue order (vmcnt), and in
// WGP mode __syncthreads() is a workgroup fence that waits for all of them (vmcnt(0)). These order LDS only; global
// stores that another block reads are waited for explicitly (vscnt), and after a control thread's agent-scope
// acquire every wave invalidates its own L0 (the waves of a block can sit on both CUs of a WGP; GL1 is shared by
// the block's shader array and was invalidated by the acquire).
static __device__ __forceinline__ void hc_sync_lds() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}
static __device__ __forceinline__ void hc_stores_done() {
    asm volatile("s_waitcnt_vscnt null, 0x0" ::: "memory");
}
static __device__ __forceinline__ void hc_l0_inv() {
    asm volatile("buffer_gl0_inv" ::: "memory");
}

// the grid barrier run by one control thread of a wave that has no other loads in flight
static __device__ __forceinline__ void hc_mix_grid_barrier_ctl(unsigned int * bar, unsigned int nblk, bool ctl, unsigned int * mark) {
    hc_stores_done();
    hc_sync_lds();
    if (ctl) {
        if (mark != nullptr) {
            mark[0] = (unsigned int) wall_clock64();
        }
        const unsigned int gen = __hip_atomic_load(bar + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        if (__hip_atomic_fetch_add(bar, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == nblk - 1) {
            __hip_atomic_store(bar, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_fetch_add(bar + 1, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        } else {
            // relaxed in the loop: an acquire load invalidates L0 and GL1 on every iteration
            while (__hip_atomic_load(bar + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) == gen) {
                __builtin_amdgcn_s_sleep(1);
            }
        }
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        if (mark != nullptr) {
            mark[1] = (unsigned int) wall_clock64();
        }
    }
    hc_sync_lds();
    hc_l0_inv();
}

// fork: per-block timestamps of the fused kernels for phase timing, GGML_CUDA_FUSED_TIMING=<file> (written when the
// context is freed), GGML_CUDA_FUSED_TIMING_SKIP=<launches> (default 2000). Per kernel kind FT_NREC records of
// FT_REC words: ncols, gridDim, flags, 0, then FT_SLOTS wall_clock64() values per block. buf[kind] counts launches,
// buf[8 + kind] the blocks of the running launch that reached ft_end.
static constexpr int FT_KINDS = 2; // 0: hc_mix_q8_0, 1: shexp_fused_q8_0
static constexpr int FT_SLOTS = 10;
static constexpr int FT_MAXB  = 512;
static constexpr int FT_REC   = 4 + FT_SLOTS*FT_MAXB;
static constexpr int FT_NREC  = 2048;
static constexpr size_t FT_WORDS = 16 + (size_t) FT_KINDS*FT_NREC*FT_REC;

// the record of this launch, or nullptr (timing off, or outside the recorded window); the launches of one kind must
// not overlap, and every block must call ft_end once
static __device__ __forceinline__ unsigned int * ft_record(unsigned int * ft, int kind, int skip, int ncols, int flags) {
    if (ft == nullptr) {
        return nullptr;
    }
    __shared__ unsigned int * rec_s;
    if (threadIdx.x == 0) {
        const unsigned int n = __hip_atomic_load(ft + kind, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        const int r = (int) n - skip;
        unsigned int * rec = nullptr;
        if (r >= 0 && r < FT_NREC && gridDim.x <= FT_MAXB) {
            rec = ft + 16 + ((size_t) kind*FT_NREC + r)*FT_REC;
            if (blockIdx.x == 0) {
                rec[0] = ncols; rec[1] = gridDim.x; rec[2] = flags; rec[3] = 0;
            }
            rec += 4 + blockIdx.x*FT_SLOTS;
            rec[0] = (unsigned int) wall_clock64();
            unsigned int hw;
            asm volatile("s_getreg_b32 %0, hwreg(HW_REG_HW_ID1)" : "=s"(hw));
            rec[9] = hw; // gfx11 HW_ID1: wave, SIMD, WGP, SA, SE
        }
        rec_s = rec;
    }
    __syncthreads();
    return rec_s;
}

static __device__ __forceinline__ void ft_mark(unsigned int * rec, int slot) {
    if (rec != nullptr && threadIdx.x == 0) {
        rec[slot] = (unsigned int) wall_clock64();
    }
}

// slot 7, and the last block of the launch advances the launch count
static __device__ __forceinline__ void ft_end(unsigned int * ft, unsigned int * rec, int kind) {
    if (ft == nullptr || threadIdx.x != 0) {
        return;
    }
    if (rec != nullptr) {
        rec[7] = (unsigned int) wall_clock64();
    }
    if (__hip_atomic_fetch_add(ft + 8 + kind, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) == gridDim.x - 1) {
        __hip_atomic_store(ft + 8 + kind, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_fetch_add(ft + kind, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
}
#endif

// fork: the timing buffer (allocated with the barrier) or nullptr, and its skip
unsigned int * ggml_cuda_fused_timing(ggml_backend_cuda_context & ctx, int & skip);
void ggml_cuda_fused_timing_dump(ggml_backend_cuda_context & ctx);

// allocates ctx.hc_mix_barrier once, outside a stream capture; false while it cannot
bool ggml_cuda_hc_mix_barrier_ready(ggml_backend_cuda_context & ctx, cudaStream_t stream);

// fork: qwen4exp's hyper-connection mix (W_di mat-vec, scale, silu, W_up mat-vec, gated stream mean)
// for up to 4 tokens in one kernel, see hc-mix.cu. False: not handled, run the nodes as usual.
bool ggml_cuda_hc_mix_supported(int n_embd, int hc, int64_t k_di, int64_t nrows_di, int64_t n_lo);

// with post: the residual update (DSV4_HC_POST, gated) and the grouped RMS norm before the mix are done too
struct ggml_cuda_hc_post_host {
    const float * x;
    const float * residual;
    const float * inject;
    int           stride_inject;
    float         gate_out;
    float *       res_out;
    const float * w_norm;
    float *       xn_out;
    float         eps;
};

bool ggml_cuda_hc_mix_q8_0(ggml_backend_cuda_context & ctx,
        const ggml_tensor * w_di, const ggml_tensor * xn_src1, ggml_tensor * lo_inject, float scale_lo,
        const ggml_tensor * w_up, const float * xn, int n_embd,
        ggml_tensor * mixed, block_q8_1 * mixed_q, float scale_mix, const ggml_cuda_hc_post_host * post = nullptr);
