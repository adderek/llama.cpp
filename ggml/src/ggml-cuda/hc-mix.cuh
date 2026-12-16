#pragma once

#include "common.cuh"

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
            while (__hip_atomic_load(bar + 1, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) == gen) {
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

// fork: per-block timestamps of the fused kernels for phase timing, GGML_CUDA_FUSED_TIMING=<file> (written when the
// context is freed), GGML_CUDA_FUSED_TIMING_SKIP=<launches> (default 2000). Per kernel kind FT_NREC records of
// FT_REC words: ncols, gridDim, flags, 0, then FT_SLOTS wall_clock64() values per block. buf[0..FT_KINDS) count launches.
static constexpr int FT_KINDS = 2; // 0: hc_mix_q8_0, 1: shexp_fused_q8_0
static constexpr int FT_SLOTS = 10;
static constexpr int FT_MAXB  = 512;
static constexpr int FT_REC   = 4 + FT_SLOTS*FT_MAXB;
static constexpr int FT_NREC  = 2048;
static constexpr size_t FT_WORDS = 16 + (size_t) FT_KINDS*FT_NREC*FT_REC;

// the record of this launch, or nullptr (timing off, or outside the recorded window); the launches of one kind must
// not overlap and must keep their grid size
static __device__ __forceinline__ unsigned int * ft_record(unsigned int * ft, int kind, int skip, int ncols, int flags) {
    if (ft == nullptr) {
        return nullptr;
    }
    __shared__ unsigned int * rec_s;
    if (threadIdx.x == 0) {
        const unsigned int n = __hip_atomic_fetch_add(ft + kind, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        const int r = (int) (n / gridDim.x) - skip;
        unsigned int * rec = nullptr;
        if (r >= 0 && r < FT_NREC && gridDim.x <= FT_MAXB) {
            rec = ft + 16 + ((size_t) kind*FT_NREC + r)*FT_REC;
            if (blockIdx.x == 0) {
                rec[0] = ncols; rec[1] = gridDim.x; rec[2] = flags; rec[3] = 0;
            }
            rec += 4 + blockIdx.x*FT_SLOTS;
            rec[0] = (unsigned int) wall_clock64();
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
