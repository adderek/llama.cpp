#pragma once

#include "common.cuh"

#if defined(GGML_USE_HIP)
// grid-wide barrier of the fused kernels (hc-mix.cu, shexp-fused.cu): all blocks of the grid must be resident;
// bar[0] counts arrivals, bar[1] is the generation
static __device__ __forceinline__ void hc_mix_grid_barrier(unsigned int * bar) {
    __syncthreads();
    if (threadIdx.x == 0) {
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
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
}
#endif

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
