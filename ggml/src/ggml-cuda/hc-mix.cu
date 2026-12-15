// fork: the hyper-connection mix of qwen4exp for one token in one kernel.
//
// The graph computes, after the grouped norm xn = rms_norm(x) * w_norm (hc streams of n_embd):
//   lo_inject = (W_di . xn) * s_lo         W_di: [hc*n_embd -> n_lo + hc], Q8_0
//   gate      = W_up . silu(lo_inject[0:n_lo])   W_up: [n_lo -> hc*n_embd], Q8_0
//   mixed[e]  = s_mix * sum_c xn[c, e] * sigmoid(gate[c, e])
// as MUL_MAT, SCALE, VIEW, SILU, MUL_MAT, RESHAPE, DSV4_HC_PRE: four kernels, three of them
// shorter than the launch gap between them. Here one kernel does it: phase B computes the
// n_lo + hc rows of W_di (one block per row), a grid-wide barrier, then phase C computes groups of
// 32 embedding columns (the 4*32 rows of W_up they need, the stream mix, and the q8_1 block of
// the mat-vec that reads mixed). The grid is sized so that all blocks are resident at once,
// which the barrier needs.

#include "hc-mix.cuh"
#include "quantize.cuh"
#include "vecdotq.cuh"
#include "mmvq.cuh"

#if defined(GGML_USE_HIP)

static constexpr int HC_MIX_NT      = 256;
static constexpr int HC_MIX_HC      = 4;
static constexpr int HC_MIX_MAX_NLO = 1024;

// all blocks of the grid must be resident; bar[0] counts arrivals, bar[1] is the generation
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

static __global__ void __launch_bounds__(HC_MIX_NT) hc_mix_q8_0(
        const char * __restrict__ w_di, const int64_t stride_di, const int nrows_di, const int k_di,
        const block_q8_1 * __restrict__ xq,
        float * __restrict__ lo_inject, const float scale_lo,
        const char * __restrict__ w_up, const int64_t stride_up, const int n_lo,
        const float * __restrict__ xn, const int n_embd,
        float * __restrict__ mixed, block_q8_1 * __restrict__ mixed_q, const float scale_mix,
        unsigned int * bar) {
    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;
    constexpr int nwarps = HC_MIX_NT / WARP_SIZE;

    __shared__ float      red[nwarps];
    __shared__ block_q8_1 loq[HC_MIX_MAX_NLO / QK8_1];
    __shared__ float      gate_s[HC_MIX_HC * QK8_1];

    // phase B: lo_inject = s_lo * W_di . xn, one block per row, one Q8_0 block per thread
    const int nb_di = k_di / QK8_0;
    for (int r = blockIdx.x; r < nrows_di; r += gridDim.x) {
        const block_q8_0 * xr = (const block_q8_0 *) (w_di + r*stride_di);
        float tmp = 0.0f;
        for (int b = tid; b < nb_di; b += HC_MIX_NT) {
            const block_q8_0 * bx = xr + b;
            const block_q8_1 * by = xq + b;
            int sumi = 0;
#pragma unroll
            for (int j = 0; j < QK8_0/4; ++j) {
                sumi = ggml_cuda_dp4a(get_int_b2(bx->qs, j), get_int_b4(by->qs, j), sumi);
            }
            tmp += __half2float(bx->d) * __low2float(by->ds) * sumi;
        }
        tmp = warp_reduce_sum(tmp);
        if (lane == 0) {
            red[warp] = tmp;
        }
        __syncthreads();
        if (tid == 0) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < nwarps; ++w) {
                sum += red[w];
            }
            lo_inject[r] = scale_lo * sum;
        }
        __syncthreads();
    }

    hc_mix_grid_barrier(bar);

    // phase C: groups of 32 embedding columns
    const int ngroups = n_embd / QK8_1;
    if ((int) blockIdx.x >= ngroups) {
        return;
    }

    // silu(lo) as q8_1, the same arithmetic as the silu q8_1 producer
    for (int i = tid; i < n_lo; i += HC_MIX_NT) {
        const float v = lo_inject[i];
        quantize_q8_1_warp_store(loq, i, v / (1.0f + expf(-v)));
    }
    __syncthreads();

    const int nb_up = n_lo / QK8_0;
    const int part  = lane % 4;          // two of the eight ints of a block
    for (int g = blockIdx.x; g < ngroups; g += gridDim.x) {
        const int e0 = g * QK8_1;
        for (int j = warp; j < HC_MIX_HC * QK8_1; j += nwarps) {
            const int c = j / QK8_1;
            const int e = e0 + j % QK8_1;
            const block_q8_0 * xr = (const block_q8_0 *) (w_up + (int64_t) (c*n_embd + e)*stride_up);
            float tmp = 0.0f;
            for (int kb = lane / 4; kb < nb_up; kb += WARP_SIZE / 4) {
                const block_q8_0 * bx = xr + kb;
                int sumi = ggml_cuda_dp4a(get_int_b2(bx->qs, 2*part + 0), get_int_b4(loq[kb].qs, 2*part + 0), 0);
                sumi     = ggml_cuda_dp4a(get_int_b2(bx->qs, 2*part + 1), get_int_b4(loq[kb].qs, 2*part + 1), sumi);
                tmp += __half2float(bx->d) * __low2float(loq[kb].ds) * sumi;
            }
            tmp = warp_reduce_sum(tmp);
            if (lane == 0) {
                gate_s[j] = tmp;
            }
        }
        __syncthreads();
        if (warp == 0) {
            const int e = e0 + lane;
            float sum = 0.0f;
#pragma unroll
            for (int c = 0; c < HC_MIX_HC; ++c) {
                const float xv = xn[c*n_embd + e];
                const float wv = 1.0f / (1.0f + expf(-gate_s[c*QK8_1 + lane]));
                sum += xv * wv;
            }
            const float m = scale_mix * sum;
            mixed[e] = m;
            if (mixed_q != nullptr) {
                quantize_q8_1_warp_store(mixed_q, e, m);
            }
        }
        __syncthreads();
    }
}

bool ggml_cuda_hc_mix_supported(int n_embd, int hc, int64_t k_di, int64_t nrows_di, int64_t n_lo) {
    return hc == HC_MIX_HC && n_embd % QK8_1 == 0 && k_di == (int64_t) hc*n_embd && k_di % QK8_0 == 0 &&
           n_lo % QK8_1 == 0 && n_lo <= HC_MIX_MAX_NLO && nrows_di == n_lo + hc;
}

bool ggml_cuda_hc_mix_q8_0(ggml_backend_cuda_context & ctx,
        const ggml_tensor * w_di, const ggml_tensor * xn_src1, ggml_tensor * lo_inject, float scale_lo,
        const ggml_tensor * w_up, const float * xn, int n_embd,
        ggml_tensor * mixed, block_q8_1 * mixed_q, float scale_mix) {
    cudaStream_t stream = ctx.stream();

    if (ctx.hc_mix_barrier == nullptr) {
        // allocated once, outside a capture: captured graphs keep the address
        cudaStreamCaptureStatus capture_status;
        CUDA_CHECK(cudaStreamIsCapturing(stream, &capture_status));
        if (capture_status != cudaStreamCaptureStatusNone) {
            return false;
        }
        CUDA_CHECK(cudaMalloc(&ctx.hc_mix_barrier, 2*sizeof(unsigned int)));
        CUDA_CHECK(cudaMemsetAsync(ctx.hc_mix_barrier, 0, 2*sizeof(unsigned int), stream));
        int per_sm = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, hc_mix_q8_0, HC_MIX_NT, 0));
        ctx.hc_mix_max_blocks = per_sm * ggml_cuda_info().devices[ctx.device].nsm;
    }
    if (ctx.hc_mix_max_blocks < 1) {
        return false;
    }

    const int64_t k_di     = w_di->ne[0];
    const int64_t nrows_di = w_di->ne[1];
    const int64_t n_lo     = w_up->ne[0];

    const void * xq = ggml_cuda_mmvq_src1_cache_find(ctx, xn_src1, stream);
    ggml_cuda_pool_alloc<char> xq_alloc(ctx.pool());
    if (xq == nullptr) {
        xq_alloc.alloc(ggml_cuda_mmvq_q8_1_size(xn_src1));
        quantize_row_q8_1_cuda(xn_src1->data, xn_src1->type, xq_alloc.get(), k_di, xn_src1->nb[1] / sizeof(float),
                               xn_src1->nb[2] / sizeof(float), xn_src1->nb[3] / sizeof(float),
                               GGML_PAD(k_di, MATRIX_ROW_PADDING), 1, 1, 1, stream);
        xq = xq_alloc.get();
    }

    const int nblocks = (int) std::min<int64_t>(ctx.hc_mix_max_blocks, std::max<int64_t>(nrows_di, n_embd / QK8_1));
    hc_mix_q8_0<<<nblocks, HC_MIX_NT, 0, stream>>>(
        (const char *) w_di->data, w_di->nb[1], (int) nrows_di, (int) k_di,
        (const block_q8_1 *) xq,
        (float *) lo_inject->data, scale_lo,
        (const char *) w_up->data, w_up->nb[1], (int) n_lo,
        xn, n_embd,
        (float *) mixed->data, mixed_q, scale_mix,
        ctx.hc_mix_barrier);
    return true;
}

#else

bool ggml_cuda_hc_mix_supported(int, int, int64_t, int64_t, int64_t) {
    return false;
}

bool ggml_cuda_hc_mix_q8_0(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *, float,
        const ggml_tensor *, const float *, int, ggml_tensor *, block_q8_1 *, float) {
    return false;
}

#endif // GGML_USE_HIP
