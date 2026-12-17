// fork: the shared expert of qwen4exp, and the weighted sum of the routed experts before it, for up to 4 tokens
// in one kernel.
//
// The graph computes, with x the FFN input (n_embd) and Q8_0 shared expert weights:
//   moe = sum_k w[k] * down_k                     (MUL, VIEWs, ADDs: one moe_weighted_reduction kernel)
//   h   = silu(W_gate . x) * (W_up . x)           (MUL_MAT, MUL_MAT, SWIGLU: one mat-vec)
//   y   = moe + sigmoid(w_sg . x) * (W_down . h)  (quantize, MUL_MAT, MUL_MAT, SIGMOID, MUL, ADD: four kernels)
// Six kernels of 1-6 us each, most of it launch gaps. Here phase 1 computes the n_ff rows of h (one warp per row,
// gate and up together) and the gate scalar, a grid-wide barrier, then phase 2 quantizes h to q8_1 in every block
// and computes the n_embd rows of W_down (one warp per row) with the reduction and gate in the epilogue.

#include "shexp-fused.cuh"
#include "hc-mix.cuh"
#include "quantize.cuh"
#include "vecdotq.cuh"
#include "mmvq.cuh"

#if defined(GGML_USE_HIP)

static constexpr int SHX_NT       = 256;
static constexpr int SHX_MAX_COLS = 4;
static constexpr int SHX_MAX_FF   = 1024;
static constexpr int SHX_SPLIT    = 4; // warps per row of W_gate/W_up
static constexpr int SHX_ROWS     = SHX_NT / WARP_SIZE / SHX_SPLIT;
static constexpr int SHX_GROUP_COUNTERS = 512; // offset of the h group counters among hc-mix's group counters

struct shexp_args {
    const block_q8_1 * xq;      // q8_1 rows of x, stride_q blocks per token
    int                stride_q;
    const float *      x;       // f32 x, stride_x floats per token (for the gate scalar)
    int                stride_x;
    const char *       w_gate;  // [n_embd -> n_ff] Q8_0
    const char *       w_up;
    int64_t            stride_gu;
    const float *      w_sg;    // [n_embd] f32
    const char *       w_down;  // [n_ff -> n_embd] Q8_0
    int64_t            stride_down;
    int                n_embd;
    int                n_ff;
    float *            h;       // scratch [n_ff, ncols]
    block_q8_1 *       hq;      // scratch: h as q8_1, n_ff/QK8_1 blocks a token
    float *            sg;      // scratch [ncols]
    // routed part: moe (already summed) or experts [n_embd, n_used, ncols] with weights [n_used, ncols]
    const float *      moe;
    int                stride_moe;
    const float *      experts;
    const float *      weights;
    int                n_used;
    float *            dst;     // [n_embd, ncols], stride_dst floats per token
    int                stride_dst;
};

// serial_h: every block quantizes all of h for itself after the barrier (the previous form, for A/B). Otherwise the
// last of the units of each group of 32 h rows quantizes that group once into a.hq, and phase 2 reads it: the
// per-block quantize was redundant work of ~1.3 us (4 columns) plus ~1.1 us of cold instruction fetch (measured).
template <int ncols, bool serial_h>
static __global__ void __launch_bounds__(SHX_NT) shexp_fused_q8_0(const shexp_args a, unsigned int * bar,
        unsigned int * ft, const int ft_skip) {
    // timing slots: 0 start, 1-2 barrier arrival and release, 3 h quantized, 7 end
    unsigned int * rec = ft_record(ft, 1, ft_skip, ncols, a.experts != nullptr);
    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;
    constexpr int nwarps = SHX_NT / WARP_SIZE;
    const int gw     = blockIdx.x*nwarps + warp;
    const int gwarps = gridDim.x*nwarps;
    const int part   = lane % 4; // two of the eight ints of a Q8_0 block

    // phase 1: h rows, a block per SHX_ROWS rows of W_gate and W_up (SHX_SPLIT warps a row), one more block for the gate scalar
    __shared__ float red_g[SHX_ROWS][SHX_SPLIT][ncols];
    __shared__ float red_u[SHX_ROWS][SHX_SPLIT][ncols];
    const int nb_gu   = a.n_embd / QK8_0;
    const int nb_part = nb_gu / SHX_SPLIT;
    const int nunits  = a.n_ff / SHX_ROWS;
    for (int unit = blockIdx.x; unit <= nunits; unit += gridDim.x) {
        if (unit == nunits) {
            float acc[ncols] = {0.0f};
            for (int e = tid; e < a.n_embd; e += SHX_NT) {
                const float w = a.w_sg[e];
#pragma unroll
                for (int t = 0; t < ncols; ++t) {
                    acc[t] += w * a.x[t*a.stride_x + e];
                }
            }
#pragma unroll
            for (int t = 0; t < ncols; ++t) {
                acc[t] = warp_reduce_sum(acc[t]);
                if (lane == 0) {
                    red_u[warp / SHX_SPLIT][warp % SHX_SPLIT][t] = acc[t];
                }
            }
            __syncthreads();
            if (tid < ncols) {
                float sum = 0.0f;
                for (int w = 0; w < nwarps; ++w) {
                    sum += red_u[w / SHX_SPLIT][w % SHX_SPLIT][tid];
                }
                a.sg[tid] = sum;
            }
            __syncthreads();
            continue;
        }
        const int r  = unit*SHX_ROWS + warp / SHX_SPLIT;
        const int sp = warp % SHX_SPLIT;
        const block_q8_0 * xg = (const block_q8_0 *) (a.w_gate + r*a.stride_gu);
        const block_q8_0 * xu = (const block_q8_0 *) (a.w_up   + r*a.stride_gu);
        float g[ncols] = {0.0f};
        float u[ncols] = {0.0f};
        for (int kb = sp*nb_part + lane / 4; kb < (sp + 1)*nb_part; kb += WARP_SIZE / 4) {
            const int   g0 = get_int_b2(xg[kb].qs, 2*part + 0);
            const int   g1 = get_int_b2(xg[kb].qs, 2*part + 1);
            const int   u0 = get_int_b2(xu[kb].qs, 2*part + 0);
            const int   u1 = get_int_b2(xu[kb].qs, 2*part + 1);
            const float dg = __half2float(xg[kb].d);
            const float du = __half2float(xu[kb].d);
#pragma unroll
            for (int t = 0; t < ncols; ++t) {
                const block_q8_1 * by = a.xq + t*a.stride_q + kb;
                const int   y0 = get_int_b4(by->qs, 2*part + 0);
                const int   y1 = get_int_b4(by->qs, 2*part + 1);
                const float dy = __low2float(by->ds);
                g[t] += dg * dy * ggml_cuda_dp4a(g1, y1, ggml_cuda_dp4a(g0, y0, 0));
                u[t] += du * dy * ggml_cuda_dp4a(u1, y1, ggml_cuda_dp4a(u0, y0, 0));
            }
        }
#pragma unroll
        for (int t = 0; t < ncols; ++t) {
            g[t] = warp_reduce_sum(g[t]);
            u[t] = warp_reduce_sum(u[t]);
            if (lane == 0) {
                red_g[warp / SHX_SPLIT][sp][t] = g[t];
                red_u[warp / SHX_SPLIT][sp][t] = u[t];
            }
        }
        __syncthreads();
        if (tid < SHX_ROWS*ncols) {
            const int rr = tid / ncols;
            const int t  = tid % ncols;
            float gs = 0.0f;
            float us = 0.0f;
#pragma unroll
            for (int k = 0; k < SHX_SPLIT; ++k) {
                gs += red_g[rr][k][t];
                us += red_u[rr][k][t];
            }
            a.h[t*a.n_ff + unit*SHX_ROWS + rr] = gs / (1.0f + expf(-gs)) * us;
        }
        __syncthreads();
        if constexpr (!serial_h) {
            __shared__ bool last_s;
            unsigned int * group_count = bar + 2 + SHX_GROUP_COUNTERS;
            const int g = unit*SHX_ROWS / QK8_1;
            if (tid == 0) {
                __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
                const unsigned int n = __hip_atomic_fetch_add(group_count + g, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
                last_s = n == QK8_1/SHX_ROWS - 1;
                if (last_s) {
                    __hip_atomic_store(group_count + g, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                }
            }
            __syncthreads();
            if (last_s) {
                __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
                if (warp < ncols) {
                    const int i = g*QK8_1 + lane;
                    quantize_q8_1_warp_store(a.hq + warp*(a.n_ff/QK8_1), i,
                        __hip_atomic_load(a.h + warp*a.n_ff + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
                }
            }
            __syncthreads();
        }
    }

    hc_mix_grid_barrier(bar, rec ? rec + 1 : nullptr);

    // phase 2: every block quantizes h (n_ff values a token) for itself, then rows of W_down
    if (gw - warp >= a.n_embd) {
        ft_end(ft, rec, 1);
        return;
    }
    __shared__ block_q8_1 hq_s[serial_h ? ncols : 1][serial_h ? SHX_MAX_FF / QK8_1 : 1];
    __shared__ float      sgs[ncols];
    if constexpr (serial_h) {
#pragma unroll
        for (int t = 0; t < ncols; ++t) {
            for (int i = tid; i < a.n_ff; i += SHX_NT) {
                quantize_q8_1_warp_store(hq_s[t], i, a.h[t*a.n_ff + i]);
            }
        }
    }
    const block_q8_1 * hq    = serial_h ? &hq_s[0][0] : a.hq;
    const int          hq_ld = serial_h ? SHX_MAX_FF / QK8_1 : a.n_ff / QK8_1;
    if (tid < ncols) {
        sgs[tid] = 1.0f / (1.0f + expf(-a.sg[tid]));
    }
    __syncthreads();
    ft_mark(rec, 3);

    const int nb_down = a.n_ff / QK8_0;
    for (int e = gw; e < a.n_embd; e += gwarps) {
        const block_q8_0 * xr = (const block_q8_0 *) (a.w_down + e*a.stride_down);
        float tmp[ncols] = {0.0f};
        for (int kb = lane / 4; kb < nb_down; kb += WARP_SIZE / 4) {
            const int   v0 = get_int_b2(xr[kb].qs, 2*part + 0);
            const int   v1 = get_int_b2(xr[kb].qs, 2*part + 1);
            const float dx = __half2float(xr[kb].d);
#pragma unroll
            for (int t = 0; t < ncols; ++t) {
                const block_q8_1 * hb = hq + t*hq_ld + kb;
                const int sumi = ggml_cuda_dp4a(v1, get_int_b4(hb->qs, 2*part + 1),
                                 ggml_cuda_dp4a(v0, get_int_b4(hb->qs, 2*part + 0), 0));
                tmp[t] += dx * __low2float(hb->ds) * sumi;
            }
        }
#pragma unroll
        for (int t = 0; t < ncols; ++t) {
            tmp[t] = warp_reduce_sum(tmp[t]);
        }
        if (lane < ncols) {
            const int t = lane;
            float m;
            if (a.experts != nullptr) {
                // the order of moe_weighted_reduction
                const int64_t row0 = (int64_t) t*a.n_used;
                m = a.experts[row0*a.n_embd + e] * a.weights[row0];
                for (int k = 1; k < a.n_used; ++k) {
                    m += a.experts[(row0 + k)*a.n_embd + e] * a.weights[row0 + k];
                }
            } else {
                m = a.moe[t*a.stride_moe + e];
            }
            float d = tmp[0];
#pragma unroll
            for (int j = 1; j < ncols; ++j) {
                d = t == j ? tmp[j] : d;
            }
            a.dst[t*a.stride_dst + e] = m + d * sgs[t];
        }
    }
    __syncthreads();
    ft_end(ft, rec, 1);
}

bool ggml_cuda_shexp_supported(int n_embd, int n_ff) {
    return n_embd % (QK8_0*SHX_SPLIT) == 0 && n_ff % QK8_1 == 0 && n_ff <= SHX_MAX_FF;
}

bool ggml_cuda_shexp_fused_q8_0(ggml_backend_cuda_context & ctx, const ggml_cuda_shexp_host & p) {
    cudaStream_t stream = ctx.stream();
    const int ncols = p.ncols;
    if (ncols < 1 || ncols > SHX_MAX_COLS || !ggml_cuda_shexp_supported(p.n_embd, p.n_ff) ||
            !ggml_cuda_hc_mix_barrier_ready(ctx, stream)) {
        return false;
    }
    if (ctx.shexp_max_blocks == 0) {
        int per_sm = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, shexp_fused_q8_0<SHX_MAX_COLS, true>, SHX_NT, 0));
        const int n = per_sm * ggml_cuda_info().devices[ctx.device].nsm;
        ctx.shexp_max_blocks = n > 0 ? n : -1;
    }
    if (ctx.shexp_max_blocks < 1) {
        return false;
    }

    const int64_t k = p.n_embd;
    const void * xq = ggml_cuda_mmvq_src1_cache_find(ctx, p.x_tensor, stream);
    ggml_cuda_pool_alloc<char> xq_alloc(ctx.pool());
    if (xq == nullptr) {
        xq_alloc.alloc(ggml_cuda_mmvq_q8_1_size(p.x_tensor));
        quantize_row_q8_1_cuda(p.x, GGML_TYPE_F32, xq_alloc.get(), k, p.stride_x, (int64_t) p.stride_x*ncols, (int64_t) p.stride_x*ncols,
                               GGML_PAD(k, MATRIX_ROW_PADDING), ncols, 1, 1, stream);
        xq = xq_alloc.get();
    }
    ggml_cuda_pool_alloc<float> scratch(ctx.pool(), (size_t) ncols*(p.n_ff + 1));
    ggml_cuda_pool_alloc<block_q8_1> hq(ctx.pool(), (size_t) ncols*(p.n_ff / QK8_1));

    shexp_args a{};
    a.xq          = (const block_q8_1 *) xq;
    a.stride_q    = (int) (GGML_PAD(k, MATRIX_ROW_PADDING) / QK8_1);
    a.x           = p.x;
    a.stride_x    = p.stride_x;
    a.w_gate      = p.w_gate;
    a.w_up        = p.w_up;
    a.stride_gu   = p.stride_gu;
    a.w_sg        = p.w_sg;
    a.w_down      = p.w_down;
    a.stride_down = p.stride_down;
    a.n_embd      = p.n_embd;
    a.n_ff        = p.n_ff;
    a.h           = scratch.get();
    a.sg          = scratch.get() + (size_t) ncols*p.n_ff;
    a.hq          = hq.get();
    a.moe         = p.moe;
    a.stride_moe  = p.stride_moe;
    a.experts     = p.experts;
    a.weights     = p.weights;
    a.n_used      = p.n_used;
    a.dst         = p.dst;
    a.stride_dst  = p.stride_dst;

    int ft_skip = 0;
    unsigned int * ft = ggml_cuda_fused_timing(ctx, ft_skip);
    const int nwarps  = SHX_NT / WARP_SIZE;
    const int nblocks = std::min(ctx.shexp_max_blocks, std::max(p.n_ff / SHX_ROWS + 1, (p.n_embd + nwarps - 1) / nwarps));
    static const bool serial_h = getenv("GGML_CUDA_SHEXP_SERIAL_H") != nullptr;
    auto launch = [&](auto kernel) {
        kernel<<<nblocks, SHX_NT, 0, stream>>>(a, ctx.hc_mix_barrier, ft, ft_skip);
    };
    switch (ncols) {
        case 1: serial_h ? launch(shexp_fused_q8_0<1, true>) : launch(shexp_fused_q8_0<1, false>); break;
        case 2: serial_h ? launch(shexp_fused_q8_0<2, true>) : launch(shexp_fused_q8_0<2, false>); break;
        case 3: serial_h ? launch(shexp_fused_q8_0<3, true>) : launch(shexp_fused_q8_0<3, false>); break;
        case 4: serial_h ? launch(shexp_fused_q8_0<4, true>) : launch(shexp_fused_q8_0<4, false>); break;
        default: return false;
    }
    return true;
}

#else

bool ggml_cuda_shexp_supported(int, int) {
    return false;
}

bool ggml_cuda_shexp_fused_q8_0(ggml_backend_cuda_context &, const ggml_cuda_shexp_host &) {
    return false;
}

#endif // GGML_USE_HIP
