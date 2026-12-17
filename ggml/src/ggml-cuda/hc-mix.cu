// fork: the hyper-connection mix of qwen4exp for up to 4 tokens in one kernel.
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
static constexpr int HC_MIX_MAX_COLS = 4;
static constexpr int HC_MIX_MAX_GROUPS = 1024; // n_embd / 32
static constexpr int HC_MIX_LO_COUNTERS = 768;  // offset of the lo group counters among the group counters
static constexpr int HC_MIX_PF_EMBD = 2048;
static constexpr int HC_MIX_DEFERRED_RPB = 2;  // W_di rows a block in phase B of the deferred norm form; divides n_lo and 32
static constexpr int HC_MIX_BAR_A   = 2 + HC_MIX_MAX_GROUPS + HC_MIX_MAX_COLS*HC_MIX_HC*HC_MIX_MAX_GROUPS; // A blocks done

// ncols tokens: xq has one q8_1 row of stride_q blocks per token; lo_inject, xn and mixed are contiguous per token
// optional first part: the residual update before the mix (DSV4_HC_POST, gated, no comb) and the grouped
// RMS norm of the new residual, writing xn and its q8_1 rows (xq) instead of reading them
struct hc_mix_post_args {
    const float * x;          // block output [n_embd, ncols]
    const float * residual;   // [n_embd, hc, ncols]
    const float * inject;     // raw scatter weights, hc per token, stride_inject floats apart
    int           stride_inject;
    float         gate_out;   // weight = gate_out * sigmoid(inject)
    float *       res_out;    // new residual [n_embd, hc, ncols]
    const float * w_norm;     // [n_embd*hc]
    float *       xn_out;     // [n_embd, hc, ncols]
    block_q8_1 *  xq_out;     // q8_1 rows of xn_out, stride_q blocks per token
    float         eps;
};

// serial_silu: every block quantizes silu(lo) for itself after the barrier (the previous form, for A/B). Otherwise
// the last block of each group of 32 lo rows quantizes silu of that group once into loq_g, and phase C reads it.
// deferred (with post, n_embd 2048, k_di = 32*HC_MIX_NT): phase A quantizes x*gamma without the norm scale
// s; q8_1 blocks do not depend on the scale of their 32 values, so phase B multiplies each stream's dot by s and
// phase C computes xn. One grid barrier and the norm pass fewer; the rounding changes a little.
template <int ncols, bool with_post, bool serial_silu, bool deferred = false>
static __global__ void __launch_bounds__(HC_MIX_NT) hc_mix_q8_0(
        const hc_mix_post_args post,
        const char * __restrict__ w_di, const int64_t stride_di, const int nrows_di, const int k_di,
        const block_q8_1 * __restrict__ xq, const int stride_q,
        float * __restrict__ lo_inject, const int stride_lo, const float scale_lo,
        const char * __restrict__ w_up, const int64_t stride_up, const int n_lo,
        const float * __restrict__ xn, const int n_embd,
        float * __restrict__ mixed, block_q8_1 * __restrict__ mixed_q, const float scale_mix,
        block_q8_1 * __restrict__ loq_g,
        unsigned int * bar, unsigned int * ft, const int ft_skip) {
    // timing slots: 0 start, 1-2 / 3-4 / 5-6 arrival and release of barriers 1/2/3, 8 silu(lo) quantized, 7 end
    static_assert(!deferred || (with_post && !serial_silu), "deferred needs post and the grouped silu");
    unsigned int * rec = ft_record(ft, 0, ft_skip, ncols, with_post | (deferred ? 4 : 0));
    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;
    constexpr int nwarps = HC_MIX_NT / WARP_SIZE;

    __shared__ float      red[ncols][nwarps];
    __shared__ block_q8_1 loq[serial_silu ? ncols : 1][serial_silu ? HC_MIX_MAX_NLO / QK8_1 : 1];
    __shared__ float      gate_s[ncols][HC_MIX_HC * 8];

    float * norm_s = (float *) (bar + HC_MIX_BAR_A + 2); // deferred: s per token and stream, written by block 0 in B
    float s_w[ncols];                                    // deferred: s of this warp's stream per token
    if constexpr (deferred) {
        // phase A: one warp per 32 values of one stream of one token
        float * partial = (float *) (bar + 2 + HC_MIX_MAX_GROUPS);
        const int upt   = HC_MIX_HC * n_embd / QK8_1;
        const int u     = blockIdx.x*nwarps + warp;
        const bool has_a = u < ncols*upt;
        const int t  = u / upt;
        const int c  = (u % upt) / (n_embd / QK8_1);
        const int e  = (u % (n_embd / QK8_1))*QK8_1 + lane;
        const int ir = (t*HC_MIX_HC + c)*n_embd + e;
        float a_inj = 0.0f, a_x = 0.0f, a_res = 0.0f, a_w = 0.0f;
        if (has_a) {
            a_inj = post.inject[t*post.stride_inject + c];
            a_x   = post.x[t*n_embd + e];
            a_res = post.residual[ir];
            a_w   = post.w_norm[c*n_embd + e];
            const float p = post.gate_out * (1.0f / (1.0f + expf(-a_inj)));
            const float r = a_x * p + a_res;
            post.res_out[ir] = r;
            const float sq = warp_reduce_sum(r * r);
            if (lane == 0) {
                partial[u] = sq;
            }
            // xn_out is written in phase C: it may share memory with x, which other blocks still read here
            const float v = r * a_w;
            quantize_q8_1_warp_store(post.xq_out + t*stride_q, c*n_embd + e, v);
        }
        hc_mix_grid_barrier(bar, rec ? rec + 1 : nullptr);
        // loaded before the activations, reduced after the dot (loads complete in order); a warp's 32 Q8_0 blocks are in one stream
        constexpr int npl = HC_MIX_PF_EMBD / QK8_1 / WARP_SIZE;
        const int cw = warp*WARP_SIZE*QK8_0 / HC_MIX_PF_EMBD;
        float pv[ncols][npl];
#pragma unroll
        for (int t = 0; t < ncols; ++t) {
            const float * ps = partial + (t*HC_MIX_HC + cw)*(HC_MIX_PF_EMBD / QK8_1);
#pragma unroll
            for (int k = 0; k < npl; ++k) {
                pv[t][k] = __hip_atomic_load(ps + k*WARP_SIZE + lane, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
#pragma unroll
        for (int t = 0; t < ncols; ++t) {
            float sq = 0.0f;
#pragma unroll
            for (int k = 0; k < npl; ++k) {
                sq += pv[t][k];
            }
            s_w[t] = sq;
        }
    } else if constexpr (with_post) {
        // phase A: one warp per 32 values of one stream of one token, the same warp before and after the barrier
        float * partial = (float *) (bar + 2 + HC_MIX_MAX_GROUPS); // sum of squares per 32 values
        const int upt   = HC_MIX_HC * n_embd / QK8_1;               // units per token
        const int u     = blockIdx.x*nwarps + warp;
        float r = 0.0f;
        if (u < ncols*upt) {
            const int t  = u / upt;
            const int c  = (u % upt) / (n_embd / QK8_1);
            const int e  = (u % (n_embd / QK8_1))*QK8_1 + lane;
            const int ir = (t*HC_MIX_HC + c)*n_embd + e;
            const float p = post.gate_out * (1.0f / (1.0f + expf(-post.inject[t*post.stride_inject + c])));
            r = post.x[t*n_embd + e] * p + post.residual[ir];
            post.res_out[ir] = r;
            const float sq = warp_reduce_sum(r * r);
            if (lane == 0) {
                partial[u] = sq;
            }
        }
        hc_mix_grid_barrier(bar, rec ? rec + 1 : nullptr);
        if (u < ncols*upt) {
            const int t  = u / upt;
            const int c  = (u % upt) / (n_embd / QK8_1);
            const int e  = (u % (n_embd / QK8_1))*QK8_1 + lane;
            const int ir = (t*HC_MIX_HC + c)*n_embd + e;
            const float * ps = partial + (t*HC_MIX_HC + c)*(n_embd / QK8_1);
            float sq = 0.0f;
            for (int k = lane; k < n_embd / QK8_1; k += WARP_SIZE) {
                sq += __hip_atomic_load(ps + k, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
            sq = warp_reduce_sum(sq);
            const float scale = rsqrtf(sq / n_embd + post.eps);
            const float v = scale * r * post.w_norm[c*n_embd + e];
            post.xn_out[ir] = v;
            quantize_q8_1_warp_store(post.xq_out + t*stride_q, c*n_embd + e, v);
        }
        hc_mix_grid_barrier(bar, rec ? rec + 3 : nullptr);
    }

    if constexpr (deferred) {
        // phase B: rpb rows a block, one Q8_0 block per thread, row and token; the dot of each stream scaled by its s.
        // The q8_1 activations are read once for the rpb rows (4 columns: 13.6 -> 13.4 us with 2 rows, 14.0 with 4)
        constexpr int rpb = HC_MIX_DEFERRED_RPB;
        __shared__ float red_d[rpb][ncols][nwarps];
        const int r0 = blockIdx.x*rpb;
        if (r0 < nrows_di) {
            int   v[rpb][QK8_0/4];
            float dx[rpb];
#pragma unroll
            for (int q = 0; q < rpb; ++q) {
                const block_q8_0 * bx = (const block_q8_0 *) (w_di + min(r0 + q, nrows_di - 1)*stride_di) + tid;
#pragma unroll
                for (int j = 0; j < QK8_0/4; ++j) {
                    v[q][j] = get_int_b2(bx->qs, j);
                }
                dx[q] = __half2float(bx->d);
            }
            float tmp[rpb][ncols];
#pragma unroll
            for (int t = 0; t < ncols; ++t) {
                const block_q8_1 * by = xq + t*stride_q + tid;
                int yv[QK8_0/4];
#pragma unroll
                for (int j = 0; j < QK8_0/4; ++j) {
                    yv[j] = get_int_b4(by->qs, j);
                }
                const float yd = __low2float(by->ds);
#pragma unroll
                for (int q = 0; q < rpb; ++q) {
                    int sumi = 0;
#pragma unroll
                    for (int j = 0; j < QK8_0/4; ++j) {
                        sumi = ggml_cuda_dp4a(v[q][j], yv[j], sumi);
                    }
                    tmp[q][t] = dx[q] * yd * sumi;
                }
            }
#pragma unroll
            for (int t = 0; t < ncols; ++t) {
                s_w[t] = rsqrtf(warp_reduce_sum(s_w[t]) / n_embd + post.eps);
            }
            if (blockIdx.x == 0 && lane == 0 && warp % (HC_MIX_PF_EMBD / QK8_0 / WARP_SIZE) == 0) {
                const int c = warp*WARP_SIZE*QK8_0 / HC_MIX_PF_EMBD;
#pragma unroll
                for (int t = 0; t < ncols; ++t) {
                    norm_s[t*HC_MIX_HC + c] = s_w[t];
                }
            }
#pragma unroll
            for (int q = 0; q < rpb; ++q) {
#pragma unroll
                for (int t = 0; t < ncols; ++t) {
                    const float x = warp_reduce_sum(tmp[q][t] * s_w[t]);
                    if (lane == 0) {
                        red_d[q][t][warp] = x;
                    }
                }
            }
            __syncthreads();
            if (tid < rpb*ncols) {
                const int q = tid / ncols;
                const int t = tid % ncols;
                if (r0 + q < nrows_di) {
                    float sum = 0.0f;
#pragma unroll
                    for (int w = 0; w < nwarps; ++w) {
                        sum += red_d[q][t][w];
                    }
                    lo_inject[t*stride_lo + r0 + q] = scale_lo * sum;
                }
            }
            __syncthreads();
            if (r0 < n_lo) {
                // n_lo % rpb == 0: all rows of the block are lo rows of one group
                __shared__ bool last_lo;
                unsigned int * lo_count = bar + 2 + HC_MIX_LO_COUNTERS;
                const int g = r0 / QK8_1;
                if (tid == 0) {
                    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
                    const unsigned int n = __hip_atomic_fetch_add(lo_count + g, (unsigned int) rpb, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
                    last_lo = n == QK8_1 - rpb;
                    if (last_lo) {
                        __hip_atomic_store(lo_count + g, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    }
                }
                __syncthreads();
                if (last_lo) {
                    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
                    if (warp < ncols) {
                        const int i = g*QK8_1 + lane;
                        const float v = __hip_atomic_load(lo_inject + warp*stride_lo + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                        quantize_q8_1_warp_store(loq_g + warp*(n_lo/QK8_1), i, v / (1.0f + expf(-v)));
                    }
                }
            }
        }
    }

    // phase B: lo_inject = s_lo * W_di . xn, one block per row, one Q8_0 block per thread and token
    const int nb_di = k_di / QK8_0;
    for (int r = blockIdx.x; r < (deferred ? 0 : nrows_di); r += gridDim.x) {
        const block_q8_0 * xr = (const block_q8_0 *) (w_di + r*stride_di);
        float tmp[ncols] = {0.0f};
        for (int b = tid; b < nb_di; b += HC_MIX_NT) {
            const block_q8_0 * bx = xr + b;
            int v[QK8_0/4];
#pragma unroll
            for (int j = 0; j < QK8_0/4; ++j) {
                v[j] = get_int_b2(bx->qs, j);
            }
            const float dx = __half2float(bx->d);
#pragma unroll
            for (int t = 0; t < ncols; ++t) {
                const block_q8_1 * by = xq + t*stride_q + b;
                int sumi = 0;
#pragma unroll
                for (int j = 0; j < QK8_0/4; ++j) {
                    sumi = ggml_cuda_dp4a(v[j], get_int_b4(by->qs, j), sumi);
                }
                tmp[t] += dx * __low2float(by->ds) * sumi;
            }
        }
#pragma unroll
        for (int t = 0; t < ncols; ++t) {
            tmp[t] = warp_reduce_sum(tmp[t]);
            if (lane == 0) {
                red[t][warp] = tmp[t];
            }
        }
        __syncthreads();
        if (tid < ncols) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < nwarps; ++w) {
                sum += red[tid][w];
            }
            lo_inject[tid*stride_lo + r] = scale_lo * sum;
        }
        __syncthreads();
        if constexpr (!serial_silu) {
            if (r < n_lo) {
                __shared__ bool last_lo;
                unsigned int * lo_count = bar + 2 + HC_MIX_LO_COUNTERS;
                const int g = r / QK8_1;
                if (tid == 0) {
                    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
                    const unsigned int n = __hip_atomic_fetch_add(lo_count + g, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
                    last_lo = n == QK8_1 - 1;
                    if (last_lo) {
                        __hip_atomic_store(lo_count + g, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    }
                }
                __syncthreads();
                if (last_lo) {
                    // silu(lo) as q8_1, the same arithmetic as the silu q8_1 producer
                    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
                    if (warp < ncols) {
                        const int i = g*QK8_1 + lane;
                        const float v = __hip_atomic_load(lo_inject + warp*stride_lo + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                        quantize_q8_1_warp_store(loq_g + warp*(n_lo/QK8_1), i, v / (1.0f + expf(-v)));
                    }
                }
                __syncthreads();
            }
        }
    }

    hc_mix_grid_barrier(bar, rec ? rec + 5 : nullptr);

    // phase C: units of 8 embedding columns, 4 units make the 32 columns of one q8_1 block of mixed
    constexpr int ue = 8;
    const int nunits = n_embd / ue;
    if ((int) blockIdx.x >= nunits) {
        ft_end(ft, rec, 0);
        return;
    }

    if constexpr (serial_silu) {
        // silu(lo) as q8_1, the same arithmetic as the silu q8_1 producer
#pragma unroll
        for (int t = 0; t < ncols; ++t) {
            for (int i = tid; i < n_lo; i += HC_MIX_NT) {
                const float v = lo_inject[t*stride_lo + i];
                quantize_q8_1_warp_store(loq[t], i, v / (1.0f + expf(-v)));
            }
        }
    }
    __syncthreads();
    ft_mark(rec, 8);

    __shared__ bool last_s;
    unsigned int * group_count = bar + 2;
    const int nb_up = n_lo / QK8_0;
    const int part  = lane % 4; // two of the eight ints of a block
    for (int u = blockIdx.x; u < nunits; u += gridDim.x) {
        const int e0 = u * ue;
        for (int j = warp; j < HC_MIX_HC * ue; j += nwarps) {
            const int c = j / ue;
            const int e = e0 + j % ue;
            const block_q8_0 * xr = (const block_q8_0 *) (w_up + (int64_t) (c*n_embd + e)*stride_up);
            float tmp[ncols] = {0.0f};
            for (int kb = lane / 4; kb < nb_up; kb += WARP_SIZE / 4) {
                const block_q8_0 * bx = xr + kb;
                const int   v0 = get_int_b2(bx->qs, 2*part + 0);
                const int   v1 = get_int_b2(bx->qs, 2*part + 1);
                const float dx = __half2float(bx->d);
#pragma unroll
                for (int t = 0; t < ncols; ++t) {
                    const block_q8_1 * lb = serial_silu ? &loq[t][kb] : loq_g + t*(n_lo/QK8_1) + kb;
                    int sumi = ggml_cuda_dp4a(v0, get_int_b4(lb->qs, 2*part + 0), 0);
                    sumi     = ggml_cuda_dp4a(v1, get_int_b4(lb->qs, 2*part + 1), sumi);
                    tmp[t] += dx * __low2float(lb->ds) * sumi;
                }
            }
#pragma unroll
            for (int t = 0; t < ncols; ++t) {
                tmp[t] = warp_reduce_sum(tmp[t]);
                if (lane == 0) {
                    gate_s[t][j] = tmp[t];
                }
            }
        }
        __syncthreads();
        if (tid < ncols * ue) {
            const int t = tid / ue;
            const int k = tid % ue;
            const int e = e0 + k;
            float sum = 0.0f;
#pragma unroll
            for (int c = 0; c < HC_MIX_HC; ++c) {
                float xv;
                if constexpr (deferred) {
                    // the arithmetic of the norm pass of the other form
                    const int ir = (t*HC_MIX_HC + c)*n_embd + e;
                    xv = norm_s[t*HC_MIX_HC + c] * post.res_out[ir] * post.w_norm[c*n_embd + e];
                    post.xn_out[ir] = xv;
                } else {
                    xv = xn[(t*HC_MIX_HC + c)*n_embd + e];
                }
                const float wv = 1.0f / (1.0f + expf(-gate_s[t][c*ue + k]));
                sum += xv * wv;
            }
            mixed[t*n_embd + e] = scale_mix * sum;
        }
        if (mixed_q != nullptr) {
            // the last of the 4 units of a group quantizes its 32 columns
            const int g = e0 / QK8_1;
            __syncthreads();
            if (tid == 0) {
                __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
                const unsigned int n = __hip_atomic_fetch_add(group_count + g, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
                last_s = n == QK8_1/ue - 1;
                if (last_s) {
                    __hip_atomic_store(group_count + g, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                }
            }
            __syncthreads();
            if (last_s) {
                __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
                if (warp < ncols) {
                    const int i = warp*n_embd + g*QK8_1 + lane;
                    quantize_q8_1_warp_store(mixed_q, i, __hip_atomic_load(mixed + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
                }
            }
        }
        __syncthreads();
    }
    ft_end(ft, rec, 0);
}

// Variant with the weight reads overlapped with the latency-bound work, for the measured shapes (n_embd 2048, k_di
// 8192 = one Q8_0 block a thread, n_lo 256), one column. Loads complete in issue order (vmcnt): a wave that has
// weight loads in flight cannot wait for an activation load or a barrier without waiting for them too. So:
// - with post, 4 A blocks, one per stream: residual update, RMS norm from the block's own sum of squares (no grid
//   barrier; the reductions and quantize of the 8 values a thread batched), xn and its q8_1 row, then a count
// - n_w = nrows_di weight blocks of 8 compute waves and a control wave. The control wave alone waits and runs the
//   grid barrier (it never has loads in flight); the compute waves pass LDS-only block barriers. They request
//   their W_di row once the A blocks have their inputs (requested at the start it delayed the A blocks to 6.3 us),
//   then the q8_1 activations, then their 32 W_up rows, which stay in flight through the barrier.
// Measured, 1 column with post: 13.3 -> 11.9 us. At 4 columns it was slower (17.3 vs 15.6 us), so it is not used.
// Same arithmetic, in the same order, as hc_mix_q8_0: identical outputs.
static constexpr int HC_MIX_PF_NLO  = 256;
static constexpr int HC_MIX_PF_NT   = HC_MIX_NT + WARP_SIZE; // 8 compute waves and a control wave

template <int ncols, bool with_post>
static __global__ void __launch_bounds__(HC_MIX_PF_NT) hc_mix_q8_0_pf(
        const hc_mix_post_args post,
        const char * __restrict__ w_di, const int64_t stride_di, const int nrows_di,
        const block_q8_1 * __restrict__ xq, const int stride_q,
        float * __restrict__ lo_inject, const int stride_lo, const float scale_lo,
        const char * __restrict__ w_up, const int64_t stride_up,
        const float * __restrict__ xn,
        float * __restrict__ mixed, block_q8_1 * __restrict__ mixed_q, const float scale_mix,
        unsigned int * bar, unsigned int * ft, const int ft_skip) {
    // timing slots: 0 start, 1 A block done, 2 weights waited for the A blocks, 5-6 barrier arrival and release,
    // 8 silu(lo) quantized, 7 end
    unsigned int * rec = ft_record(ft, 0, ft_skip, ncols, with_post | 2);
    constexpr int n_embd = HC_MIX_PF_EMBD;
    constexpr int nwarps = HC_MIX_NT / WARP_SIZE;
    constexpr int ue     = 8;
    constexpr int nunits = n_embd / ue;
    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;
    const int part = lane % 4;
    const bool cw  = tid < HC_MIX_NT;    // compute waves
    const bool ctl = tid == HC_MIX_NT;   // the control thread: waits and barriers, no weight loads
    constexpr int n_a = with_post ? ncols*HC_MIX_HC : 0;
    unsigned int * done_a   = bar + HC_MIX_BAR_A;     // A blocks done (release/acquire)
    unsigned int * loaded_a = bar + HC_MIX_BAR_A + 1; // A blocks have their inputs: a hint, no ordering

    if constexpr (with_post) {
        if ((int) blockIdx.x < n_a) {
            // one stream of one token, 8 values a thread; the sums of squares per 32 values and their total
            // in the order of hc_mix_q8_0's phase A
            __shared__ float psum[n_embd / QK8_1];
            const int t = blockIdx.x / HC_MIX_HC;
            const int c = blockIdx.x % HC_MIX_HC;
            const float p = post.gate_out * (1.0f / (1.0f + expf(-post.inject[t*post.stride_inject + c])));
            float r[n_embd / HC_MIX_NT];
            float wn[n_embd / HC_MIX_NT];
            if (cw) {
#pragma unroll
                for (int k = 0; k < n_embd / HC_MIX_NT; ++k) {
                    const int e  = k*HC_MIX_NT + tid;
                    const int ir = (t*HC_MIX_HC + c)*n_embd + e;
                    r[k]  = post.x[t*n_embd + e] * p + post.residual[ir];
                    wn[k] = post.w_norm[c*n_embd + e];
                }
                float sq[n_embd / HC_MIX_NT];
#pragma unroll
                for (int k = 0; k < n_embd / HC_MIX_NT; ++k) {
                    post.res_out[(t*HC_MIX_HC + c)*n_embd + k*HC_MIX_NT + tid] = r[k];
                    sq[k] = warp_reduce_sum(r[k] * r[k]);
                }
#pragma unroll
                for (int k = 0; k < n_embd / HC_MIX_NT; ++k) {
                    if (lane == 0) {
                        psum[k*nwarps + warp] = sq[k];
                    }
                }
            }
            __syncthreads();
            if (ctl) {
                // x is in registers here: the count also tells that this block has read x
                __hip_atomic_fetch_add(loaded_a, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
            float v[n_embd / HC_MIX_NT];
            if (cw) {
                float sq = 0.0f;
                for (int k = lane; k < n_embd / QK8_1; k += WARP_SIZE) {
                    sq += psum[k];
                }
                sq = warp_reduce_sum(sq);
                const float scale = rsqrtf(sq / n_embd + post.eps);
                int   iq[n_embd / HC_MIX_NT];
#pragma unroll
                for (int k = 0; k < n_embd / HC_MIX_NT; ++k) {
                    v[k]  = scale * r[k] * wn[k];
                    iq[k] = c*n_embd + k*HC_MIX_NT + tid;
                }
                quantize_q8_1_warp_store_n(post.xq_out + t*stride_q, iq, v);
            }
            if (ctl) {
                // xn_out may share memory with x: write it only after all A blocks have read x
                while (__hip_atomic_load(loaded_a, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < (unsigned int) n_a) {
                    __builtin_amdgcn_s_sleep(1);
                }
            }
            __syncthreads();
            if (cw) {
#pragma unroll
                for (int k = 0; k < n_embd / HC_MIX_NT; ++k) {
                    post.xn_out[(t*HC_MIX_HC + c)*n_embd + k*HC_MIX_NT + tid] = v[k];
                }
            }
            __syncthreads();
            if (ctl) {
                __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
                __hip_atomic_fetch_add(done_a, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            }
            ft_mark(rec, 1);
            ft_end(ft, rec, 0);
            return;
        }
    }

    // weight blocks. The control wave (warp 8) and the compute waves run separate code with the same sequence of
    // block barriers: the waitcnt insertion merges paths conservatively, so a load issued on one path only would
    // make the other wait for everything (vmcnt(0)). Hence also the same loads in every compute wave (blocks
    // without a W_up unit load the last unit's rows and do not use them).
    const int  wb    = blockIdx.x - n_a;
    const int  n_w   = gridDim.x - n_a; // == nrows_di
    const bool has_c = wb < nunits;
    const int  wbc   = has_c ? wb : nunits - 1;
    constexpr int crows = HC_MIX_HC*ue / nwarps;
    __shared__ float      red[ncols][nwarps];
    __shared__ block_q8_1 loq[ncols][HC_MIX_PF_NLO / QK8_1];
    __shared__ float      gate_s[ncols][HC_MIX_HC * ue];
    __shared__ bool       last_s;
    unsigned int * group_count = bar + 2;

    if (__builtin_amdgcn_readfirstlane(warp) == nwarps) {
        if constexpr (with_post) {
            if (lane == 0) {
                // relaxed in the loops: an acquire load invalidates L0 and GL1 on every iteration
                while (__hip_atomic_load(loaded_a, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < (unsigned int) n_a) {
                    __builtin_amdgcn_s_sleep(1);
                }
            }
            hc_sync_lds(); // the compute waves request W_di
            if (lane == 0) {
                while (__hip_atomic_load(done_a, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < (unsigned int) n_a) {
                    __builtin_amdgcn_s_sleep(1);
                }
                __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
            }
            hc_sync_lds();
            hc_l0_inv();
        }
        hc_sync_lds(); // phase B sums
        hc_mix_grid_barrier_ctl(bar, n_w, lane == 0, rec ? rec + 5 : nullptr);
        if constexpr (with_post) {
            if (wb == 0 && lane == 0) {
                // every weight block has passed its wait; the next launch starts after this one ends
                __hip_atomic_store(done_a, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_store(loaded_a, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
        if (!has_c) {
            return;
        }
        hc_sync_lds(); // loq
        hc_sync_lds(); // gate_s
        if (mixed_q != nullptr) {
            // the last of the 4 units of a group quantizes its 32 columns
            hc_sync_lds();
            if (lane == 0) {
                const int g = wb*ue / QK8_1;
                __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
                const unsigned int n = __hip_atomic_fetch_add(group_count + g, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
                last_s = n == QK8_1/ue - 1;
                if (last_s) {
                    __hip_atomic_store(group_count + g, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                }
            }
            hc_sync_lds();
        }
        return;
    }

    // compute waves: W_di (one Q8_0 block of the row a thread), requested once the A blocks have their inputs:
    // requested at the start, it delayed the A blocks (their loads queue behind it) to 6.3 us
    if constexpr (with_post) {
        hc_sync_lds();
    }
    int bv[QK8_0/4];
    int bd;
    {
        const block_q8_0 * bx = (const block_q8_0 *) (w_di + wb*stride_di) + tid;
#pragma unroll
        for (int j = 0; j < QK8_0/4; ++j) {
            bv[j] = get_int_b2(bx->qs, j);
        }
        bd = *(const unsigned short *) &bx->d;
    }

    if constexpr (with_post) {
        hc_sync_lds();
        hc_l0_inv();
        ft_mark(rec, 2);
    }

    // phase B: the q8_1 activations, then W_up (rows warp + 8*i of the unit) so that waiting for the former does
    // not wait for the latter
    int yq[ncols][QK8_0/4];
    int yd[ncols];
#pragma unroll
    for (int t = 0; t < ncols; ++t) {
        const block_q8_1 * by = xq + t*stride_q + tid;
#pragma unroll
        for (int j = 0; j < QK8_0/4; ++j) {
            yq[t][j] = get_int_b4(by->qs, j);
        }
        yd[t] = *(const int *) &by->ds;
    }
    int cv0[crows];
    int cv1[crows];
    int cd[crows];
#pragma unroll
    for (int i = 0; i < crows; ++i) {
        const int j = warp + i*nwarps;
        const int c = j / ue;
        const int e = wbc*ue + j % ue;
        const block_q8_0 * bx = (const block_q8_0 *) (w_up + (int64_t) (c*n_embd + e)*stride_up) + lane / 4;
        cv0[i] = get_int_b2(bx->qs, 2*part + 0);
        cv1[i] = get_int_b2(bx->qs, 2*part + 1);
        cd[i]  = *(const unsigned short *) &bx->d;
    }
    {
        float tmp[ncols] = {0.0f};
        const float bdx = __half2float(__ushort_as_half((unsigned short) bd));
#pragma unroll
        for (int t = 0; t < ncols; ++t) {
            int sumi = 0;
#pragma unroll
            for (int j = 0; j < QK8_0/4; ++j) {
                sumi = ggml_cuda_dp4a(bv[j], yq[t][j], sumi);
            }
            tmp[t] += bdx * __low2float(*(const half2 *) &yd[t]) * sumi;
        }
#pragma unroll
        for (int t = 0; t < ncols; ++t) {
            tmp[t] = warp_reduce_sum(tmp[t]);
            if (lane == 0) {
                red[t][warp] = tmp[t];
            }
        }
        hc_sync_lds();
        if (tid < ncols) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < nwarps; ++w) {
                sum += red[tid][w];
            }
            lo_inject[tid*stride_lo + wb] = scale_lo * sum;
        }
    }

    hc_mix_grid_barrier_ctl(bar, n_w, false, nullptr);
    if (!has_c) {
        ft_end(ft, rec, 0);
        return;
    }

    // phase C: silu(lo) as q8_1, all columns loaded first (this waits for W_up too: loads complete in order)
    {
        float lv[ncols];
        int   il[ncols];
#pragma unroll
        for (int t = 0; t < ncols; ++t) {
            lv[t] = lo_inject[t*stride_lo + tid];
        }
#pragma unroll
        for (int t = 0; t < ncols; ++t) {
            lv[t] = lv[t] / (1.0f + expf(-lv[t]));
            il[t] = t*HC_MIX_PF_NLO + tid;
        }
        quantize_q8_1_warp_store_n(&loq[0][0], il, lv);
    }
    hc_sync_lds();
    ft_mark(rec, 8);
    const int kb = lane / 4;
#pragma unroll
    for (int i = 0; i < crows; ++i) {
        const int j = warp + i*nwarps;
        asm volatile("" : "+v"(cd[i])); // the conversion, and the wait for the load, here
        const float cdx = __half2float(__ushort_as_half((unsigned short) cd[i]));
        float tmp[ncols] = {0.0f};
#pragma unroll
        for (int t = 0; t < ncols; ++t) {
            int sumi = ggml_cuda_dp4a(cv0[i], get_int_b4(loq[t][kb].qs, 2*part + 0), 0);
            sumi     = ggml_cuda_dp4a(cv1[i], get_int_b4(loq[t][kb].qs, 2*part + 1), sumi);
            tmp[t] += cdx * __low2float(loq[t][kb].ds) * sumi;
        }
#pragma unroll
        for (int t = 0; t < ncols; ++t) {
            tmp[t] = warp_reduce_sum(tmp[t]);
            if (lane == 0) {
                gate_s[t][j] = tmp[t];
            }
        }
    }
    hc_sync_lds();
    const int e0 = wb*ue;
    if (tid < ncols * ue) {
        const int t = tid / ue;
        const int k = tid % ue;
        const int e = e0 + k;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC_MIX_HC; ++c) {
            const float xv = xn[(t*HC_MIX_HC + c)*n_embd + e];
            const float wv = 1.0f / (1.0f + expf(-gate_s[t][c*ue + k]));
            sum += xv * wv;
        }
        mixed[t*n_embd + e] = scale_mix * sum;
    }
    if (mixed_q != nullptr) {
        hc_stores_done();
        hc_sync_lds();
        hc_sync_lds(); // the control wave counted this unit
        if (last_s) {
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
            if (warp < ncols) {
                const int g = e0 / QK8_1;
                const int i = warp*n_embd + g*QK8_1 + lane;
                quantize_q8_1_warp_store(mixed_q, i, __hip_atomic_load(mixed + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
            }
        }
    }
    ft_end(ft, rec, 0);
}

unsigned int * ggml_cuda_fused_timing(ggml_backend_cuda_context & ctx, int & skip) {
    static const char * path = getenv("GGML_CUDA_FUSED_TIMING");
    static const int    sk   = getenv("GGML_CUDA_FUSED_TIMING_SKIP") ? atoi(getenv("GGML_CUDA_FUSED_TIMING_SKIP")) : 2000;
    skip = sk;
    return path != nullptr ? ctx.fused_timing : nullptr;
}

void ggml_cuda_fused_timing_dump(ggml_backend_cuda_context & ctx) {
    const char * path = getenv("GGML_CUDA_FUSED_TIMING");
    if (path == nullptr || ctx.fused_timing == nullptr) {
        return;
    }
    std::vector<unsigned int> h(FT_WORDS);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h.data(), ctx.fused_timing, FT_WORDS*sizeof(unsigned int), cudaMemcpyDeviceToHost));
    int rate_khz = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&rate_khz, hipDeviceAttributeWallClockRate, ctx.device));
    h[2] = (unsigned int) rate_khz;
    h[3] = FT_KINDS; h[4] = FT_NREC; h[5] = FT_REC; h[6] = FT_SLOTS;
    if (FILE * f = fopen(path, "wb")) {
        fwrite(h.data(), sizeof(unsigned int), h.size(), f);
        fclose(f);
        GGML_LOG_INFO("%s: fused kernel timing written to %s (launches %u %u)\n", __func__, path, h[0], h[1]);
    }
}

bool ggml_cuda_hc_mix_barrier_ready(ggml_backend_cuda_context & ctx, cudaStream_t stream) {
    if (ctx.hc_mix_barrier == nullptr) {
        // allocated once, outside a capture: captured graphs keep the address
        cudaStreamCaptureStatus capture_status;
        CUDA_CHECK(cudaStreamIsCapturing(stream, &capture_status));
        if (capture_status != cudaStreamCaptureStatusNone) {
            return false;
        }
        // barrier count and generation, one counter per group of 32 columns of mixed, the partial sums of squares,
        // the count of finished A blocks of hc_mix_q8_0_pf, the deferred norm scales
        const size_t n = HC_MIX_BAR_A + 2 + HC_MIX_MAX_COLS*HC_MIX_HC;
        CUDA_CHECK(cudaMalloc(&ctx.hc_mix_barrier, n*sizeof(unsigned int)));
        CUDA_CHECK(cudaMemsetAsync(ctx.hc_mix_barrier, 0, n*sizeof(unsigned int), stream));
        if (getenv("GGML_CUDA_FUSED_TIMING") != nullptr) {
            CUDA_CHECK(cudaMalloc(&ctx.fused_timing, FT_WORDS*sizeof(unsigned int)));
            CUDA_CHECK(cudaMemsetAsync(ctx.fused_timing, 0, FT_WORDS*sizeof(unsigned int), stream));
        }
    }
    return true;
}

bool ggml_cuda_hc_mix_supported(int n_embd, int hc, int64_t k_di, int64_t nrows_di, int64_t n_lo) {
    // group counters above HC_MIX_MAX_GROUPS/2 belong to shexp-fused.cu
    return hc == HC_MIX_HC && n_embd % QK8_1 == 0 && n_embd / QK8_1 <= HC_MIX_MAX_GROUPS/2 && k_di == (int64_t) hc*n_embd && k_di % QK8_0 == 0 &&
           n_lo % QK8_1 == 0 && n_lo <= HC_MIX_MAX_NLO && nrows_di == n_lo + hc;
}

bool ggml_cuda_hc_mix_q8_0(ggml_backend_cuda_context & ctx,
        const ggml_tensor * w_di, const ggml_tensor * xn_src1, ggml_tensor * lo_inject, float scale_lo,
        const ggml_tensor * w_up, const float * xn, int n_embd,
        ggml_tensor * mixed, block_q8_1 * mixed_q, float scale_mix, const ggml_cuda_hc_post_host * post_h) {
    cudaStream_t stream = ctx.stream();

    if (!ggml_cuda_hc_mix_barrier_ready(ctx, stream)) {
        return false;
    }
    if (ctx.hc_mix_max_blocks == 0) {
        // the kernel with the most LDS bounds the resident blocks of all
        int per_sm = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, hc_mix_q8_0<HC_MIX_MAX_COLS, true, true>, HC_MIX_NT, 0));
        int per_sm_d = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm_d, hc_mix_q8_0<HC_MIX_MAX_COLS, true, false, true>, HC_MIX_NT, 0));
        per_sm = std::min(per_sm, per_sm_d);
        ctx.hc_mix_max_blocks = per_sm * ggml_cuda_info().devices[ctx.device].nsm;
    }
    if (ctx.hc_mix_max_blocks < 1) {
        return false;
    }

    const int64_t k_di     = w_di->ne[0];
    const int     ncols    = (int) xn_src1->ne[1];
    if (ncols < 1 || ncols > HC_MIX_MAX_COLS) {
        return false;
    }
    const int64_t nrows_di = w_di->ne[1];
    const int64_t n_lo     = w_up->ne[0];

    hc_mix_post_args post{};
    const void * xq = nullptr;
    ggml_cuda_pool_alloc<char> xq_alloc(ctx.pool());
    if (post_h != nullptr) {
        // the norm is computed here: its q8_1 rows go where the W_di mat-vec would look for them
        void * y = ggml_cuda_mmvq_src1_cache_reserve(ctx, xn_src1, stream);
        if (y == nullptr) {
            y = xq_alloc.alloc(ggml_cuda_mmvq_q8_1_size(xn_src1));
        }
        post = { post_h->x, post_h->residual, post_h->inject, post_h->stride_inject, post_h->gate_out,
                 post_h->res_out, post_h->w_norm, post_h->xn_out, (block_q8_1 *) y, post_h->eps };
        xq = y;
    } else {
        xq = ggml_cuda_mmvq_src1_cache_find(ctx, xn_src1, stream);
        if (xq == nullptr) {
            xq_alloc.alloc(ggml_cuda_mmvq_q8_1_size(xn_src1));
            quantize_row_q8_1_cuda(xn_src1->data, xn_src1->type, xq_alloc.get(), k_di, xn_src1->nb[1] / sizeof(float),
                                   xn_src1->nb[2] / sizeof(float), xn_src1->nb[3] / sizeof(float),
                                   GGML_PAD(k_di, MATRIX_ROW_PADDING), ncols, 1, 1, stream);
            xq = xq_alloc.get();
        }
    }

    int ft_skip = 0;
    unsigned int * ft = ggml_cuda_fused_timing(ctx, ft_skip);
    const int stride_lo_pf = (int) (lo_inject->nb[1] / sizeof(float));
    const int stride_q_pf  = (int) (GGML_PAD(k_di, MATRIX_ROW_PADDING) / QK8_1);

    static const bool no_prefetch = getenv("GGML_CUDA_NO_HC_MIX_PREFETCH") != nullptr;
    static const bool serial_silu = getenv("GGML_CUDA_HC_MIX_SERIAL_SILU") != nullptr;
    static const bool no_deferred = getenv("GGML_CUDA_NO_HC_MIX_DEFERRED_NORM") != nullptr;
    // one column only: at 4 columns the 16 A blocks and the later W_up made it slower than the plain kernel
    // (17.3 vs 15.6 us measured)
    if (!no_prefetch && ncols == 1 && n_embd == HC_MIX_PF_EMBD && k_di == HC_MIX_HC*HC_MIX_PF_EMBD && n_lo == HC_MIX_PF_NLO &&
            k_di / QK8_0 == HC_MIX_NT && nrows_di >= HC_MIX_PF_EMBD / 8 && GGML_CUDA_CC_IS_RDNA3_0(ggml_cuda_info().devices[ctx.device].cc)) {
        if (ctx.hc_mix_pf_max_blocks == 0) {
            int per_sm = 0;
            CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, hc_mix_q8_0_pf<HC_MIX_MAX_COLS, true>, HC_MIX_PF_NT, 0));
            const int n = per_sm * ggml_cuda_info().devices[ctx.device].nsm;
            ctx.hc_mix_pf_max_blocks = n > 0 ? n : -1;
        }
        const int n_w = (int) nrows_di; // a weight block per W_di row, and at most one W_up unit each
        const int n_a = post_h != nullptr ? ncols*HC_MIX_HC : 0;
        if (n_w + n_a <= ctx.hc_mix_pf_max_blocks) {
            auto launch_pf = [&](auto kernel) {
                kernel<<<n_w + n_a, HC_MIX_PF_NT, 0, stream>>>(
                    post,
                    (const char *) w_di->data, w_di->nb[1], (int) nrows_di,
                    (const block_q8_1 *) xq, stride_q_pf,
                    (float *) lo_inject->data, stride_lo_pf, scale_lo,
                    (const char *) w_up->data, w_up->nb[1],
                    xn,
                    (float *) mixed->data, mixed_q, scale_mix,
                    ctx.hc_mix_barrier, ft, ft_skip);
            };
            const bool wp = post_h != nullptr;
            switch (ncols) {
                case 1: wp ? launch_pf(hc_mix_q8_0_pf<1, true>) : launch_pf(hc_mix_q8_0_pf<1, false>); break;
                case 2: wp ? launch_pf(hc_mix_q8_0_pf<2, true>) : launch_pf(hc_mix_q8_0_pf<2, false>); break;
                case 3: wp ? launch_pf(hc_mix_q8_0_pf<3, true>) : launch_pf(hc_mix_q8_0_pf<3, false>); break;
                case 4: wp ? launch_pf(hc_mix_q8_0_pf<4, true>) : launch_pf(hc_mix_q8_0_pf<4, false>); break;
                default: return false;
            }
            return true;
        }
    }

    const int nblocks  = (int) std::min<int64_t>(ctx.hc_mix_max_blocks, std::max<int64_t>(nrows_di, n_embd / 8));
    if (post_h != nullptr && (int64_t) nblocks*(HC_MIX_NT/WARP_SIZE) < (int64_t) ncols*k_di/QK8_1) {
        return false; // phase A needs one warp per 32 values
    }
    const int stride_q = (int) (GGML_PAD(k_di, MATRIX_ROW_PADDING) / QK8_1);
    const int stride_lo = (int) (lo_inject->nb[1] / sizeof(float));
    ggml_cuda_pool_alloc<block_q8_1> loq_alloc(ctx.pool(), (size_t) ncols*(n_lo/QK8_1));
    auto launch = [&](auto kernel) {
        kernel<<<nblocks, HC_MIX_NT, 0, stream>>>(
            post,
            (const char *) w_di->data, w_di->nb[1], (int) nrows_di, (int) k_di,
            (const block_q8_1 *) xq, stride_q,
            (float *) lo_inject->data, stride_lo, scale_lo,
            (const char *) w_up->data, w_up->nb[1], (int) n_lo,
            xn, n_embd,
            (float *) mixed->data, mixed_q, scale_mix,
            loq_alloc.get(), ctx.hc_mix_barrier, ft, ft_skip);
    };
    const bool wp = post_h != nullptr;
    const bool deferred = wp && !serial_silu && !no_deferred && n_embd == HC_MIX_PF_EMBD && k_di / QK8_0 == HC_MIX_NT &&
                          n_lo % HC_MIX_DEFERRED_RPB == 0 && nblocks >= nrows_di && GGML_CUDA_CC_IS_RDNA3_0(ggml_cuda_info().devices[ctx.device].cc);
#define HC_MIX_LAUNCH(nc) \
        (serial_silu ? (wp ? launch(hc_mix_q8_0<nc, true, true>)  : launch(hc_mix_q8_0<nc, false, true>)) \
                     : (deferred ? launch(hc_mix_q8_0<nc, true, false, true>) \
                     : (wp ? launch(hc_mix_q8_0<nc, true, false>) : launch(hc_mix_q8_0<nc, false, false>))))
    switch (ncols) {
        case 1: HC_MIX_LAUNCH(1); break;
        case 2: HC_MIX_LAUNCH(2); break;
        case 3: HC_MIX_LAUNCH(3); break;
        case 4: HC_MIX_LAUNCH(4); break;
        default: return false;
    }
#undef HC_MIX_LAUNCH
    return true;
}

#else

unsigned int * ggml_cuda_fused_timing(ggml_backend_cuda_context &, int &) {
    return nullptr;
}

void ggml_cuda_fused_timing_dump(ggml_backend_cuda_context &) {
}

bool ggml_cuda_hc_mix_barrier_ready(ggml_backend_cuda_context &, cudaStream_t) {
    return false;
}

bool ggml_cuda_hc_mix_supported(int, int, int64_t, int64_t, int64_t) {
    return false;
}

bool ggml_cuda_hc_mix_q8_0(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *, float,
        const ggml_tensor *, const float *, int, ggml_tensor *, block_q8_1 *, float, const ggml_cuda_hc_post_host *) {
    return false;
}

#endif // GGML_USE_HIP
