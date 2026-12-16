#pragma once

#include "common.cuh"

// fork: qwen4exp's shared expert (Q8_0 gate/up/down, f32 sigmoid gate) and the weighted sum of the routed experts
// before it, for up to 4 tokens in one kernel, see shexp-fused.cu. False: not handled, run the nodes as usual.
struct ggml_cuda_shexp_host {
    int                 ncols;
    int                 n_embd;
    int                 n_ff;
    const ggml_tensor * x_tensor;    // the FFN input, for its q8_1 rows in the mmvq src1 cache
    const float *       x;
    int                 stride_x;
    const char *        w_gate;
    const char *        w_up;
    int64_t             stride_gu;
    const float *       w_sg;
    const char *        w_down;
    int64_t             stride_down;
    const float *       moe;         // the routed experts' sum, or nullptr: experts and weights
    int                 stride_moe;
    const float *       experts;
    const float *       weights;
    int                 n_used;
    float *             dst;
    int                 stride_dst;
};

bool ggml_cuda_shexp_supported(int n_embd, int n_ff);
bool ggml_cuda_shexp_fused_q8_0(ggml_backend_cuda_context & ctx, const ggml_cuda_shexp_host & p);
