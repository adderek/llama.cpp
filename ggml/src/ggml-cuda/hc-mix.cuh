#pragma once

#include "common.cuh"

// fork: qwen4exp's hyper-connection mix (W_di mat-vec, scale, silu, W_up mat-vec, gated stream mean)
// for up to 4 tokens in one kernel, see hc-mix.cu. False: not handled, run the nodes as usual.
bool ggml_cuda_hc_mix_supported(int n_embd, int hc, int64_t k_di, int64_t nrows_di, int64_t n_lo);

bool ggml_cuda_hc_mix_q8_0(ggml_backend_cuda_context & ctx,
        const ggml_tensor * w_di, const ggml_tensor * xn_src1, ggml_tensor * lo_inject, float scale_lo,
        const ggml_tensor * w_up, const float * xn, int n_embd,
        ggml_tensor * mixed, block_q8_1 * mixed_q, float scale_mix);
