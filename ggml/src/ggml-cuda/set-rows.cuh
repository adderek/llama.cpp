#pragma once

#include "common.cuh"

#define CUDA_SET_ROWS_BLOCK_SIZE 256

void ggml_cuda_op_set_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// fork: FILL(c) CONCAT(x, fill, dim 0) SET_ROWS into an f16 cache in one kernel. Returns false (nothing launched)
// when the shapes or types do not fit.
bool ggml_cuda_op_concat_fill_set_rows(ggml_backend_cuda_context & ctx, const ggml_tensor * fill, const ggml_tensor * concat,
                                       ggml_tensor * set_rows);
