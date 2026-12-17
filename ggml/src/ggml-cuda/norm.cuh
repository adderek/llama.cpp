#include "common.cuh"

void ggml_cuda_op_norm(ggml_backend_cuda_context & ctx,
                       ggml_tensor *               dst,
                       ggml_tensor *               mul = nullptr,
                       ggml_tensor *               add = nullptr);

void ggml_cuda_op_group_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rms_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rms_norm_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mul_tensor);

// fork: as ggml_cuda_op_rms_norm_fused, and also puts the output quantized to q8_1 into the MMVQ
// src1 cache. Returns false, having done nothing, when it cannot.
// With add, the ADD that produces the norm's input is computed in the same kernel (and still written out).
bool ggml_cuda_op_rms_norm_fused_q8_1(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mul_tensor,
                                      const ggml_tensor * add = nullptr);

void ggml_cuda_op_rms_norm_scale_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * scale_tensor);

void ggml_cuda_op_rms_norm_fused_add(ggml_backend_cuda_context & ctx,
                                     ggml_tensor *               dst,
                                     ggml_tensor *               mul_tensor,
                                     ggml_tensor *               add_tensor);

void ggml_cuda_op_rms_norm_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_l2_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// [MUL by w ->] L2_NORM -> SCALE [-> MUL by f], w broadcasts over the rows, f is one value per channel/sample
void ggml_cuda_op_l2_clip(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * w, const ggml_tensor * l2_norm,
        const ggml_tensor * scale, const ggml_tensor * f, ggml_tensor * dst);

// fork: rms_norm(x)*w * sigmoid(z), rows of 128 (the GDN output gate); with reader set (the src1 of the mat-vec that
// reads dst) also writes the q8_1 rows into the MMVQ src1 cache. Returns false (nothing launched) for other shapes.
bool ggml_cuda_op_rms_norm_mul_sigmoid_gate(ggml_backend_cuda_context & ctx, const ggml_tensor * rms_norm,
                                            const ggml_tensor * w, const ggml_tensor * z, ggml_tensor * dst,
                                            const ggml_tensor * reader);

// fork: Qwen4 indexer key pooling GET_ROWS(f16) CONT ADD.. SCALE RMS_NORM MUL(w), rows of 128, in one kernel.
// Returns false (nothing launched) for other shapes or types.
bool ggml_cuda_op_indexer_pool_norm(ggml_backend_cuda_context & ctx, const ggml_tensor * get_rows, int kpool,
                                    const ggml_tensor * scale_node, const ggml_tensor * rms_norm, const ggml_tensor * w,
                                    ggml_tensor * dst);
