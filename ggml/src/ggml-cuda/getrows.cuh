#include "common.cuh"

#define CUDA_GET_ROWS_BLOCK_SIZE 256
#define CUDA_GET_ROWS_BACK_BLOCK_SIZE 256
#define GGML_CUDA_GET_ROWS_MULTI_MAX 4

void get_rows_cuda(
        const void * src0_d, ggml_type src0_type, const int32_t * src1_d, void * dst_d, ggml_type dst_type,
        int64_t ne00, size_t nb01, size_t nb02, size_t nb03,
        int64_t ne10, int64_t ne11, int64_t ne12, size_t nb10, size_t nb11, size_t nb12,
        size_t nb1, size_t nb2, size_t nb3,
        cudaStream_t stream);

void ggml_cuda_op_get_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_get_rows_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// fork: n (2..GGML_CUDA_GET_ROWS_MULTI_MAX) f32 GET_ROWS nodes with the same 1-D i32 indices, 2-D sources, in one
// launch. Returns false (nothing launched) if a node does not fit.
bool ggml_cuda_get_rows_multi_f32(ggml_backend_cuda_context & ctx, ggml_tensor * const * dsts, int n);
