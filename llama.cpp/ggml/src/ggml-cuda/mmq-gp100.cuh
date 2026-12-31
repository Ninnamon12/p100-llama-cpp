#pragma once

#include "common.cuh"

// GP100 (sm_60) fp16 HFMA2 tiled GEMM for MoE MUL_MAT_ID prefill (replaces dp4a-emulated MMQ).
// Supports MXFP4, Q8_0, and Q4_0 with optional gate/up/bias/GLU (SWIGLU, GEGLU, SWIGLU_OAI)
// and standalone ADD_ID bias fusion.
bool ggml_cuda_gp100_mmq_supported(int cc, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
                                   const ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion = nullptr);

void ggml_cuda_gp100_mmq(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
                         ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion = nullptr);
