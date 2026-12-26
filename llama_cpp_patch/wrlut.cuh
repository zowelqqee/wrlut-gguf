#pragma once

#include "common.cuh"

static inline bool ggml_is_wrlut_type(enum ggml_type t) {
    return t == GGML_TYPE_WRLUT2 || t == GGML_TYPE_WRLUT3 || t == GGML_TYPE_WRLUT4;
}

void ggml_cuda_op_mul_mat_wrlut(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0,
    const ggml_tensor * src1,
    ggml_tensor * dst);

void ggml_cuda_op_mul_mat_wrlut_fused_swiglu(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * gate_w,
    const ggml_tensor * up_w,
    const ggml_tensor * x,
    ggml_tensor * dst);

void ggml_cuda_op_mul_mat_id_wrlut(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0,
    const ggml_tensor * src1,
    const ggml_tensor * ids,
    ggml_tensor * dst);

// gate + up + GLU of a MoE FFN in one operation
bool ggml_cuda_wrlut_moe_glu_fusable(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu);

void ggml_cuda_op_mul_mat_id_wrlut_fused_glu(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * up,
    const ggml_tensor * gate,
    ggml_tensor * glu);
