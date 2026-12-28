#!/usr/bin/env python3
import os, sys

REPO = sys.argv[1] if len(sys.argv) > 1 else os.getcwd()

def patch_file(rel, replacements):
    p = os.path.join(REPO, rel)
    with open(p, "r", encoding="utf-8") as f:
        s = f.read()
    for old, new in replacements:
        if new in s:
            print(f"Already patched chunk in {rel}, skipping")
            continue
        assert old in s, f"Target not found in {rel}:\n{old[:250]}"
        assert s.count(old) == 1, f"Target appeared {s.count(old)} times in {rel}:\n{old[:150]}"
        s = s.replace(old, new, 1)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        f.write(s)
    print(f"Patched {rel} OK")

# 1. ggml/include/ggml.h
patch_file("ggml/include/ggml.h", [(
"""        GGML_TYPE_Q1_0    = 41,
        GGML_TYPE_Q2_0    = 42,
        GGML_TYPE_F8_E4M3 = 43,
        GGML_TYPE_COUNT   = 44,
    };""",
"""        GGML_TYPE_Q1_0    = 41,
        GGML_TYPE_Q2_0    = 42,
        GGML_TYPE_F8_E4M3 = 43,
        GGML_TYPE_WRLUT2  = 44,
        GGML_TYPE_WRLUT3  = 45,
        GGML_TYPE_WRLUT4  = 46,
        GGML_TYPE_COUNT   = 47,
    };

    struct ggml_wrlut_extra {
        const struct ggml_tensor * cb;
        const struct ggml_tensor * alpha;
        const struct ggml_tensor * cid;
        int32_t M;
    };"""
)])

# 2. ggml/src/ggml.c
patch_file("ggml/src/ggml.c", [(
"""    [GGML_TYPE_F8_E4M3] = {
        .type_name                = "f8_e4m3",
        .blck_size                = 1,
        .type_size                = sizeof(ggml_fp8_e4m3_t),
        .is_quantized             = false,
        .to_float                 = (ggml_to_float_t) dequantize_row_f8_e4m3,
        .from_float_ref           = (ggml_from_float_t) quantize_row_f8_e4m3_ref,
    },""",
"""    [GGML_TYPE_F8_E4M3] = {
        .type_name                = "f8_e4m3",
        .blck_size                = 1,
        .type_size                = sizeof(ggml_fp8_e4m3_t),
        .is_quantized             = false,
        .to_float                 = (ggml_to_float_t) dequantize_row_f8_e4m3,
        .from_float_ref           = (ggml_from_float_t) quantize_row_f8_e4m3_ref,
    },
    [GGML_TYPE_WRLUT2] = {
        .type_name                = "wrlut2",
        .blck_size                = 32,
        .type_size                = 8,
        .is_quantized             = true,
    },
    [GGML_TYPE_WRLUT3] = {
        .type_name                = "wrlut3",
        .blck_size                = 32,
        .type_size                = 12,
        .is_quantized             = true,
    },
    [GGML_TYPE_WRLUT4] = {
        .type_name                = "wrlut4",
        .blck_size                = 32,
        .type_size                = 16,
        .is_quantized             = true,
    },"""
)])

# 3. ggml/src/ggml-cpu/ggml-cpu.c
cpu_wrlut_helpers = """
static inline bool ggml_cpu_is_wrlut_type(enum ggml_type t) {
    return t == GGML_TYPE_WRLUT2 || t == GGML_TYPE_WRLUT3 || t == GGML_TYPE_WRLUT4;
}

static void ggml_cpu_wrlut_matvec_slice(
        const uint32_t * codes_e,
        const ggml_fp16_t * cb_e,
        const float * alpha_e,
        const float * x,
        float * y,
        int n_in, int m_out, int M,
        int r0, int r1, float * T_buf) {
    const int G  = n_in / 4;
    const int P  = G * M;
    const int P8 = P / 8;

    for (int st = 0; st < M; ++st) {
        for (int g = 0; g < G; ++g) {
            const float x0 = x[4 * g + 0];
            const float x1 = x[4 * g + 1];
            const float x2 = x[4 * g + 2];
            const float x3 = x[4 * g + 3];
            const int p = st * G + g;
            const ggml_fp16_t * c_base = cb_e + (size_t)p * 64;
            float * t_base = T_buf + (size_t)p * 16;
            for (int k = 0; k < 16; ++k) {
                const ggml_fp16_t * c = c_base + k * 4;
                t_base[k] = GGML_CPU_FP16_TO_FP32(c[0]) * x0
                          + GGML_CPU_FP16_TO_FP32(c[1]) * x1
                          + GGML_CPU_FP16_TO_FP32(c[2]) * x2
                          + GGML_CPU_FP16_TO_FP32(c[3]) * x3;
            }
        }
    }

    for (int row = r0; row < r1; ++row) {
        float acc = 0.0f;
        for (int s = 0; s < P8; ++s) {
            const uint32_t pk = codes_e[(size_t)s * m_out + row];
            const float * Tb = T_buf + (size_t)(s * 8) * 16;
            acc += Tb[0 * 16 + ((pk      ) & 15)];
            acc += Tb[1 * 16 + ((pk >>  4) & 15)];
            acc += Tb[2 * 16 + ((pk >>  8) & 15)];
            acc += Tb[3 * 16 + ((pk >> 12) & 15)];
            acc += Tb[4 * 16 + ((pk >> 16) & 15)];
            acc += Tb[5 * 16 + ((pk >> 20) & 15)];
            acc += Tb[6 * 16 + ((pk >> 24) & 15)];
            acc += Tb[7 * 16 + ((pk >> 28) & 15)];
        }
        y[row] = acc * alpha_e[row];
    }
}

static void ggml_compute_forward_mul_mat_wrlut(
        const struct ggml_compute_params * params,
              struct ggml_tensor * dst) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    const struct ggml_wrlut_extra * meta = (const struct ggml_wrlut_extra *) src0->extra;
    GGML_ASSERT(meta != NULL && meta->cb != NULL && meta->alpha != NULL);
    GGML_ASSERT(src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);

    const int n_in  = (int) src0->ne[0];
    const int m_out = (int) src0->ne[1];
    const int M     = meta->M;
    const int P     = (n_in / 4) * M;
    const int B     = (int) src1->ne[1];

    const int ith = params->ith;
    const int nth = params->nth;
    const int dr  = (m_out + nth - 1) / nth;
    const int r0  = dr * ith;
    const int r1  = (r0 + dr < m_out) ? (r0 + dr) : m_out;
    if (r0 >= r1) return;

    float * T_buf = (float *) malloc((size_t)P * 16 * sizeof(float));
    GGML_ASSERT(T_buf != NULL);

    const uint32_t * codes = (const uint32_t *) src0->data;
    const ggml_fp16_t * cb = (const ggml_fp16_t *) meta->cb->data;
    const float * alpha    = (const float *) meta->alpha->data;

    for (int b = 0; b < B; ++b) {
        const float * x = (const float *) ((const char *) src1->data + (size_t)b * src1->nb[1]);
        float * y       = (float *) ((char *) dst->data + (size_t)b * dst->nb[1]);
        ggml_cpu_wrlut_matvec_slice(codes, cb, alpha, x, y, n_in, m_out, M, r0, r1, T_buf);
    }
    free(T_buf);
}

static void ggml_compute_forward_mul_mat_id_wrlut(
        const struct ggml_compute_params * params,
              struct ggml_tensor * dst) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    const struct ggml_tensor * ids  = dst->src[2];
    const struct ggml_wrlut_extra * meta = (const struct ggml_wrlut_extra *) src0->extra;
    GGML_ASSERT(meta != NULL && meta->cb != NULL && meta->alpha != NULL);
    GGML_ASSERT(src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32);

    const int n_in     = (int) src0->ne[0];
    const int m_out    = (int) src0->ne[1];
    const int E        = (int) src0->ne[2];
    const int ne11     = (int) src1->ne[1];
    const int n_tokens = (int) src1->ne[2];
    const int n_ids    = (int) ids->ne[0];
    const int M        = meta->M;
    const int P        = (n_in / 4) * M;
    const int P8       = P / 8;
    const int K_cb     = (int) meta->cb->ne[3];

    const int ith = params->ith;
    const int nth = params->nth;
    const int dr  = (m_out + nth - 1) / nth;
    const int r0  = dr * ith;
    const int r1  = (r0 + dr < m_out) ? (r0 + dr) : m_out;
    if (r0 >= r1) return;

    float * T_buf = (float *) malloc((size_t)P * 16 * sizeof(float));
    GGML_ASSERT(T_buf != NULL);

    const uint32_t * codes_all = (const uint32_t *) src0->data;
    const ggml_fp16_t * cb_all = (const ggml_fp16_t *) meta->cb->data;
    const float * alpha_all    = (const float *) meta->alpha->data;
    const int32_t * cid_map    = meta->cid ? (const int32_t *) meta->cid->data : NULL;

    for (int t = 0; t < n_tokens; ++t) {
        for (int s = 0; s < n_ids; ++s) {
            const int32_t e = *(const int32_t *) ((const char *) ids->data + (size_t)t * ids->nb[1] + (size_t)s * ids->nb[0]);
            GGML_ASSERT(e >= 0 && e < E);
            const int cid = cid_map ? cid_map[e] : ((K_cb == E) ? e : 0);
            const int s1_slot = (ne11 == 1) ? 0 : (s % ne11);
            const float * x = (const float *) ((const char *) src1->data + (size_t)t * src1->nb[2] + (size_t)s1_slot * src1->nb[1]);
            float * y       = (float *) ((char *) dst->data + (size_t)t * dst->nb[2] + (size_t)s * dst->nb[1]);

            const uint32_t * codes_e = codes_all + (size_t)e * P8 * m_out;
            const ggml_fp16_t * cb_e = cb_all    + (size_t)cid * P * 64;
            const float * alpha_e    = alpha_all + (size_t)e * m_out;
            ggml_cpu_wrlut_matvec_slice(codes_e, cb_e, alpha_e, x, y, n_in, m_out, M, r0, r1, T_buf);
        }
    }
    free(T_buf);
}
"""

patch_file("ggml/src/ggml-cpu/ggml-cpu.c", [
(
"""    [GGML_TYPE_F8_E4M3] = {
        .from_float               = quantize_row_f8_e4m3,
        .vec_dot                  = ggml_vec_dot_f8_e4m3_f32,
        .vec_dot_type             = GGML_TYPE_F32,
        .nrows                    = 1,
    },""",
"""    [GGML_TYPE_F8_E4M3] = {
        .from_float               = quantize_row_f8_e4m3,
        .vec_dot                  = ggml_vec_dot_f8_e4m3_f32,
        .vec_dot_type             = GGML_TYPE_F32,
        .nrows                    = 1,
    },
    [GGML_TYPE_WRLUT2] = {
        .from_float               = NULL,
        .vec_dot                  = NULL,
        .vec_dot_type             = GGML_TYPE_F32,
        .nrows                    = 1,
    },
    [GGML_TYPE_WRLUT3] = {
        .from_float               = NULL,
        .vec_dot                  = NULL,
        .vec_dot_type             = GGML_TYPE_F32,
        .nrows                    = 1,
    },
    [GGML_TYPE_WRLUT4] = {
        .from_float               = NULL,
        .vec_dot                  = NULL,
        .vec_dot_type             = GGML_TYPE_F32,
        .nrows                    = 1,
    },"""
),
(
"""void ggml_compute_forward_mul_mat(
        const struct ggml_compute_params * params,
              struct ggml_tensor * dst) {

    const struct ggml_tensor * src0 = dst->src[0];""",
cpu_wrlut_helpers + """
void ggml_compute_forward_mul_mat(
        const struct ggml_compute_params * params,
              struct ggml_tensor * dst) {

    const struct ggml_tensor * src0 = dst->src[0];
    if (ggml_cpu_is_wrlut_type(src0->type)) {
        ggml_compute_forward_mul_mat_wrlut(params, dst);
        return;
    }"""
),
(
"""static void ggml_compute_forward_mul_mat_id(
        const struct ggml_compute_params * params,
              struct ggml_tensor * dst) {

    const struct ggml_tensor * src0 = dst->src[0];""",
"""static void ggml_compute_forward_mul_mat_id(
        const struct ggml_compute_params * params,
              struct ggml_tensor * dst) {

    const struct ggml_tensor * src0 = dst->src[0];
    if (ggml_cpu_is_wrlut_type(src0->type)) {
        ggml_compute_forward_mul_mat_id_wrlut(params, dst);
        return;
    }"""
)
])

# 4. ggml/src/ggml-cuda/ggml-cuda.cu
patch_file("ggml/src/ggml-cuda/ggml-cuda.cu", [
(
"""#include "ggml-cuda/mmvq.cuh\"""",
"""#include "ggml-cuda/mmvq.cuh"
#include "ggml-cuda/wrlut.cuh\""""
),
(
"""static bool ggml_cuda_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_TENSOR_BINARY_OP_LOCALS

    if (ggml_cuda_op_mul_mat_use_fwht(dst) && ggml_cuda_op_fwht(ctx, src1, dst)) {""",
"""static bool ggml_cuda_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_TENSOR_BINARY_OP_LOCALS

    if (ggml_is_wrlut_type(src0->type)) {
        ggml_cuda_op_mul_mat_wrlut(ctx, src0, src1, dst);
        return false;
    }

    if (ggml_cuda_op_mul_mat_use_fwht(dst) && ggml_cuda_op_fwht(ctx, src1, dst)) {"""
),
(
"""static bool ggml_cuda_mul_mat_id_needs_sync(const ggml_tensor * dst, const int cc) {
    const ggml_tensor * src0 = dst->src[0];""",
"""static bool ggml_cuda_mul_mat_id_needs_sync(const ggml_tensor * dst, const int cc) {
    const ggml_tensor * src0 = dst->src[0];
    if (ggml_is_wrlut_type(src0->type)) {
        return false;
    }"""
),
(
"""static bool ggml_cuda_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];

    GGML_ASSERT(src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);""",
"""static bool ggml_cuda_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];

    GGML_ASSERT(src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);

    if (ggml_is_wrlut_type(src0->type)) {
        ggml_cuda_op_mul_mat_id_wrlut(ctx, src0, src1, ids, dst);
        return false;
    }"""
),
(
"""                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_IQ4_XS:
                    case GGML_TYPE_BF16:
                        return true;""",
"""                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_IQ4_XS:
                    case GGML_TYPE_BF16:
                    case GGML_TYPE_WRLUT2:
                    case GGML_TYPE_WRLUT3:
                    case GGML_TYPE_WRLUT4:
                        return b->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;"""
)
])

# 5. ggml/src/ggml-cuda/fusion.cu
# trees patched before the fused MoE kernel existed: drop the unconditional WR-LUT fusion opt-out first
_fusion = os.path.join(REPO, "ggml/src/ggml-cuda/fusion.cu")
with open(_fusion, "r", encoding="utf-8") as _f:
    _s = _f.read()
_v2 = """    if (ggml_is_wrlut_type(ffn_up->src[0]->type) || ggml_is_wrlut_type(ffn_gate->src[0]->type)) {
        return false;
    }
"""
if _v2 in _s:
    with open(_fusion, "w", encoding="utf-8", newline="\n") as _f:
        _f.write(_s.replace(_v2, "", 1))

patch_file("ggml/src/ggml-cuda/fusion.cu", [
(
"""#include "fusion.cuh\"""",
"""#include "fusion.cuh"
#include "wrlut.cuh\""""
),
(
"""    if (!is_mul_mat && !is_mul_mat_id) {
        return false;
    }""",
"""    if (!is_mul_mat && !is_mul_mat_id) {
        return false;
    }
    // WR-LUT: only the MoE gate + up + GLU without bias has a fused kernel
    if ((ggml_is_wrlut_type(ffn_up->src[0]->type) || ggml_is_wrlut_type(ffn_gate->src[0]->type)) &&
            (has_bias || !ggml_cuda_wrlut_moe_glu_fusable(ffn_up, ffn_gate, glu))) {
        return false;
    }"""
),
(
"""static bool ggml_cuda_should_fuse_mul_mat_q(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu) {""",
"""static bool ggml_cuda_should_fuse_mul_mat_q(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu) {
    if (ggml_is_wrlut_type(up->src[0]->type) || ggml_is_wrlut_type(gate->src[0]->type)) {
        return false;
    }"""
),
(
"""            !up->src[0]->buffer ||
            !ggml_is_quantized(up->src[0]->type)) {""",
"""            !up->src[0]->buffer || ggml_is_wrlut_type(up->src[0]->type) ||
            !ggml_is_quantized(up->src[0]->type)) {"""
),
(
"""            const ggml_tensor * ids  = op == GGML_OP_MUL_MAT_ID ? up->src[2] : nullptr;

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up, gate)) {""",
"""            const ggml_tensor * ids  = op == GGML_OP_MUL_MAT_ID ? up->src[2] : nullptr;

            if (ggml_is_wrlut_type(src0->type)) {
                ggml_cuda_op_mul_mat_id_wrlut_fused_glu(*cuda_ctx, up, gate, glu);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up, gate)) {"""
),
(
"""            if (ok && ggml_cuda_mul_mat_q_fusion_matches(up, gate, glu, cuda_ctx->device)) {""",
"""            const bool wrlut_fusion = ok && ggml_is_wrlut_type(up->src[0]->type) && ggml_cuda_should_fuse_mul_mat(up, gate, glu);
            if (wrlut_fusion || (ok && ggml_cuda_mul_mat_q_fusion_matches(up, gate, glu, cuda_ctx->device))) {"""
)
])

# 6. ggml/src/ggml-cuda/mmq.cu
patch_file("ggml/src/ggml-cuda/mmq.cu", [(
"""bool ggml_cuda_should_use_mmq(enum ggml_type type, int cc, int64_t ne11, int64_t n_experts) {""",
"""bool ggml_cuda_should_use_mmq(enum ggml_type type, int cc, int64_t ne11, int64_t n_experts) {
    if (type == GGML_TYPE_WRLUT2 || type == GGML_TYPE_WRLUT3 || type == GGML_TYPE_WRLUT4) return false;"""
)])

# 7. ggml/src/ggml-cuda/mmvq.cu
patch_file("ggml/src/ggml-cuda/mmvq.cu", [(
"""bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11) {""",
"""bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11) {
    if (type == GGML_TYPE_WRLUT2 || type == GGML_TYPE_WRLUT3 || type == GGML_TYPE_WRLUT4) return false;"""
)])

# 8. ggml/src/ggml-cuda/mmq-few.cu
patch_file("ggml/src/ggml-cuda/mmq-few.cu", [(
"""bool ggml_cuda_should_use_mmq_few(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst, const int cc) {
    const int64_t   ncols          = ids ? ids->ne[1] : src1->ne[1];""",
"""bool ggml_cuda_should_use_mmq_few(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst, const int cc) {
    if (src0->type == GGML_TYPE_WRLUT2 || src0->type == GGML_TYPE_WRLUT3 || src0->type == GGML_TYPE_WRLUT4) return false;
    const int64_t   ncols          = ids ? ids->ne[1] : src1->ne[1];"""
)])

# 9. src/llama-model.cpp
patch_file("src/llama-model.cpp", [
(
"""#include <algorithm>
#include <cassert>""",
"""#include <algorithm>
#include <deque>
#include <cassert>"""
),
(
"""    bool has_tensor_overrides;

    std::vector<float> tensor_split_owned;""",
"""    bool has_tensor_overrides;
    std::deque<ggml_wrlut_extra> wrlut_extras;

    std::vector<float> tensor_split_owned;"""
),
(
"""    ggml_tensor * t = ml.create_tensor(
        hparams, &pimpl->cpu_buft_list, pimpl->dev_input.buft_list, pimpl->dev_output.buft_list, buft_list_layer,
        tn, ne, flags);

    if (tn.suffix == nullptr || strcmp(tn.suffix, "weight") != 0 || (flags & llama_model_loader::TENSOR_NO_SCALE)) {""",
"""    ggml_tensor * t = ml.create_tensor(
        hparams, &pimpl->cpu_buft_list, pimpl->dev_input.buft_list, pimpl->dev_output.buft_list, buft_list_layer,
        tn, ne, flags);

    if (t == nullptr && (flags & llama_model_loader::TENSOR_SKIP) && tn.suffix != nullptr && strcmp(tn.suffix, "weight") == 0) {
        LLM_TN_IMPL tn_cb(tn.arch, tn.tensor, "wrlut_cb", tn.bid, tn.xid);
        LLM_TN_IMPL tn_al(tn.arch, tn.tensor, "wrlut_alpha", tn.bid, tn.xid);
        const std::string cb_name = tn_cb;
        if (const ggml_tensor * cb_meta = ml.get_tensor_meta(cb_name.c_str())) {
            ml.create_tensor(hparams, &pimpl->cpu_buft_list, pimpl->dev_input.buft_list, pimpl->dev_output.buft_list, buft_list_layer,
                tn_cb, {cb_meta->ne[0], cb_meta->ne[1], cb_meta->ne[2], cb_meta->ne[3]}, flags);
            const std::string al_name = tn_al;
            if (const ggml_tensor * al_meta = ml.get_tensor_meta(al_name.c_str())) {
                ml.create_tensor(hparams, &pimpl->cpu_buft_list, pimpl->dev_input.buft_list, pimpl->dev_output.buft_list, buft_list_layer,
                    tn_al, {al_meta->ne[0], al_meta->ne[1], al_meta->ne[2], al_meta->ne[3]}, flags);
            }
            LLM_TN_IMPL tn_cid(tn.arch, tn.tensor, "wrlut_cid", tn.bid, tn.xid);
            const std::string cid_name = tn_cid;
            if (const ggml_tensor * cid_meta = ml.get_tensor_meta(cid_name.c_str())) {
                ml.create_tensor(hparams, &pimpl->cpu_buft_list, pimpl->dev_input.buft_list, pimpl->dev_output.buft_list, buft_list_layer,
                    tn_cid, {cid_meta->ne[0], cid_meta->ne[1], cid_meta->ne[2], cid_meta->ne[3]}, flags);
            }
        }
    }
    if (t && (t->type == GGML_TYPE_WRLUT2 || t->type == GGML_TYPE_WRLUT3 || t->type == GGML_TYPE_WRLUT4)) {
        const int32_t M     = (t->type == GGML_TYPE_WRLUT2) ? 2 : (t->type == GGML_TYPE_WRLUT3 ? 3 : 4);
        const int64_t n_in  = t->ne[0];
        const int64_t m_out = t->ne[1];
        const int64_t n_exp = t->ne[2];
        const int64_t P     = (n_in / 4) * M;
        LLM_TN_IMPL tn_cb(tn.arch, tn.tensor, "wrlut_cb", tn.bid, tn.xid);
        LLM_TN_IMPL tn_al(tn.arch, tn.tensor, "wrlut_alpha", tn.bid, tn.xid);
        ggml_tensor * cb  = nullptr;
        ggml_tensor * al  = nullptr;
        ggml_tensor * cid = nullptr;
        if (n_exp == 1) {
            cb = ml.create_tensor(
                hparams, &pimpl->cpu_buft_list, pimpl->dev_input.buft_list, pimpl->dev_output.buft_list, buft_list_layer,
                tn_cb, {4, 16, P}, flags);
            al = ml.create_tensor(
                hparams, &pimpl->cpu_buft_list, pimpl->dev_input.buft_list, pimpl->dev_output.buft_list, buft_list_layer,
                tn_al, {m_out}, flags);
        } else {
            const std::string cb_name = tn_cb;
            const ggml_tensor * cb_meta = ml.get_tensor_meta(cb_name.c_str());
            GGML_ASSERT(cb_meta != nullptr && "Missing .wrlut_cb companion tensor for 3D MoE WR-LUT weight");
            const int64_t K_cb = cb_meta->ne[3];
            if (K_cb > 1) {
                cb = ml.create_tensor(
                    hparams, &pimpl->cpu_buft_list, pimpl->dev_input.buft_list, pimpl->dev_output.buft_list, buft_list_layer,
                    tn_cb, {4, 16, P, K_cb}, flags);
            } else {
                cb = ml.create_tensor(
                    hparams, &pimpl->cpu_buft_list, pimpl->dev_input.buft_list, pimpl->dev_output.buft_list, buft_list_layer,
                    tn_cb, {4, 16, P}, flags);
            }
            al = ml.create_tensor(
                hparams, &pimpl->cpu_buft_list, pimpl->dev_input.buft_list, pimpl->dev_output.buft_list, buft_list_layer,
                tn_al, {m_out, n_exp}, flags);
            LLM_TN_IMPL tn_cid(tn.arch, tn.tensor, "wrlut_cid", tn.bid, tn.xid);
            const std::string cid_name = tn_cid;
            if (ml.get_tensor_meta(cid_name.c_str()) != nullptr) {
                cid = ml.create_tensor(
                    hparams, &pimpl->cpu_buft_list, pimpl->dev_input.buft_list, pimpl->dev_output.buft_list, buft_list_layer,
                    tn_cid, {n_exp}, flags);
            }
        }
        pimpl->wrlut_extras.push_back(ggml_wrlut_extra{ cb, al, cid, M });
        t->extra = &pimpl->wrlut_extras.back();
        return t;
    }

    if (tn.suffix == nullptr || strcmp(tn.suffix, "weight") != 0 || (flags & llama_model_loader::TENSOR_NO_SCALE)) {"""
)
])

print("ALL 9 FILES PATCHED SUCCESSFULLY!")
