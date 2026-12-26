#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <random>
#include <algorithm>
#include <chrono>

static uint16_t f32_to_f16(float f) { return ggml_fp32_to_fp16(f); }
static float f16_to_f32(uint16_t h) { return ggml_fp16_to_fp32(h); }

static void ref_wrlut_mmid(
    const uint32_t * codes, const uint16_t * cb, const float * alpha, const int32_t * cid,
    const float * X, const int32_t * ids, float * Y,
    int n_in, int m_out, int E, int K_cb, int M, int ne11, int n_ids, int n_tokens)
{
    const int G = n_in / 4;
    const int P = G * M;
    const int P8 = P / 8;
    std::vector<float> T((size_t)P * 16);

    for (int t = 0; t < n_tokens; ++t) {
        for (int s = 0; s < n_ids; ++s) {
            int e = ids[t * n_ids + s];
            int c_id = cid ? cid[e] : (K_cb == E ? e : 0);
            int s1_slot = (ne11 == 1) ? 0 : (s % ne11);
            const float * x = X + ((size_t)t * ne11 + s1_slot) * n_in;
            const uint16_t * cb_e = cb + (size_t)c_id * P * 64;
            const uint32_t * codes_e = codes + (size_t)e * P8 * m_out;
            const float * alpha_e = alpha + (size_t)e * m_out;
            float * y = Y + ((size_t)t * n_ids + s) * m_out;

            for (int st = 0; st < M; ++st) {
                for (int g = 0; g < G; ++g) {
                    int p = st * G + g;
                    const float x0 = x[4*g+0], x1 = x[4*g+1], x2 = x[4*g+2], x3 = x[4*g+3];
                    for (int k = 0; k < 16; ++k) {
                        const uint16_t * c = cb_e + ((size_t)p * 16 + k) * 4;
                        T[(size_t)p * 16 + k] = f16_to_f32(c[0])*x0 + f16_to_f32(c[1])*x1
                                              + f16_to_f32(c[2])*x2 + f16_to_f32(c[3])*x3;
                    }
                }
            }
            for (int row = 0; row < m_out; ++row) {
                double acc = 0.0;
                for (int ss = 0; ss < P8; ++ss) {
                    uint32_t pk = codes_e[(size_t)ss * m_out + row];
                    const float * Tb = T.data() + (size_t)(ss * 8) * 16;
                    for (int sub = 0; sub < 8; ++sub) {
                        acc += (double)Tb[sub * 16 + ((pk >> (sub * 4)) & 15)];
                    }
                }
                y[row] = (float)(acc * (double)alpha_e[row]);
            }
        }
    }
}

struct ErrStats { double max_abs; double rel_rmse; };

static ErrStats compare_vec(const std::vector<float> & a, const std::vector<float> & b) {
    double max_abs = 0.0, err2 = 0.0, ref2 = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        double d = (double)a[i] - (double)b[i];
        max_abs = std::max(max_abs, std::abs(d));
        err2 += d * d;
        ref2 += (double)b[i] * (double)b[i];
    }
    return { max_abs, std::sqrt(err2 / std::max(ref2, 1e-18)) };
}

static bool run_exactness_case(
    ggml_backend_t cuda_be, ggml_backend_t cpu_be,
    int n_in, int m_out, int E, int K_cb, bool use_cid, int M,
    int ne11, int n_ids, int n_tokens, uint32_t seed)
{
    const int G = n_in / 4;
    const int P = G * M;
    const int P8 = P / 8;
    const ggml_type wtype = (M == 2) ? GGML_TYPE_WRLUT2 : (M == 3 ? GGML_TYPE_WRLUT3 : GGML_TYPE_WRLUT4);

    std::mt19937 rng(seed);
    std::uniform_int_distribution<uint32_t> u32_dist(0, 0xffffffffu);
    std::normal_distribution<float> norm(0.0f, 0.5f);
    std::uniform_real_distribution<float> alp_dist(0.02f, 0.12f);
    std::uniform_int_distribution<int32_t> exp_dist(0, E - 1);
    std::uniform_int_distribution<int32_t> cid_dist(0, K_cb - 1);

    std::vector<uint32_t> h_codes((size_t)E * P8 * m_out);
    for (auto & v : h_codes) v = u32_dist(rng);

    std::vector<uint16_t> h_cb((size_t)K_cb * P * 64);
    for (auto & v : h_cb) v = f32_to_f16(norm(rng));

    std::vector<float> h_alpha((size_t)E * m_out);
    for (auto & v : h_alpha) v = alp_dist(rng);

    std::vector<int32_t> h_cid(E);
    for (int e = 0; e < E; ++e) h_cid[e] = use_cid ? cid_dist(rng) : (K_cb == E ? e : 0);

    std::vector<float> h_X((size_t)n_tokens * ne11 * n_in);
    for (auto & v : h_X) v = norm(rng);

    std::vector<int32_t> h_ids((size_t)n_tokens * n_ids);
    for (int t = 0; t < n_tokens; ++t) {
        std::vector<int32_t> picked;
        while ((int)picked.size() < n_ids) {
            int32_t e = exp_dist(rng);
            if (std::find(picked.begin(), picked.end(), e) == picked.end()) picked.push_back(e);
        }
        for (int s = 0; s < n_ids; ++s) h_ids[t * n_ids + s] = picked[s];
    }

    std::vector<float> y_ref((size_t)n_tokens * n_ids * m_out, 0.0f);
    ref_wrlut_mmid(h_codes.data(), h_cb.data(), h_alpha.data(), use_cid ? h_cid.data() : nullptr,
                   h_X.data(), h_ids.data(), y_ref.data(),
                   n_in, m_out, E, K_cb, M, ne11, n_ids, n_tokens);

    auto run_on_backend = [&](ggml_backend_t be) -> std::vector<float> {
        ggml_init_params ip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(ip);

        ggml_tensor * t_w   = ggml_new_tensor_3d(ctx, wtype, n_in, m_out, E);
        ggml_tensor * t_cb  = (K_cb > 1) ? ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 4, 16, P, K_cb)
                                         : ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 4, 16, P);
        ggml_tensor * t_al  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, m_out, E);
        ggml_tensor * t_cid = use_cid ? ggml_new_tensor_1d(ctx, GGML_TYPE_I32, E) : nullptr;
        ggml_tensor * t_x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_in, ne11, n_tokens);
        ggml_tensor * t_ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_ids, n_tokens);

        ggml_wrlut_extra extra = { t_cb, t_al, t_cid, M };
        t_w->extra = &extra;

        ggml_tensor * t_dst = ggml_mul_mat_id(ctx, t_w, t_x, t_ids);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, t_dst);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        ggml_backend_tensor_set(t_w, h_codes.data(), 0, ggml_nbytes(t_w));
        ggml_backend_tensor_set(t_cb, h_cb.data(), 0, ggml_nbytes(t_cb));
        ggml_backend_tensor_set(t_al, h_alpha.data(), 0, ggml_nbytes(t_al));
        if (t_cid) ggml_backend_tensor_set(t_cid, h_cid.data(), 0, ggml_nbytes(t_cid));
        ggml_backend_tensor_set(t_x, h_X.data(), 0, ggml_nbytes(t_x));
        ggml_backend_tensor_set(t_ids, h_ids.data(), 0, ggml_nbytes(t_ids));

        ggml_backend_graph_compute(be, gf);
        std::vector<float> out((size_t)n_tokens * n_ids * m_out);
        ggml_backend_tensor_get(t_dst, out.data(), 0, ggml_nbytes(t_dst));

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return out;
    };

    auto y_cuda = run_on_backend(cuda_be);
    auto y_cpu  = run_on_backend(cpu_be);

    ErrStats e_cuda = compare_vec(y_cuda, y_ref);
    ErrStats e_cpu  = compare_vec(y_cpu,  y_ref);
    ErrStats e_cc   = compare_vec(y_cuda, y_cpu);

    double tol = (n_tokens <= 4) ? 1e-5 : 5e-4;
    bool ok = (e_cuda.rel_rmse < tol) && (e_cpu.rel_rmse < 1e-5) && (e_cc.rel_rmse < tol);
    printf("  [%s] shape=[%4d,%4d,%3d] K_cb=%2d M=%d ne11=%d B=%3d | CUDA-Ref max=%.2e rmse=%.2e | CPU-Ref rmse=%.2e | CUDA-CPU max=%.2e\n",
           ok ? "PASS" : "FAIL", n_in, m_out, E, K_cb, M, ne11, n_tokens,
           e_cuda.max_abs, e_cuda.rel_rmse, e_cpu.rel_rmse, e_cc.max_abs);
    fflush(stdout);
    return ok;
}

static double bench_mmid_matrix(
    ggml_backend_t cuda_be,
    ggml_type wtype, int n_in, int m_out, int E, int K_cb, bool use_cid,
    int ne11, int n_ids, int n_tokens, int warmup = 10, int iters = 40)
{
    ggml_init_params ip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * t_w   = ggml_new_tensor_3d(ctx, wtype, n_in, m_out, E);
    ggml_tensor * t_cb  = nullptr;
    ggml_tensor * t_al  = nullptr;
    ggml_tensor * t_cid = nullptr;
    ggml_wrlut_extra extra = { nullptr, nullptr, nullptr, 4 };

    bool is_wrlut = (wtype == GGML_TYPE_WRLUT2 || wtype == GGML_TYPE_WRLUT3 || wtype == GGML_TYPE_WRLUT4);
    if (is_wrlut) {
        int M = (wtype == GGML_TYPE_WRLUT2) ? 2 : (wtype == GGML_TYPE_WRLUT3 ? 3 : 4);
        int P = (n_in / 4) * M;
        t_cb = (K_cb > 1) ? ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 4, 16, P, K_cb)
                          : ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 4, 16, P);
        t_al = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, m_out, E);
        if (use_cid) t_cid = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, E);
        extra = { t_cb, t_al, t_cid, M };
        t_w->extra = &extra;
    }

    ggml_tensor * t_x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_in, ne11, n_tokens);
    ggml_tensor * t_ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_ids, n_tokens);
    ggml_tensor * t_dst = ggml_mul_mat_id(ctx, t_w, t_x, t_ids);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, t_dst);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda_be);
    ggml_backend_buffer_clear(buf, 0);

    std::mt19937 rng(42);
    std::uniform_int_distribution<int32_t> exp_dist(0, E - 1);
    std::vector<int32_t> h_ids((size_t)n_tokens * n_ids);
    for (int t = 0; t < n_tokens; ++t) {
        std::vector<int32_t> picked;
        while ((int)picked.size() < n_ids) {
            int32_t e = exp_dist(rng);
            if (std::find(picked.begin(), picked.end(), e) == picked.end()) picked.push_back(e);
        }
        for (int s = 0; s < n_ids; ++s) h_ids[t * n_ids + s] = picked[s];
    }
    ggml_backend_tensor_set(t_ids, h_ids.data(), 0, ggml_nbytes(t_ids));

    for (int i = 0; i < warmup; ++i) ggml_backend_graph_compute(cuda_be, gf);
    ggml_backend_synchronize(cuda_be);

    std::vector<double> times_us;
    times_us.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        ggml_backend_graph_compute(cuda_be, gf);
        ggml_backend_synchronize(cuda_be);
        auto t1 = std::chrono::steady_clock::now();
        times_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    std::sort(times_us.begin(), times_us.end());
    double median_us = times_us[iters / 2];

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return median_us;
}

int main() {
    ggml_backend_t cuda_be = ggml_backend_cuda_init(0);
    ggml_backend_t cpu_be  = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu_be, 8);
    if (!cuda_be) {
        fprintf(stderr, "Failed to init CUDA backend\n");
        return 1;
    }

    printf("=== PART 1: QWEN4-35B-A3B EXACTNESS UNIT TESTS (M=3 & M=4, E=256, top_k=8) ===\n");
    bool all_ok = true;
    for (int M : {3, 4}) {
        all_ok &= run_exactness_case(cuda_be, cpu_be, 2048,  512, 256, 1, false, M, 1, 8,   1, 100 + M);
        all_ok &= run_exactness_case(cuda_be, cpu_be, 2048,  512, 256, 1, false, M, 1, 8,   4, 110 + M);
        all_ok &= run_exactness_case(cuda_be, cpu_be, 2048,  512, 256, 1, false, M, 1, 8,  16, 120 + M);
        all_ok &= run_exactness_case(cuda_be, cpu_be, 2048,  512, 256, 1, false, M, 1, 8, 128, 130 + M);
        all_ok &= run_exactness_case(cuda_be, cpu_be,  512, 2048, 256, 1, false, M, 8, 8,   1, 140 + M);
        all_ok &= run_exactness_case(cuda_be, cpu_be,  512, 2048, 256, 1, false, M, 8, 8,  16, 150 + M);
        all_ok &= run_exactness_case(cuda_be, cpu_be,  512, 2048, 256, 1, false, M, 8, 8, 128, 160 + M);
    }

    printf("EXACTNESS SUMMARY: %s\n\n", all_ok ? "ALL PASS (14/14)" : "FAILED");
    if (!all_ok) return 2;

    printf("=== PART 2: 1-MoE-LAYER MICROBENCHMARK ON RTX A4000 sm_86 (E=256, top_k=8) ===\n");
    printf("%-16s | %4s | %10s | %10s | %10s\n", "Format", "B", "gate/up us", "down us", "1-layer us");
    printf("------------------------------------------------------------------\n");

    struct BenchCfg { const char * name; ggml_type type; };
    BenchCfg cfgs[] = {
        { "WR-LUT3 (K=1)", GGML_TYPE_WRLUT3 },
        { "WR-LUT4 (K=1)", GGML_TYPE_WRLUT4 },
        { "Q3_K",          GGML_TYPE_Q3_K   },
        { "IQ4_XS",        GGML_TYPE_IQ4_XS },
        { "Q4_K",          GGML_TYPE_Q4_K   },
        { "Q8_0",          GGML_TYPE_Q8_0   },
    };
    for (int B : {1, 8, 32, 128}) {
        for (const auto & c : cfgs) {
            double t_gu = bench_mmid_matrix(cuda_be, c.type, 2048,  512, 256, 1, false, 1, 8, B);
            double t_dn = bench_mmid_matrix(cuda_be, c.type,  512, 2048, 256, 1, false, 8, 8, B);
            printf("%-16s | %4d | %10.1f | %10.1f | %10.1f\n", c.name, B, t_gu, t_dn, 2.0*t_gu + t_dn);
            fflush(stdout);
        }
        printf("------------------------------------------------------------------\n");
    }

    ggml_backend_free(cuda_be);
    ggml_backend_free(cpu_be);
    return 0;
}
