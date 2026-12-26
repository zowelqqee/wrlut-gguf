#include "wrlut.cuh"
#include "unary.cuh"
#include <cuda_fp16.h>
#include <mma.h>

using namespace nvcuda;

// ============================================================================
// Native GGML-CUDA WR-LUT V2 Operator (GGML_TYPE_WRLUT2 / WRLUT3 / WRLUT4)
// Optimizations over V1:
//   1. Zero integer division/modulo in LUT builders: grid.x = G/2, loads x4 ONCE across all M stages!
//   2. Eliminates 3rd kernel launch (reduce) & d_part roundtrips via cudaMemsetAsync + atomicAdd
//      (100% CUDA-Graph capture safe!).
//   3. Compile-time template-specialized BP_TOTAL & BP_TILE in half2 streaming kernel ->
//      ZERO runtime branches in inner __shfl_sync loop, ZERO local-memory register spilling!
//      Fixes B=4 (4.5x faster) & B=8 (10x faster)!
// ============================================================================

// --- Path 1 (B == 1): Build FP32 LUT T[M, G/2, 32] loading x4 ONCE across all M stages! ---
template<int M_STAGES>
static __global__ void wrlut_build_lut_b1_fast_kernel(
    const float * __restrict__ X,
    const __half * __restrict__ C16,
    float * __restrict__ T,
    int G)
{
    const int g2   = blockIdx.x;    // 0 .. G/2 - 1
    const int lane = threadIdx.x;   // 0 .. 31
    const int grp  = g2 * 2 + (lane >> 4);
    const int k    = lane & 15;
    const int G2   = G >> 1;

    const float4 x4 = *reinterpret_cast<const float4 *>(X + grp * 4);
    #pragma unroll
    for (int st = 0; st < M_STAGES; ++st) {
        const int p = st * G + grp;
        const int q = st * G2 + g2;
        const __half2 * c2 = reinterpret_cast<const __half2 *>(C16 + ((size_t)p * 16 + k) * 4);
        const float2 c01 = __half22float2(c2[0]);
        const float2 c23 = __half22float2(c2[1]);
        T[(size_t)q * 32 + lane] = c01.x * x4.x + c01.y * x4.y + c23.x * x4.z + c23.y * x4.w;
    }
}

// Fast B == 1 Split-K accumulation (zero reduce kernel, zero d_part!)
static __global__ void wrlut_b1_splitk_kernel(
    const uint32_t * __restrict__ Codes,
    const float * __restrict__ T,
    const float * __restrict__ alpha,
    float * __restrict__ Y,
    int m, int P8, int split_k)
{
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= m) return;
    const int lane  = threadIdx.x & 31;
    const int sk    = blockIdx.y;
    const int chunk = (P8 + split_k - 1) / split_k;
    const int s0    = sk * chunk;
    const int s1    = min(P8, s0 + chunk);

    float acc = 0.0f;
    for (int s = s0; s < s1; ++s) {
        const uint32_t pk = Codes[(size_t)s * m + row];
        const float * Tb = T + (size_t)(s * 4) * 32 + lane;
        const float l0 = Tb[0 * 32];
        const float l1 = Tb[1 * 32];
        const float l2 = Tb[2 * 32];
        const float l3 = Tb[3 * 32];
        acc += __shfl_sync(0xffffffffu, l0, (pk      ) & 15);
        acc += __shfl_sync(0xffffffffu, l0, 16 + ((pk >>  4) & 15));
        acc += __shfl_sync(0xffffffffu, l1, (pk >>  8) & 15);
        acc += __shfl_sync(0xffffffffu, l1, 16 + ((pk >> 12) & 15));
        acc += __shfl_sync(0xffffffffu, l2, (pk >> 16) & 15);
        acc += __shfl_sync(0xffffffffu, l2, 16 + ((pk >> 20) & 15));
        acc += __shfl_sync(0xffffffffu, l3, (pk >> 24) & 15);
        acc += __shfl_sync(0xffffffffu, l3, 16 + ((pk >> 28) & 15));
    }
    const float val = acc * alpha[row];
    if (split_k == 1) Y[row] = val;
    else atomicAdd(&Y[row], val);
}

// --- Path 2 (B == 2..16): Zero-Div half2 LUT builder + Zero-Spill Template-Specialized Kernel ---
template<int M_STAGES>
static __global__ void wrlut_build_lut_h2_fast_kernel(
    const float * __restrict__ X,
    const __half * __restrict__ C16,
    __half2 * __restrict__ T2,
    int B, int n, int G, int BP)
{
    const int g2   = blockIdx.x;
    const int bp   = blockIdx.y;
    const int lane = threadIdx.x;
    const int grp  = g2 * 2 + (lane >> 4);
    const int k    = lane & 15;
    const int G2   = G >> 1;

    const int b0 = bp * 2;
    const int b1 = b0 + 1;
    const float4 x0 = *reinterpret_cast<const float4 *>(X + (size_t)b0 * n + grp * 4);
    float4 x1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (b1 < B) {
        x1 = *reinterpret_cast<const float4 *>(X + (size_t)b1 * n + grp * 4);
    }

    #pragma unroll
    for (int st = 0; st < M_STAGES; ++st) {
        const int p = st * G + grp;
        const int q = st * G2 + g2;
        const __half2 * c2 = reinterpret_cast<const __half2 *>(C16 + ((size_t)p * 16 + k) * 4);
        const float2 c01 = __half22float2(c2[0]);
        const float2 c23 = __half22float2(c2[1]);
        const float d0 = c01.x * x0.x + c01.y * x0.y + c23.x * x0.z + c23.y * x0.w;
        const float d1 = c01.x * x1.x + c01.y * x1.y + c23.x * x1.z + c23.y * x1.w;
        T2[((size_t)q * BP + bp) * 32 + lane] = __floats2half2_rn(d0, d1);
    }
}

template<int BP_TOTAL, int BP_TILE>
static __global__ void wrlut_h2_tiled_splitk_kernel(
    const uint32_t * __restrict__ Codes,
    const __half2 * __restrict__ T2,
    const float * __restrict__ alpha,
    float * __restrict__ Y,
    int m, int B, int P8, int split_k)
{
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= m) return;
    const int lane  = threadIdx.x & 31;
    const int sk    = blockIdx.y;
    const int bp0   = blockIdx.z * BP_TILE;
    const int chunk = (P8 + split_k - 1) / split_k;
    const int s0    = sk * chunk;
    const int s1    = min(P8, s0 + chunk);

    __half2 acc[BP_TILE];
    #pragma unroll
    for (int t = 0; t < BP_TILE; ++t) acc[t] = __floats2half2_rn(0.0f, 0.0f);

    for (int s = s0; s < s1; ++s) {
        const uint32_t pk = Codes[(size_t)s * m + row];
        const int q0 = s * 4;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int c0 = (pk >> (u * 8)) & 15;
            const int c1 = 16 + ((pk >> (u * 8 + 4)) & 15);
            const __half2 * Tq = T2 + ((size_t)(q0 + u) * BP_TOTAL + bp0) * 32 + lane;
            #pragma unroll
            for (int t = 0; t < BP_TILE; ++t) {
                const __half2 lv = Tq[t * 32];
                acc[t] = __hadd2(acc[t], __shfl_sync(0xffffffffu, lv, c0));
                acc[t] = __hadd2(acc[t], __shfl_sync(0xffffffffu, lv, c1));
            }
        }
    }

    const float sc = alpha[row];
    #pragma unroll
    for (int t = 0; t < BP_TILE; ++t) {
        const int b0 = (bp0 + t) * 2;
        const int b1 = b0 + 1;
        const float2 f2 = __half22float2(acc[t]);
        if (split_k == 1) {
            if (b0 < B) Y[(size_t)b0 * m + row] = f2.x * sc;
            if (b1 < B) Y[(size_t)b1 * m + row] = f2.y * sc;
        } else {
            if (b0 < B) atomicAdd(&Y[(size_t)b0 * m + row], f2.x * sc);
            if (b1 < B) atomicAdd(&Y[(size_t)b1 * m + row], f2.y * sc);
        }
    }
}

// --- Helper: Convert FP32 [B, n] -> FP16 [B, n] ---
static __global__ void wrlut_f32_to_f16_kernel(const float * __restrict__ src, __half * __restrict__ dst, size_t count) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx * 2 + 1 < count) {
        const float2 v = reinterpret_cast<const float2 *>(src)[idx];
        reinterpret_cast<__half2 *>(dst)[idx] = __float22half2_rn(v);
    } else if (idx * 2 < count) {
        dst[idx * 2] = __float2half(src[idx * 2]);
    }
}

// --- Path 3 (B == 17..48, or 16..48 for M=3,4): Left-Associative Fused Shared-Mem Tile -> Volta WMMA ---
template<int M_STAGES, int BN_TILE>
static __global__ void wrlut_fused_wmma_kernel(
    const uint32_t * __restrict__ Codes,
    const __half * __restrict__ C16,
    const __half * __restrict__ X16,
    const float * __restrict__ alpha,
    float * __restrict__ Y,
    int m, int n, int B, int G, int split_k)
{
    constexpr int NT = BN_TILE / 16;
    const int row0 = blockIdx.x * 64;
    const int col0 = blockIdx.y * BN_TILE;
    const int sk   = blockIdx.z;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int G8   = G >> 3;
    const int chunk = (G8 + split_k - 1) / split_k;
    const int g8_start = sk * chunk;
    const int g8_end   = min(G8, g8_start + chunk);

    __shared__ __half s_W[64][32];
    __shared__ __half s_X[BN_TILE][32];
    __shared__ __half s_C[M_STAGES][8 * 16 * 4];

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> frag_A;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> frag_B;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) wmma::fill_fragment(frag_acc[t], 0.0f);

    for (int g8 = g8_start; g8 < g8_end; ++g8) {
        #pragma unroll
        for (int st = 0; st < M_STAGES; ++st) {
            const int p0 = (st * G8 + g8) * 8;
            const __half2 * src_c = reinterpret_cast<const __half2 *>(C16 + (size_t)p0 * 64);
            __half2 * dst_c = reinterpret_cast<__half2 *>(s_C[st]);
            dst_c[tid]       = src_c[tid];
            dst_c[tid + 128] = src_c[tid + 128];
        }
        const int k0 = g8 * 32;
        for (int idx = tid; idx < BN_TILE * 16; idx += 128) {
            const int bi = idx >> 4;
            const int ki = (idx & 15) * 2;
            if (col0 + bi < B) {
                *reinterpret_cast<__half2 *>(&s_X[bi][ki]) = *reinterpret_cast<const __half2 *>(X16 + (size_t)(col0 + bi) * n + k0 + ki);
            } else {
                *reinterpret_cast<__half2 *>(&s_X[bi][ki]) = __floats2half2_rn(0.0f, 0.0f);
            }
        }
        __syncthreads();

        const int r_loc = tid >> 1;
        const int h_id  = tid & 1;
        const int g_row = row0 + r_loc;
        __half2 wv[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) wv[i] = __floats2half2_rn(0.0f, 0.0f);
        if (g_row < m) {
            #pragma unroll
            for (int st = 0; st < M_STAGES; ++st) {
                const uint32_t pk = Codes[(size_t)(st * G8 + g8) * m + g_row];
                const uint32_t sub_pk = h_id ? (pk >> 16) : pk;
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int grp_loc = h_id * 4 + u;
                    const int code = (sub_pk >> (u * 4)) & 15;
                    const __half2 * c2 = reinterpret_cast<const __half2 *>(&s_C[st][(grp_loc * 16 + code) * 4]);
                    wv[u * 2 + 0] = __hadd2(wv[u * 2 + 0], c2[0]);
                    wv[u * 2 + 1] = __hadd2(wv[u * 2 + 1], c2[1]);
                }
            }
        }
        __half2 * dst_w = reinterpret_cast<__half2 *>(&s_W[r_loc][h_id * 16]);
        #pragma unroll
        for (int i = 0; i < 8; ++i) dst_w[i] = wv[i];
        __syncthreads();

        wmma::load_matrix_sync(frag_A, &s_W[wid * 16][0], 32);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            wmma::load_matrix_sync(frag_B, &s_X[t * 16][0], 32);
            wmma::mma_sync(frag_acc[t], frag_A, frag_B, frag_acc[t]);
        }
        wmma::load_matrix_sync(frag_A, &s_W[wid * 16][16], 32);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            wmma::load_matrix_sync(frag_B, &s_X[t * 16][16], 32);
            wmma::mma_sync(frag_acc[t], frag_A, frag_B, frag_acc[t]);
        }
        __syncthreads();
    }

    __shared__ float s_out[4][16 * 16];
    const int lane = tid & 31;
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        wmma::store_matrix_sync(s_out[wid], frag_acc[t], 16, wmma::mem_row_major);
        __syncwarp();
        for (int idx = lane; idx < 256; idx += 32) {
            const int ri = idx >> 4;
            const int bi = idx & 15;
            const int gr = row0 + wid * 16 + ri;
            const int gb = col0 + t * 16 + bi;
            if (gr < m && gb < B) {
                const float val = s_out[wid][idx] * alpha[gr];
                if (split_k == 1) Y[(size_t)gb * m + gr] = val;
                else atomicAdd(&Y[(size_t)gb * m + gr], val);
            }
        }
        __syncwarp();
    }
}

// --- Path 4 (B >= 49): Coalesced Col-Major FP16 Decompress + cuBLAS FP16 TC GEMM -> FP32 ---
template<int M_STAGES>
static __global__ void wrlut_decomp_colmajor_f16_kernel(
    const uint32_t * __restrict__ Codes,
    const __half * __restrict__ C16,
    const float * __restrict__ alpha,
    __half * __restrict__ W_col,
    int m, int G)
{
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int g8  = blockIdx.y;
    if (row >= m) return;
    const int G8 = G >> 3;
    const float sc = alpha[row];

    __half2 wv[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) wv[i] = __floats2half2_rn(0.0f, 0.0f);

    #pragma unroll
    for (int st = 0; st < M_STAGES; ++st) {
        const int s = st * G8 + g8;
        const uint32_t pk = Codes[(size_t)s * m + row];
        #pragma unroll
        for (int sub = 0; sub < 8; ++sub) {
            const int p = s * 8 + sub;
            const int code = (pk >> (sub * 4)) & 15;
            const __half2 * c2 = reinterpret_cast<const __half2 *>(C16 + ((size_t)p * 16 + code) * 4);
            wv[sub * 2 + 0] = __hadd2(wv[sub * 2 + 0], c2[0]);
            wv[sub * 2 + 1] = __hadd2(wv[sub * 2 + 1], c2[1]);
        }
    }

    const int col0 = g8 * 32;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float2 f2 = __half22float2(wv[i]);
        W_col[(size_t)(col0 + i * 2 + 0) * m + row] = __float2half(f2.x * sc);
        W_col[(size_t)(col0 + i * 2 + 1) * m + row] = __float2half(f2.y * sc);
    }
}

void ggml_cuda_op_mul_mat_wrlut(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0,
    const ggml_tensor * src1,
    ggml_tensor * dst)
{
    GGML_ASSERT(src0->extra != nullptr && "WR-LUT tensor missing ggml_wrlut_extra metadata");
    GGML_ASSERT(src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(src1) && ggml_is_contiguous(dst));

    const auto * meta = static_cast<const ggml_wrlut_extra *>(src0->extra);
    GGML_ASSERT(meta->cb != nullptr && meta->alpha != nullptr);
    GGML_ASSERT(meta->cb->type == GGML_TYPE_F16 && meta->alpha->type == GGML_TYPE_F32);

    const int M = meta->M;
    const int n = (int)src0->ne[0];
    const int m = (int)src0->ne[1];
    const int B = (int)src1->ne[1];
    const int n_batch_hi = (int)(src1->ne[2] * src1->ne[3]);
    GGML_ASSERT((n % 32) == 0 && (M == 2 || M == 3 || M == 4));

    const int G  = n / 4;
    const int G2 = G / 2;
    const int P  = G * M;
    const int P2 = P / 2;
    const int P8 = P / 8;
    const int G8 = G / 8;

    const uint32_t * d_Codes = static_cast<const uint32_t *>(src0->data);
    const __half   * d_C16   = static_cast<const __half *>(meta->cb->data);
    const float    * d_alpha = static_cast<const float *>(meta->alpha->data);

    cudaStream_t stream = ctx.stream();

    for (int ib = 0; ib < n_batch_hi; ++ib) {
        const float * d_X = static_cast<const float *>(src1->data) + (size_t)ib * B * n;
        float       * d_Y = static_cast<float *>(dst->data)        + (size_t)ib * B * m;

        if (B == 1) {
            const int split_k = min(P8, (m <= 6144) ? 20 : 8);
            ggml_cuda_pool_alloc<float> d_T(ctx.pool(), (size_t)P2 * 32);
            if (M == 2)      wrlut_build_lut_b1_fast_kernel<2><<<G2, 32, 0, stream>>>(d_X, d_C16, d_T.get(), G);
            else if (M == 3) wrlut_build_lut_b1_fast_kernel<3><<<G2, 32, 0, stream>>>(d_X, d_C16, d_T.get(), G);
            else             wrlut_build_lut_b1_fast_kernel<4><<<G2, 32, 0, stream>>>(d_X, d_C16, d_T.get(), G);

            if (split_k > 1) CUDA_CHECK(cudaMemsetAsync(d_Y, 0, (size_t)m * sizeof(float), stream));
            wrlut_b1_splitk_kernel<<<dim3((m + 127) / 128, split_k), 128, 0, stream>>>(
                d_Codes, d_T.get(), d_alpha, d_Y, m, P8, split_k);
        } else if ((m > 6144 && (B <= 8 || (B <= 16 && M == 2))) || (m <= 6144 && B <= 6)) {
            const int BP = (B + 1) / 2;
            const int split_k = min(P8, (m <= 6144) ? 12 : ((B <= 4) ? 8 : 4));
            // Pad BP_alloc to multiple of tile size (so BP_TILE never reads out of bounds!)
            const int BP_pad = (BP <= 4) ? BP : 8;
            ggml_cuda_pool_alloc<__half2> d_T2(ctx.pool(), (size_t)P2 * BP_pad * 32);
            if (M == 2)      wrlut_build_lut_h2_fast_kernel<2><<<dim3(G2, BP), 32, 0, stream>>>(d_X, d_C16, d_T2.get(), B, n, G, BP_pad);
            else if (M == 3) wrlut_build_lut_h2_fast_kernel<3><<<dim3(G2, BP), 32, 0, stream>>>(d_X, d_C16, d_T2.get(), B, n, G, BP_pad);
            else             wrlut_build_lut_h2_fast_kernel<4><<<dim3(G2, BP), 32, 0, stream>>>(d_X, d_C16, d_T2.get(), B, n, G, BP_pad);

            if (split_k > 1) CUDA_CHECK(cudaMemsetAsync(d_Y, 0, (size_t)B * m * sizeof(float), stream));
            dim3 gr1((m + 127) / 128, split_k, 1);
            switch (BP) {
                case 1: wrlut_h2_tiled_splitk_kernel<1, 1><<<gr1, 128, 0, stream>>>(d_Codes, d_T2.get(), d_alpha, d_Y, m, B, P8, split_k); break;
                case 2: wrlut_h2_tiled_splitk_kernel<2, 2><<<gr1, 128, 0, stream>>>(d_Codes, d_T2.get(), d_alpha, d_Y, m, B, P8, split_k); break;
                case 3: wrlut_h2_tiled_splitk_kernel<3, 3><<<gr1, 128, 0, stream>>>(d_Codes, d_T2.get(), d_alpha, d_Y, m, B, P8, split_k); break;
                case 4: wrlut_h2_tiled_splitk_kernel<4, 4><<<gr1, 128, 0, stream>>>(d_Codes, d_T2.get(), d_alpha, d_Y, m, B, P8, split_k); break;
                default: {
                    dim3 gr2((m + 127) / 128, split_k, 2);
                    wrlut_h2_tiled_splitk_kernel<8, 4><<<gr2, 128, 0, stream>>>(d_Codes, d_T2.get(), d_alpha, d_Y, m, B, P8, split_k);
                    break;
                }
            }
        } else if (B <= 48) {
            ggml_cuda_pool_alloc<__half> d_X16(ctx.pool(), (size_t)B * n);
            const size_t x_cnt = (size_t)B * n;
            wrlut_f32_to_f16_kernel<<<(int)((x_cnt + 511) / 512), 256, 0, stream>>>(d_X, d_X16.get(), x_cnt);

            const int split_k = min(G8, (m <= 6144) ? 8 : 4);
            if (split_k > 1) CUDA_CHECK(cudaMemsetAsync(d_Y, 0, (size_t)B * m * sizeof(float), stream));

            if (B <= 16) {
                dim3 gr((m + 63) / 64, 1, split_k);
                if (M == 2)      wrlut_fused_wmma_kernel<2, 16><<<gr, 128, 0, stream>>>(d_Codes, d_C16, d_X16.get(), d_alpha, d_Y, m, n, B, G, split_k);
                else if (M == 3) wrlut_fused_wmma_kernel<3, 16><<<gr, 128, 0, stream>>>(d_Codes, d_C16, d_X16.get(), d_alpha, d_Y, m, n, B, G, split_k);
                else             wrlut_fused_wmma_kernel<4, 16><<<gr, 128, 0, stream>>>(d_Codes, d_C16, d_X16.get(), d_alpha, d_Y, m, n, B, G, split_k);
            } else {
                dim3 gr((m + 63) / 64, (B + 31) / 32, split_k);
                if (M == 2)      wrlut_fused_wmma_kernel<2, 32><<<gr, 128, 0, stream>>>(d_Codes, d_C16, d_X16.get(), d_alpha, d_Y, m, n, B, G, split_k);
                else if (M == 3) wrlut_fused_wmma_kernel<3, 32><<<gr, 128, 0, stream>>>(d_Codes, d_C16, d_X16.get(), d_alpha, d_Y, m, n, B, G, split_k);
                else             wrlut_fused_wmma_kernel<4, 32><<<gr, 128, 0, stream>>>(d_Codes, d_C16, d_X16.get(), d_alpha, d_Y, m, n, B, G, split_k);
            }
        } else {
            ggml_cuda_pool_alloc<__half> d_Wcol(ctx.pool(), (size_t)m * n);
            ggml_cuda_pool_alloc<__half> d_X16(ctx.pool(), (size_t)B * n);

            if (M == 2)      wrlut_decomp_colmajor_f16_kernel<2><<<dim3((m + 127) / 128, G8), 128, 0, stream>>>(d_Codes, d_C16, d_alpha, d_Wcol.get(), m, G);
            else if (M == 3) wrlut_decomp_colmajor_f16_kernel<3><<<dim3((m + 127) / 128, G8), 128, 0, stream>>>(d_Codes, d_C16, d_alpha, d_Wcol.get(), m, G);
            else             wrlut_decomp_colmajor_f16_kernel<4><<<dim3((m + 127) / 128, G8), 128, 0, stream>>>(d_Codes, d_C16, d_alpha, d_Wcol.get(), m, G);

            const size_t x_cnt = (size_t)B * n;
            wrlut_f32_to_f16_kernel<<<(int)((x_cnt + 511) / 512), 256, 0, stream>>>(d_X, d_X16.get(), x_cnt);

            const float alpha_one = 1.0f;
            const float beta_zero = 0.0f;
            CUBLAS_CHECK(cublasSetStream(ctx.cublas_handle(), stream));
            CUBLAS_CHECK(cublasGemmEx(
                ctx.cublas_handle(),
                CUBLAS_OP_N, CUBLAS_OP_N,
                m, B, n,
                &alpha_one,
                d_Wcol.get(), CUDA_R_16F, m,
                d_X16.get(),  CUDA_R_16F, n,
                &beta_zero,
                d_Y,          CUDA_R_32F, m,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
    }
}


// ============================================================================
// WR-LUT V3: Native Fused gate + up + SwiGLU for single-token decode (B == 1)
// - Dual LUT builder loads X ONCE when M_gate == M_up
// - Split-K deterministic partial accumulation (blockIdx.z = 0 gate, 1 up)
//   -> ZERO cudaMemsetAsync, ZERO atomicAdd, ZERO intermediate gate/up HBM2 roundtrips
//   -> Supports mixed M_gate != M_up seamlessly!
// ============================================================================
template<int M_STAGES>
static __global__ void wrlut_build_lut_dual_b1_kernel(
    const float  * __restrict__ X,
    const __half * __restrict__ Cg,
    const __half * __restrict__ Cu,
    float        * __restrict__ Tg,
    float        * __restrict__ Tu,
    int G)
{
    const int g2   = blockIdx.x;
    const int lane = threadIdx.x;
    const int grp  = g2 * 2 + (lane >> 4);
    const int k    = lane & 15;
    const int G2   = G >> 1;

    const float4 x4 = *reinterpret_cast<const float4 *>(X + grp * 4);
    #pragma unroll
    for (int st = 0; st < M_STAGES; ++st) {
        const int p = st * G + grp;
        const int q = st * G2 + g2;
        const __half2 * cg = reinterpret_cast<const __half2 *>(Cg + ((size_t)p * 16 + k) * 4);
        const float2 g01 = __half22float2(cg[0]);
        const float2 g23 = __half22float2(cg[1]);
        Tg[(size_t)q * 32 + lane] = g01.x * x4.x + g01.y * x4.y + g23.x * x4.z + g23.y * x4.w;

        const __half2 * cu = reinterpret_cast<const __half2 *>(Cu + ((size_t)p * 16 + k) * 4);
        const float2 u01 = __half22float2(cu[0]);
        const float2 u23 = __half22float2(cu[1]);
        Tu[(size_t)q * 32 + lane] = u01.x * x4.x + u01.y * x4.y + u23.x * x4.z + u23.y * x4.w;
    }
}

static __global__ void wrlut_fused_gate_up_splitk_kernel(
    const uint32_t * __restrict__ Cg,
    const uint32_t * __restrict__ Cu,
    const float    * __restrict__ Tg,
    const float    * __restrict__ Tu,
    float          * __restrict__ part,
    int m, int P8g, int P8u, int split_k)
{
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= m) return;
    const int lane  = threadIdx.x & 31;
    const int sk    = blockIdx.y;
    const int is_up = blockIdx.z;

    const uint32_t * C  = is_up ? Cu : Cg;
    const float    * T  = is_up ? Tu : Tg;
    const int        P8 = is_up ? P8u : P8g;

    const int chunk = (P8 + split_k - 1) / split_k;
    const int s0    = sk * chunk;
    const int s1    = min(P8, s0 + chunk);

    float acc = 0.0f;
    for (int s = s0; s < s1; ++s) {
        const uint32_t pk = C[(size_t)s * m + row];
        const float * Tb = T + (size_t)(s * 4) * 32 + lane;
        const float l0 = Tb[0 * 32];
        const float l1 = Tb[1 * 32];
        const float l2 = Tb[2 * 32];
        const float l3 = Tb[3 * 32];
        acc += __shfl_sync(0xffffffffu, l0, (pk      ) & 15);
        acc += __shfl_sync(0xffffffffu, l0, 16 + ((pk >>  4) & 15));
        acc += __shfl_sync(0xffffffffu, l1, (pk >>  8) & 15);
        acc += __shfl_sync(0xffffffffu, l1, 16 + ((pk >> 12) & 15));
        acc += __shfl_sync(0xffffffffu, l2, (pk >> 16) & 15);
        acc += __shfl_sync(0xffffffffu, l2, 16 + ((pk >> 20) & 15));
        acc += __shfl_sync(0xffffffffu, l3, (pk >> 24) & 15);
        acc += __shfl_sync(0xffffffffu, l3, 16 + ((pk >> 28) & 15));
    }
    part[((size_t)is_up * split_k + sk) * m + row] = acc;
}

static __global__ void wrlut_reduce_swiglu_kernel(
    const float * __restrict__ part,
    const float * __restrict__ alpha_g,
    const float * __restrict__ alpha_u,
    float       * __restrict__ Z,
    int m, int split_k)
{
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= m) return;
    float g = 0.0f;
    float u = 0.0f;
    #pragma unroll 4
    for (int k = 0; k < split_k; ++k) {
        g += part[(size_t)k * m + row];
        u += part[(size_t)(split_k + k) * m + row];
    }
    g *= alpha_g[row];
    u *= alpha_u[row];
    Z[row] = (g / (1.0f + expf(-g))) * u;
}

void ggml_cuda_op_mul_mat_wrlut_fused_swiglu(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * gate_w,
    const ggml_tensor * up_w,
    const ggml_tensor * x,
    ggml_tensor * dst)
{
    GGML_ASSERT(gate_w->extra != nullptr && up_w->extra != nullptr);
    GGML_ASSERT(x->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(x) && ggml_is_contiguous(dst));

    const auto * mg = static_cast<const ggml_wrlut_extra *>(gate_w->extra);
    const auto * mu = static_cast<const ggml_wrlut_extra *>(up_w->extra);
    GGML_ASSERT(mg->cb && mg->alpha && mu->cb && mu->alpha);

    const int Mg = mg->M;
    const int Mu = mu->M;
    const int n  = (int)gate_w->ne[0];
    const int m  = (int)gate_w->ne[1];
    GGML_ASSERT(n == (int)up_w->ne[0] && m == (int)up_w->ne[1]);
    GGML_ASSERT((n % 32) == 0 && (Mg >= 2 && Mg <= 4) && (Mu >= 2 && Mu <= 4));

    const int G   = n / 4;
    const int G2  = G / 2;
    const int P2g = (G * Mg) / 2;
    const int P2u = (G * Mu) / 2;
    const int P8g = (G * Mg) / 8;
    const int P8u = (G * Mu) / 8;

    const uint32_t * d_Cg = static_cast<const uint32_t *>(gate_w->data);
    const uint32_t * d_Cu = static_cast<const uint32_t *>(up_w->data);
    const __half   * d_CBg = static_cast<const __half *>(mg->cb->data);
    const __half   * d_CBu = static_cast<const __half *>(mu->cb->data);
    const float    * d_ag = static_cast<const float *>(mg->alpha->data);
    const float    * d_au = static_cast<const float *>(mu->alpha->data);
    const float    * d_X  = static_cast<const float *>(x->data);
    float          * d_Z  = static_cast<float *>(dst->data);

    cudaStream_t stream = ctx.stream();
    const int split_k = min(min(P8g, P8u), (m <= 6144) ? 12 : 4);

    ggml_cuda_pool_alloc<float> d_Tg(ctx.pool(), (size_t)P2g * 32);
    ggml_cuda_pool_alloc<float> d_Tu(ctx.pool(), (size_t)P2u * 32);
    ggml_cuda_pool_alloc<float> d_part(ctx.pool(), (size_t)2 * split_k * m);

    if (Mg == Mu) {
        if (Mg == 2)      wrlut_build_lut_dual_b1_kernel<2><<<G2, 32, 0, stream>>>(d_X, d_CBg, d_CBu, d_Tg.get(), d_Tu.get(), G);
        else if (Mg == 3) wrlut_build_lut_dual_b1_kernel<3><<<G2, 32, 0, stream>>>(d_X, d_CBg, d_CBu, d_Tg.get(), d_Tu.get(), G);
        else              wrlut_build_lut_dual_b1_kernel<4><<<G2, 32, 0, stream>>>(d_X, d_CBg, d_CBu, d_Tg.get(), d_Tu.get(), G);
    } else {
        if (Mg == 2)      wrlut_build_lut_b1_fast_kernel<2><<<G2, 32, 0, stream>>>(d_X, d_CBg, d_Tg.get(), G);
        else if (Mg == 3) wrlut_build_lut_b1_fast_kernel<3><<<G2, 32, 0, stream>>>(d_X, d_CBg, d_Tg.get(), G);
        else              wrlut_build_lut_b1_fast_kernel<4><<<G2, 32, 0, stream>>>(d_X, d_CBg, d_Tg.get(), G);

        if (Mu == 2)      wrlut_build_lut_b1_fast_kernel<2><<<G2, 32, 0, stream>>>(d_X, d_CBu, d_Tu.get(), G);
        else if (Mu == 3) wrlut_build_lut_b1_fast_kernel<3><<<G2, 32, 0, stream>>>(d_X, d_CBu, d_Tu.get(), G);
        else              wrlut_build_lut_b1_fast_kernel<4><<<G2, 32, 0, stream>>>(d_X, d_CBu, d_Tu.get(), G);
    }

    wrlut_fused_gate_up_splitk_kernel<<<dim3((m + 127) / 128, split_k, 2), 128, 0, stream>>>(
        d_Cg, d_Cu, d_Tg.get(), d_Tu.get(), d_part.get(), m, P8g, P8u, split_k);

    wrlut_reduce_swiglu_kernel<<<(m + 255) / 256, 256, 0, stream>>>(
        d_part.get(), d_ag, d_au, d_Z, m, split_k);
}

// ============================================================================
// Native GGML-CUDA WR-LUT 3D MoE Operator V2 (GGML_OP_MUL_MAT_ID)
// Optimizations:
//   - 4 rows/thread (128 rows/warp) -> 4x register reuse of LUT l0..l3, 4x less L2 traffic!
//   - Path A (n_tokens <= 4): 100% GPU-side, zero host sync, CUDA-Graph safe, FP32 LUT.
//   - Path B (n_tokens > 4): 100% GPU-side expert-grouped, FP16 LUT (larger B_CHUNK=64..128),
//     2 tokens x 4 rows register tiling -> 2x Codes reuse + 4x LUT reuse!
// ============================================================================

template<int M_STAGES>
static __global__ void wrlut_mmid_build_lut_shared_kernel(
    const float  * __restrict__ X,
    const __half * __restrict__ C16,
    float        * __restrict__ T,
    int G, int s1_stride2)
{
    const int g2   = blockIdx.x;
    const int tok  = blockIdx.y;
    const int lane = threadIdx.x;
    const int grp  = g2 * 2 + (lane >> 4);
    const int k    = lane & 15;
    const int G2   = G >> 1;
    const int P2   = M_STAGES * G2;

    const float4 x4 = *reinterpret_cast<const float4 *>(X + (size_t)tok * s1_stride2 + grp * 4);
    float * T_tok = T + (size_t)tok * P2 * 32;
    #pragma unroll
    for (int st = 0; st < M_STAGES; ++st) {
        const int p = st * G + grp;
        const int q = st * G2 + g2;
        const __half2 * c2 = reinterpret_cast<const __half2 *>(C16 + ((size_t)p * 16 + k) * 4);
        const float2 c01 = __half22float2(c2[0]);
        const float2 c23 = __half22float2(c2[1]);
        T_tok[(size_t)q * 32 + lane] = c01.x * x4.x + c01.y * x4.y + c23.x * x4.z + c23.y * x4.w;
    }
}

template<int M_STAGES>
static __global__ void wrlut_mmid_build_lut_slot_kernel(
    const float   * __restrict__ X,
    const __half  * __restrict__ C16,
    const int32_t * __restrict__ ids,
    const int32_t * __restrict__ cid_map,
    float         * __restrict__ T,
    int G, int n_ids, int ne11, int E, int K_cb,
    int s1_stride1, int s1_stride2, int ids_stride0, int ids_stride1)
{
    const int g2   = blockIdx.x;
    const int slot = blockIdx.y;
    const int tok  = blockIdx.z;
    const int lane = threadIdx.x;
    const int grp  = g2 * 2 + (lane >> 4);
    const int k    = lane & 15;
    const int G2   = G >> 1;
    const int P    = M_STAGES * G;
    const int P2   = M_STAGES * G2;

    const int e = ids[(size_t)tok * ids_stride1 + (size_t)slot * ids_stride0];
    const int cid = cid_map ? cid_map[e] : ((K_cb == E) ? e : 0);
    const int s1_slot = (ne11 == 1) ? 0 : (slot % ne11);

    const float4 x4 = *reinterpret_cast<const float4 *>(X + (size_t)tok * s1_stride2 + (size_t)s1_slot * s1_stride1 + grp * 4);
    const __half * C_cb = C16 + (size_t)cid * P * 64;
    float * T_slot = T + (size_t)(tok * n_ids + slot) * P2 * 32;

    #pragma unroll
    for (int st = 0; st < M_STAGES; ++st) {
        const int p = st * G + grp;
        const int q = st * G2 + g2;
        const __half2 * c2 = reinterpret_cast<const __half2 *>(C_cb + ((size_t)p * 16 + k) * 4);
        const float2 c01 = __half22float2(c2[0]);
        const float2 c23 = __half22float2(c2[1]);
        T_slot[(size_t)q * 32 + lane] = c01.x * x4.x + c01.y * x4.y + c23.x * x4.z + c23.y * x4.w;
    }
}

// Path A V2: 4 rows/thread (128 rows/warp, 512 rows/block) -> 4x register reuse of LUT l0..l3!
static __global__ void wrlut_mmid_splitk_r4_kernel(
    const uint32_t * __restrict__ Codes,
    const float    * __restrict__ T,
    const float    * __restrict__ alpha,
    const int32_t  * __restrict__ ids,
    float          * __restrict__ Y,
    int m, int P8, int P2, int split_k, int n_ids, bool shared_lut,
    int ids_stride0, int ids_stride1, int d_stride1, int d_stride2)
{
    const int wid      = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int base_row = (blockIdx.x * 4 + wid) * 128 + lane;
    const int r0 = base_row;
    const int r1 = base_row + 32;
    const int r2 = base_row + 64;
    const int r3 = base_row + 96;
    const int sr0 = min(r0, m - 1);
    const int sr1 = min(r1, m - 1);
    const int sr2 = min(r2, m - 1);
    const int sr3 = min(r3, m - 1);

    const int sk       = blockIdx.y;
    const int pair_idx = blockIdx.z;
    const int tok      = pair_idx / n_ids;
    const int slot     = pair_idx - tok * n_ids;

    const int e = ids[(size_t)tok * ids_stride1 + (size_t)slot * ids_stride0];
    const uint32_t * C_e   = Codes + (size_t)e * P8 * m;
    const float    * T_use = T + (size_t)(shared_lut ? tok : pair_idx) * P2 * 32;

    const int chunk = (P8 + split_k - 1) / split_k;
    const int s0    = sk * chunk;
    const int s1    = min(P8, s0 + chunk);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int s = s0; s < s1; ++s) {
        const size_t c_base = (size_t)s * m;
        const uint32_t pk0 = C_e[c_base + sr0];
        const uint32_t pk1 = C_e[c_base + sr1];
        const uint32_t pk2 = C_e[c_base + sr2];
        const uint32_t pk3 = C_e[c_base + sr3];

        const float * Tb = T_use + (size_t)(s * 4) * 32 + lane;
        const float l0 = Tb[0 * 32];
        const float l1 = Tb[1 * 32];
        const float l2 = Tb[2 * 32];
        const float l3 = Tb[3 * 32];

        #define ACC_PK(acc, pk) \
            acc += __shfl_sync(0xffffffffu, l0, (pk      ) & 15); \
            acc += __shfl_sync(0xffffffffu, l0, 16 + ((pk >>  4) & 15)); \
            acc += __shfl_sync(0xffffffffu, l1, (pk >>  8) & 15); \
            acc += __shfl_sync(0xffffffffu, l1, 16 + ((pk >> 12) & 15)); \
            acc += __shfl_sync(0xffffffffu, l2, (pk >> 16) & 15); \
            acc += __shfl_sync(0xffffffffu, l2, 16 + ((pk >> 20) & 15)); \
            acc += __shfl_sync(0xffffffffu, l3, (pk >> 24) & 15); \
            acc += __shfl_sync(0xffffffffu, l3, 16 + ((pk >> 28) & 15));

        ACC_PK(acc0, pk0)
        ACC_PK(acc1, pk1)
        ACC_PK(acc2, pk2)
        ACC_PK(acc3, pk3)
        #undef ACC_PK
    }

    const float * alp_e = alpha + (size_t)e * m;
    float * y_base = Y + (size_t)tok * d_stride2 + (size_t)slot * d_stride1;
    if (split_k == 1) {
        if (r0 < m) y_base[r0] = acc0 * alp_e[r0];
        if (r1 < m) y_base[r1] = acc1 * alp_e[r1];
        if (r2 < m) y_base[r2] = acc2 * alp_e[r2];
        if (r3 < m) y_base[r3] = acc3 * alp_e[r3];
    } else {
        if (r0 < m) atomicAdd(&y_base[r0], acc0 * alp_e[r0]);
        if (r1 < m) atomicAdd(&y_base[r1], acc1 * alp_e[r1]);
        if (r2 < m) atomicAdd(&y_base[r2], acc2 * alp_e[r2]);
        if (r3 < m) atomicAdd(&y_base[r3], acc3 * alp_e[r3]);
    }
}

static __global__ void wrlut_zero_dst_strided_kernel(
    float * __restrict__ Y, int m, int n_ids, int n_tokens, int d_stride1, int d_stride2)
{
    const int row  = blockIdx.x * blockDim.x + threadIdx.x;
    const int slot = blockIdx.y;
    const int tok  = blockIdx.z;
    if (row < m) {
        Y[(size_t)tok * d_stride2 + (size_t)slot * d_stride1 + row] = 0.0f;
    }
}

// --- Path B V2 (n_tokens > 4, Prefill): GPU-side Expert-Grouped with FP16 LUT + 4-row x 2-tok Tiling ---

static __global__ void wrlut_mmid_hist_kernel(
    const int32_t * __restrict__ ids,
    int32_t       * __restrict__ counts,
    int t0, int chunk_B, int n_ids, int ids_stride0, int ids_stride1)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int N = chunk_B * n_ids;
    if (idx < N) {
        const int dt   = idx / n_ids;
        const int slot = idx - dt * n_ids;
        const int e = ids[(size_t)(t0 + dt) * ids_stride1 + (size_t)slot * ids_stride0];
        atomicAdd(&counts[e], 1);
    }
}

static __global__ void wrlut_mmid_scan_kernel(
    const int32_t * __restrict__ counts,
    int32_t       * __restrict__ exp_off,
    int32_t       * __restrict__ exp_cur,
    int E)
{
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        int sum = 0;
        for (int e = 0; e < E; ++e) {
            const int c = counts[e];
            exp_off[e] = sum;
            exp_cur[e] = sum;
            sum += c;
        }
        exp_off[E] = sum;
    }
}

static __global__ void wrlut_mmid_scatter_kernel(
    const int32_t * __restrict__ ids,
    int32_t       * __restrict__ exp_cur,
    int32_t       * __restrict__ sorted_ts,
    int32_t       * __restrict__ sorted_exp,
    int t0, int chunk_B, int n_ids, int ids_stride0, int ids_stride1)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int N = chunk_B * n_ids;
    if (idx < N) {
        const int dt   = idx / n_ids;
        const int slot = idx - dt * n_ids;
        const int e = ids[(size_t)(t0 + dt) * ids_stride1 + (size_t)slot * ids_stride0];
        const int pos = atomicAdd(&exp_cur[e], 1);
        sorted_ts[pos]  = (dt << 16) | slot;
        sorted_exp[pos] = e;
    }
}

template<int M_STAGES>
static __global__ void wrlut_mmid_build_lut_h16_shared_kernel(
    const float  * __restrict__ X,
    const __half * __restrict__ C16,
    __half       * __restrict__ T_h,
    int G, int s1_stride2)
{
    const int g2   = blockIdx.x;
    const int tok  = blockIdx.y;
    const int lane = threadIdx.x;
    const int grp  = g2 * 2 + (lane >> 4);
    const int k    = lane & 15;
    const int G2   = G >> 1;
    const int P2   = M_STAGES * G2;

    const float4 x4 = *reinterpret_cast<const float4 *>(X + (size_t)tok * s1_stride2 + grp * 4);
    __half * T_tok = T_h + (size_t)tok * P2 * 32;
    #pragma unroll
    for (int st = 0; st < M_STAGES; ++st) {
        const int p = st * G + grp;
        const int q = st * G2 + g2;
        const __half2 * c2 = reinterpret_cast<const __half2 *>(C16 + ((size_t)p * 16 + k) * 4);
        const float2 c01 = __half22float2(c2[0]);
        const float2 c23 = __half22float2(c2[1]);
        T_tok[(size_t)q * 32 + lane] = __float2half_rn(c01.x * x4.x + c01.y * x4.y + c23.x * x4.z + c23.y * x4.w);
    }
}

template<int M_STAGES>
static __global__ void wrlut_mmid_build_lut_h16_sorted_kernel(
    const float   * __restrict__ X,
    const __half  * __restrict__ C16,
    const int32_t * __restrict__ sorted_ts,
    const int32_t * __restrict__ sorted_exp,
    const int32_t * __restrict__ cid_map,
    __half        * __restrict__ T_h,
    int t0, int G, int ne11, int E, int K_cb, int s1_stride1, int s1_stride2)
{
    const int g2   = blockIdx.x;
    const int pos  = blockIdx.y;
    const int lane = threadIdx.x;
    const int grp  = g2 * 2 + (lane >> 4);
    const int k    = lane & 15;
    const int G2   = G >> 1;
    const int P    = M_STAGES * G;
    const int P2   = M_STAGES * G2;

    const int ts   = sorted_ts[pos];
    const int dt   = ts >> 16;
    const int slot = ts & 0xffff;
    const int e    = sorted_exp[pos];
    const int cid  = cid_map ? cid_map[e] : ((K_cb == E) ? e : 0);
    const int s1_slot = (ne11 == 1) ? 0 : (slot % ne11);

    const float4 x4 = *reinterpret_cast<const float4 *>(X + (size_t)(t0 + dt) * s1_stride2 + (size_t)s1_slot * s1_stride1 + grp * 4);
    const __half * C_cb = C16 + (size_t)cid * P * 64;
    __half * T_pos = T_h + (size_t)pos * P2 * 32;

    #pragma unroll
    for (int st = 0; st < M_STAGES; ++st) {
        const int p = st * G + grp;
        const int q = st * G2 + g2;
        const __half2 * c2 = reinterpret_cast<const __half2 *>(C_cb + ((size_t)p * 16 + k) * 4);
        const float2 c01 = __half22float2(c2[0]);
        const float2 c23 = __half22float2(c2[1]);
        T_pos[(size_t)q * 32 + lane] = __float2half_rn(c01.x * x4.x + c01.y * x4.y + c23.x * x4.z + c23.y * x4.w);
    }
}

// 4 rows/thread x up to 4 tokens/tile -> 4x LUT reuse AND up to 4x Codes reuse!
static __global__ void wrlut_mmid_grouped_r4_kernel(
    const uint32_t * __restrict__ Codes,
    const __half   * __restrict__ T_h,
    const float    * __restrict__ alpha,
    const int32_t  * __restrict__ exp_off,
    const int32_t  * __restrict__ sorted_ts,
    float          * __restrict__ Y,
    int t0, int m, int P8, int P2, bool shared_lut, int d_stride1, int d_stride2)
{
    const int e = blockIdx.z;
    const int start = exp_off[e];
    const int end   = exp_off[e + 1];
    if (start >= end) return;

    const int wid      = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int base_row = (blockIdx.x * 4 + wid) * 128 + lane;
    const int r0 = base_row;
    const int r1 = base_row + 32;
    const int r2 = base_row + 64;
    const int r3 = base_row + 96;
    const int sr0 = min(r0, m - 1);
    const int sr1 = min(r1, m - 1);
    const int sr2 = min(r2, m - 1);
    const int sr3 = min(r3, m - 1);

    const uint32_t * C_e = Codes + (size_t)e * P8 * m;
    const float * alp_e  = alpha + (size_t)e * m;
    const float a0 = alp_e[sr0], a1 = alp_e[sr1], a2 = alp_e[sr2], a3 = alp_e[sr3];

    for (int p = start; p < end; p += 2) {
        const int cnt = min(2, end - p);
        const int ts0 = sorted_ts[p];
        const int dt0 = ts0 >> 16;
        const int sl0 = ts0 & 0xffff;
        const __half * T0 = T_h + (size_t)(shared_lut ? dt0 : p) * P2 * 32 + lane;

        int dt1 = 0, sl1 = 0;
        const __half * T1 = T0;
        if (cnt > 1) {
            const int ts1 = sorted_ts[p + 1];
            dt1 = ts1 >> 16;
            sl1 = ts1 & 0xffff;
            T1 = T_h + (size_t)(shared_lut ? dt1 : (p + 1)) * P2 * 32 + lane;
        }

        float acc00 = 0.0f, acc01 = 0.0f, acc02 = 0.0f, acc03 = 0.0f;
        float acc10 = 0.0f, acc11 = 0.0f, acc12 = 0.0f, acc13 = 0.0f;

        for (int s = 0; s < P8; ++s) {
            const size_t c_base = (size_t)s * m;
            const uint32_t pk0 = C_e[c_base + sr0];
            const uint32_t pk1 = C_e[c_base + sr1];
            const uint32_t pk2 = C_e[c_base + sr2];
            const uint32_t pk3 = C_e[c_base + sr3];
            const size_t t_off = (size_t)(s * 4) * 32;

            {
                const __half * Tb = T0 + t_off;
                const float l0 = __half2float(Tb[0 * 32]);
                const float l1 = __half2float(Tb[1 * 32]);
                const float l2 = __half2float(Tb[2 * 32]);
                const float l3 = __half2float(Tb[3 * 32]);
                #define ACC_PK(acc, pk) \
                    acc += __shfl_sync(0xffffffffu, l0, (pk      ) & 15) \
                         + __shfl_sync(0xffffffffu, l0, 16 + ((pk >>  4) & 15)) \
                         + __shfl_sync(0xffffffffu, l1, (pk >>  8) & 15) \
                         + __shfl_sync(0xffffffffu, l1, 16 + ((pk >> 12) & 15)) \
                         + __shfl_sync(0xffffffffu, l2, (pk >> 16) & 15) \
                         + __shfl_sync(0xffffffffu, l2, 16 + ((pk >> 20) & 15)) \
                         + __shfl_sync(0xffffffffu, l3, (pk >> 24) & 15) \
                         + __shfl_sync(0xffffffffu, l3, 16 + ((pk >> 28) & 15));
                ACC_PK(acc00, pk0)
                ACC_PK(acc01, pk1)
                ACC_PK(acc02, pk2)
                ACC_PK(acc03, pk3)
                #undef ACC_PK
            }
            if (cnt > 1) {
                const __half * Tb = T1 + t_off;
                const float l0 = __half2float(Tb[0 * 32]);
                const float l1 = __half2float(Tb[1 * 32]);
                const float l2 = __half2float(Tb[2 * 32]);
                const float l3 = __half2float(Tb[3 * 32]);
                #define ACC_PK(acc, pk) \
                    acc += __shfl_sync(0xffffffffu, l0, (pk      ) & 15) \
                         + __shfl_sync(0xffffffffu, l0, 16 + ((pk >>  4) & 15)) \
                         + __shfl_sync(0xffffffffu, l1, (pk >>  8) & 15) \
                         + __shfl_sync(0xffffffffu, l1, 16 + ((pk >> 12) & 15)) \
                         + __shfl_sync(0xffffffffu, l2, (pk >> 16) & 15) \
                         + __shfl_sync(0xffffffffu, l2, 16 + ((pk >> 20) & 15)) \
                         + __shfl_sync(0xffffffffu, l3, (pk >> 24) & 15) \
                         + __shfl_sync(0xffffffffu, l3, 16 + ((pk >> 28) & 15));
                ACC_PK(acc10, pk0)
                ACC_PK(acc11, pk1)
                ACC_PK(acc12, pk2)
                ACC_PK(acc13, pk3)
                #undef ACC_PK
            }
        }

        float * y0 = Y + (size_t)(t0 + dt0) * d_stride2 + (size_t)sl0 * d_stride1;
        if (r0 < m) y0[r0] = acc00 * a0;
        if (r1 < m) y0[r1] = acc01 * a1;
        if (r2 < m) y0[r2] = acc02 * a2;
        if (r3 < m) y0[r3] = acc03 * a3;
        if (cnt > 1) {
            float * y1 = Y + (size_t)(t0 + dt1) * d_stride2 + (size_t)sl1 * d_stride1;
            if (r0 < m) y1[r0] = acc10 * a0;
            if (r1 < m) y1[r1] = acc11 * a1;
            if (r2 < m) y1[r2] = acc12 * a2;
            if (r3 < m) y1[r3] = acc13 * a3;
        }
    }
}

// ============================================================================
// WR-LUT V4: 3D MoE kernels (GGML_OP_MUL_MAT_ID, optionally fused gate + up + GLU)
//
// Decode (few tokens): every block builds its slice of the FP32 LUT in shared memory and looks all codes up
//   from there. No LUT in global memory, no memset and no atomics.
// Prefill (many tokens): (token, slot) pairs are grouped by expert on the GPU. The weights are dequantized straight
//   into the registers of the "A" fragment of mma.sync.aligned.m16n8k16, so they never touch global or shared memory.
//
// K permutation used by the prefill kernel: the A fragment gives thread q = lane % 4 the columns {2q, 2q+1} and
//   {8+2q, 8+2q+1}. GEMM is invariant to a permutation of K that is applied to both operands, so these are mapped to
//   the 4 consecutive weights {4q .. 4q+3}, i.e. to exactly one 64 bit codebook entry per stage.
//
// Everything runs on ctx.stream() without host synchronization, so it can be captured into CUDA graphs.
// ============================================================================

struct wrlut_moe_mat {
    const uint32_t * codes;
    const __half   * cb;
    const float    * alpha;
    const int32_t  * cid;
    int              cb_per_expert; // no cid map, but one codebook per expert

    __device__ __forceinline__ const __half * codebook(const int e, const size_t cb_size) const {
        const int c = cid ? cid[e] : (cb_per_expert ? e : 0);
        return cb + (size_t) c * cb_size;
    }
};

struct wrlut_moe_args {
    wrlut_moe_mat   w[2]; // 0: the only matrix or "up", 1: "gate"
    const float   * x;
    const int32_t * ids;
    float         * dst;
    int n, m, E;
    int ne11, n_ids, n_tokens;
    int x_stride1, x_stride2;
    int ids_stride0, ids_stride1;
    int d_stride1, d_stride2;
    ggml_glu_op glu_op;
    float       glu_limit;
};

// --------------------------------- grouping of the (token, slot) pairs by expert ---------------------------------

static constexpr int WRLUT_MOE_MAX_EXPERTS = 1024;

// Counting sort in one block: histogram, prefix sum and cursors all live in shared memory.
static __global__ void wrlut_moe_group_kernel(
    const int32_t * __restrict__ ids, int32_t * __restrict__ exp_off, int32_t * __restrict__ sorted_ts,
    const int E, const int n_ids, const int n_tokens, const int ids_stride0, const int ids_stride1)
{
    __shared__ int s_a[WRLUT_MOE_MAX_EXPERTS];
    __shared__ int s_b[WRLUT_MOE_MAX_EXPERTS];

    const int tid = threadIdx.x;
    const int bs  = blockDim.x;
    const int N   = n_ids * n_tokens;

    for (int e = tid; e < E; e += bs) {
        s_a[e] = 0;
    }
    __syncthreads();
    for (int i = tid; i < N; i += bs) {
        const int t = i / n_ids;
        atomicAdd(&s_a[ids[(size_t) t * ids_stride1 + (size_t) (i - t * n_ids) * ids_stride0]], 1);
    }
    __syncthreads();

    int * src = s_a;
    int * dst = s_b;
    for (int d = 1; d < E; d <<= 1) {
        for (int e = tid; e < E; e += bs) {
            dst[e] = src[e] + (e >= d ? src[e - d] : 0);
        }
        __syncthreads();
        int * tmp = src; src = dst; dst = tmp;
    }

    // src: inclusive prefix sum, dst: becomes the write cursors
    for (int e = tid; e < E; e += bs) {
        const int off = e > 0 ? src[e - 1] : 0;
        dst[e]     = off;
        exp_off[e] = off;
    }
    if (tid == 0) {
        exp_off[E] = N;
    }
    __syncthreads();
    for (int i = tid; i < N; i += bs) {
        const int t    = i / n_ids;
        const int slot = i - t * n_ids;
        const int pos  = atomicAdd(&dst[ids[(size_t) t * ids_stride1 + (size_t) slot * ids_stride0]], 1);
        sorted_ts[pos] = (t << 16) | slot;
    }
}

// --------------------------------- prefill: dequant into MMA registers ---------------------------------

static constexpr int WRLUT_TC_ROWS    = 256;                               // rows per block
template <int NW> struct wrlut_tc_geom {
    static constexpr int THREADS = NW == 1 ? 128 : 256;
    static constexpr int SUB     = WRLUT_TC_ROWS / (THREADS / 32 * 16);    // 16 row tiles per warp
};
static constexpr int WRLUT_TC_COLS    = 64;                                    // columns per shared memory chunk
static constexpr int WRLUT_TC_GROUPS  = WRLUT_TC_COLS / 4;
static constexpr int WRLUT_TC_MAX_TOK = 64;                                // tokens per dequantization

static __device__ __forceinline__ void wrlut_mma_m16n8k16(float * c, const uint32_t * a, const uint32_t * b) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    GGML_UNUSED_VARS(c, a, b);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ >= 800
}

static __device__ __forceinline__ uint32_t wrlut_hadd2(const uint32_t a, const uint32_t b) {
    const __half2 r = __hadd2(reinterpret_cast<const __half2 &>(a), reinterpret_cast<const __half2 &>(b));
    return reinterpret_cast<const uint32_t &>(r);
}

// NT: number of 8 token tiles, NW: 1 = plain matmul, 2 = up + gate + GLU
template <int M, int NW, int NT>
static __device__ __forceinline__ void wrlut_moe_tc_process(
    const wrlut_moe_args & a, const int32_t * __restrict__ sorted_ts, const int e, const int p0, const int cnt,
    uint2 * __restrict__ s_cb, uint2 * __restrict__ s_x, uint32_t * __restrict__ s_pk, int * __restrict__ s_xoff)
{
    constexpr int THREADS  = wrlut_tc_geom<NW>::THREADS;
    constexpr int SUB      = wrlut_tc_geom<NW>::SUB;
    constexpr int CB_UNITS = NW * M * WRLUT_TC_GROUPS * 8;                                 // in uint4
    constexpr int X_UNITS  = NT * 8 * WRLUT_TC_GROUPS;                                     // in float4
    constexpr int CB_PT    = (CB_UNITS + THREADS - 1) / THREADS;
    constexpr int X_PT     = (X_UNITS  + THREADS - 1) / THREADS;
    constexpr int CB_STAGE = WRLUT_TC_GROUPS * 8;                                          // uint4 per stage
    constexpr int PK_WORDS = WRLUT_TC_GROUPS / 8;                                          // code words per row, stage and chunk
    constexpr int PK_ROW4  = WRLUT_TC_ROWS / 4;                                            // uint4 per word column
    constexpr int PK_UNITS = NW * M * PK_WORDS * PK_ROW4;                                  // in uint4
    constexpr int PK_PT    = (PK_UNITS + THREADS - 1) / THREADS;

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int q    = lane & 3;
    const uint32_t rot = (q * 4 + 29) & 31;
    const int G    = a.n / 4;
    const int G8   = G / 8;
    const int P8   = G8 * M;
    const int m    = a.m;

    // token offsets, -1 for the padding of the last tile
    if (tid < NT * 8) {
        int off = -1;
        if (tid < cnt) {
            const int ts = sorted_ts[p0 + tid];
            const int t  = ts >> 16;
            const int s  = ts & 0xffff;
            off = t * a.x_stride2 + (a.ne11 == 1 ? 0 : (s % a.ne11)) * a.x_stride1;
        }
        s_xoff[tid] = off;
    }
    __syncthreads();

    int xoff[X_PT];
#pragma unroll
    for (int i = 0; i < X_PT; ++i) {
        const int u = tid + i * THREADS;
        xoff[i] = u < X_UNITS ? s_xoff[u / WRLUT_TC_GROUPS] : -1;
    }

    const uint32_t * codes[NW];
    const uint4    * cb[NW];
#pragma unroll
    for (int w = 0; w < NW; ++w) {
        codes[w] = a.w[w].codes + (size_t) e * P8 * m;
        cb[w]    = reinterpret_cast<const uint4 *>(a.w[w].codebook(e, (size_t) G * M * 64));
    }

    // first row of this lane within the block / matrix, the others follow with a stride of 8
    const int row_b = (tid >> 5) * SUB * 16 + gid;
    const int row0  = blockIdx.x * WRLUT_TC_ROWS + row_b;

    float acc[NW][SUB][NT][4];
#pragma unroll
    for (int w = 0; w < NW; ++w) {
#pragma unroll
        for (int sub = 0; sub < SUB; ++sub) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                acc[w][sub][t][0] = acc[w][sub][t][1] = acc[w][sub][t][2] = acc[w][sub][t][3] = 0.0f;
            }
        }
    }

    uint4 rc[CB_PT];
    uint2 rx[X_PT];
    uint4 rp[PK_PT];

    // The next chunk is fetched into registers before the current one is processed, which hides the latency.
    const auto fetch = [&](const int c) {
#pragma unroll
        for (int i = 0; i < CB_PT; ++i) {
            const int u = tid + i * THREADS;
            if (u < CB_UNITS) {
                const int stw = u / CB_STAGE;
                const int w   = NW == 1 ? 0 : stw / M;
                const int st  = NW == 1 ? stw : stw % M;
                // Entry k of group g is stored at k ^ 4 * (g % 4): the 4 groups that a warp reads at once then use
                // different banks for equal codes. In units of 2 entries this is an XOR with 2 * (g % 4).
                const int us  = u % CB_STAGE;
                rc[i] = cb[w][((size_t) st * G + c * WRLUT_TC_GROUPS) * 8 + (us ^ (((us >> 3) & 3) << 1))];
            }
        }
#pragma unroll
        for (int i = 0; i < PK_PT; ++i) {
            const int u = tid + i * THREADS;
            if (u < PK_UNITS) {
                const int col = u / PK_ROW4; // [w][st][word]
                const int wd  = col % PK_WORDS;
                const int stw = col / PK_WORDS;
                const int w   = NW == 1 ? 0 : stw / M;
                const int st  = NW == 1 ? stw : stw % M;
                rp[i] = *reinterpret_cast<const uint4 *>(
                    codes[w] + (size_t) (st * G8 + c * PK_WORDS + wd) * m + blockIdx.x * WRLUT_TC_ROWS + (u % PK_ROW4) * 4);
            }
        }
#pragma unroll
        for (int i = 0; i < X_PT; ++i) {
            const int u = tid + i * THREADS;
            rx[i] = make_uint2(0, 0);
            if (xoff[i] >= 0) {
                const float4  v = *reinterpret_cast<const float4 *>(a.x + xoff[i] + c * WRLUT_TC_COLS + (u % WRLUT_TC_GROUPS) * 4);
                const __half2 lo = __floats2half2_rn(v.x, v.y);
                const __half2 hi = __floats2half2_rn(v.z, v.w);
                rx[i] = make_uint2(reinterpret_cast<const uint32_t &>(lo), reinterpret_cast<const uint32_t &>(hi));
            }
        }
    };

    const int n_chunks = a.n / WRLUT_TC_COLS;
    fetch(0);

    for (int c = 0; c < n_chunks; ++c) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < CB_PT; ++i) {
            const int u = tid + i * THREADS;
            if (u < CB_UNITS) {
                reinterpret_cast<uint4 *>(s_cb)[u] = rc[i];
            }
        }
#pragma unroll
        for (int i = 0; i < PK_PT; ++i) {
            const int u = tid + i * THREADS;
            if (u < PK_UNITS) {
                reinterpret_cast<uint4 *>(s_pk)[u] = rp[i];
            }
        }
#pragma unroll
        for (int i = 0; i < X_PT; ++i) {
            const int u = tid + i * THREADS;
            if (u < X_UNITS) {
                s_x[u] = rx[i];
            }
        }
        __syncthreads();
        if (c + 1 < n_chunks) {
            fetch(c + 1);
        }

#pragma unroll
        for (int wd = 0; wd < WRLUT_TC_GROUPS / 8; ++wd) {
            uint32_t pk[NW][SUB][2][M];
#pragma unroll
            for (int w = 0; w < NW; ++w) {
#pragma unroll
                for (int st = 0; st < M; ++st) {
                    const uint32_t * cs = s_pk + ((w * M + st) * PK_WORDS + wd) * WRLUT_TC_ROWS;
#pragma unroll
                    for (int sub = 0; sub < SUB; ++sub) {
                        // rotate so that the codes of groups q and q + 4 land at bits 3 and 19: byte offsets of 64 bit entries
                        const uint32_t c0 = cs[row_b + sub * 16];
                        const uint32_t c1 = cs[row_b + sub * 16 + 8];
                        pk[w][sub][0][st] = __funnelshift_r(c0, c0, rot);
                        pk[w][sub][1][st] = __funnelshift_r(c1, c1, rot);
                    }
                }
            }

#pragma unroll
            for (int hi = 0; hi < 2; ++hi) {
                const int g = wd * 8 + hi * 4 + q; // 4 weight group within the chunk

                uint2 b[NT];
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    b[t] = s_x[(t * 8 + gid) * WRLUT_TC_GROUPS + g];
                }

#pragma unroll
                for (int w = 0; w < NW; ++w) {
#pragma unroll
                    for (int sub = 0; sub < SUB; ++sub) {
                        uint32_t af[4];
#pragma unroll
                        for (int h = 0; h < 2; ++h) {
#pragma unroll
                            for (int st = 0; st < M; ++st) {
                                const uint32_t off = ((pk[w][sub][h][st] >> (hi * 16)) & 0x78) ^ (q * (128 + 32));
                                const uint2    v   = *reinterpret_cast<const uint2 *>(
                                    reinterpret_cast<const char *>(s_cb + ((w * M + st) * WRLUT_TC_GROUPS + wd * 8 + hi * 4) * 16) + off);
                                af[h]     = st == 0 ? v.x : wrlut_hadd2(af[h],     v.x);
                                af[h + 2] = st == 0 ? v.y : wrlut_hadd2(af[h + 2], v.y);
                            }
                        }
#pragma unroll
                        for (int t = 0; t < NT; ++t) {
                            wrlut_mma_m16n8k16(acc[w][sub][t], af, reinterpret_cast<const uint32_t *>(&b[t]));
                        }
                    }
                }
            }
        }
    }

    // C fragment: rows {gid, gid + 8}, columns {2q, 2q + 1}
#pragma unroll
    for (int t = 0; t < NT; ++t) {
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int tok = t * 8 + q * 2 + k;
            if (tok >= cnt) {
                continue;
            }
            const int ts  = sorted_ts[p0 + tok];
            float *   out = a.dst + (size_t) (ts >> 16) * a.d_stride2 + (size_t) (ts & 0xffff) * a.d_stride1;
#pragma unroll
            for (int sub = 0; sub < SUB; ++sub) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int r = row0 + sub * 16 + h * 8;
                    if (r < m) {
                        float v = acc[0][sub][t][h * 2 + k] * a.w[0].alpha[(size_t) e * m + r];
                        if constexpr (NW == 2) {
                            const float gate = acc[1][sub][t][h * 2 + k] * a.w[1].alpha[(size_t) e * m + r];
                            v = ggml_cuda_op_glu_single(a.glu_op, gate, v, a.glu_limit);
                        }
                        out[r] = v;
                    }
                }
            }
        }
    }
    __syncthreads();
}

// one block per (256 rows, expert)
template <int M, int NW>
static __global__ void wrlut_moe_tc_kernel(
    const wrlut_moe_args a, const int32_t * __restrict__ exp_off, const int32_t * __restrict__ sorted_ts)
{
    const int e     = blockIdx.y;
    const int start = exp_off[e];
    const int end   = exp_off[e + 1];
    if (start >= end) {
        return;
    }

    __shared__ __align__(16) uint2 s_cb[NW * M * WRLUT_TC_GROUPS * 16];
    __shared__ __align__(16) uint2 s_x[WRLUT_TC_MAX_TOK * WRLUT_TC_GROUPS];
    __shared__ __align__(16) uint32_t s_pk[NW * M * (WRLUT_TC_GROUPS / 8) * WRLUT_TC_ROWS];
    __shared__ int s_xoff[WRLUT_TC_MAX_TOK];

    for (int p = start; p < end;) {
        const int rem = end - p;
        if (rem > 32) {
            wrlut_moe_tc_process<M, NW, WRLUT_TC_MAX_TOK / 8>(a, sorted_ts, e, p, min(rem, WRLUT_TC_MAX_TOK), s_cb, s_x, s_pk, s_xoff);
            p += WRLUT_TC_MAX_TOK;
        } else if (rem > 16) {
            wrlut_moe_tc_process<M, NW, 4>(a, sorted_ts, e, p, min(rem, 32), s_cb, s_x, s_pk, s_xoff);
            p += 32;
        } else if (rem > 8) {
            wrlut_moe_tc_process<M, NW, 2>(a, sorted_ts, e, p, rem, s_cb, s_x, s_pk, s_xoff);
            p += 16;
        } else {
            wrlut_moe_tc_process<M, NW, 1>(a, sorted_ts, e, p, rem, s_cb, s_x, s_pk, s_xoff);
            p += 8;
        }
    }
}

// --------------------------------- decode: shared memory LUT ---------------------------------

static constexpr int WRLUT_SM_ROWS   = 256; // rows per block = threads per block
static constexpr int WRLUT_SM_GROUPS = 64;  // 4 weight groups per column split, i.e. 256 columns

// One block per (256 rows, column split and matrix, pair). If there is only one column split of one matrix then the
// result is written directly, otherwise the partial sums go to part[w][pair][split][row].
template <int M>
static __global__ void wrlut_moe_sm_kernel(
    const wrlut_moe_args a, float * __restrict__ part, const int n_split, const int nw)
{
    constexpr int GS = WRLUT_SM_GROUPS;
    __shared__ float s_T[M * GS][16];

    const int tid  = threadIdx.x;
    const int sk   = blockIdx.y / nw;
    const int iw   = blockIdx.y % nw;
    const int pair = blockIdx.z;
    const int tok  = pair / a.n_ids;
    const int slot = pair - tok * a.n_ids;

    const int G   = a.n / 4;
    const int G8  = G / 8;
    const int m   = a.m;
    const int row = blockIdx.x * WRLUT_SM_ROWS + tid;
    const int rc  = min(row, m - 1);

    const wrlut_moe_mat w = a.w[iw];

    const int        e     = a.ids[(size_t) tok * a.ids_stride1 + (size_t) slot * a.ids_stride0];
    const uint32_t * codes = w.codes + (size_t) e * (G8 * M) * m + (size_t) (sk * (GS / 8)) * m + rc;

    const auto fetch = [&](uint32_t * pk, const int st) {
#pragma unroll
        for (int i = 0; i < GS / 8; ++i) {
            pk[i] = codes[(size_t) (st * G8 + i) * m];
        }
    };

    // the codes of the next stage are always in flight while the LUT is built or the current stage is processed
    uint32_t pk_next[GS / 8];
    fetch(pk_next, 0);

    const float * x  = a.x + (size_t) tok * a.x_stride2 + (size_t) (a.ne11 == 1 ? 0 : (slot % a.ne11)) * a.x_stride1 + sk * GS * 4;
    const uint2 * cb = reinterpret_cast<const uint2 *>(w.codebook(e, (size_t) G * M * 64)) + sk * GS * 16;
#pragma unroll
    for (int gg = 0; gg < GS / (WRLUT_SM_ROWS / 16); ++gg) {
        const int    g  = gg * (WRLUT_SM_ROWS / 16) + (tid >> 4);
        const int    k  = tid & 15;
        const float4 xv = *reinterpret_cast<const float4 *>(x + g * 4);
#pragma unroll
        for (int st = 0; st < M; ++st) {
            const uint2  c   = cb[(size_t) (st * G + g) * 16 + k];
            const float2 c01 = __half22float2(reinterpret_cast<const __half2 &>(c.x));
            const float2 c23 = __half22float2(reinterpret_cast<const __half2 &>(c.y));
            s_T[st * GS + g][k] = c01.x * xv.x + c01.y * xv.y + c23.x * xv.z + c23.y * xv.w;
        }
    }
    __syncthreads();

    float acc = 0.0f;
#pragma unroll
    for (int st = 0; st < M; ++st) {
        uint32_t pk[GS / 8];
#pragma unroll
        for (int i = 0; i < GS / 8; ++i) {
            pk[i] = pk_next[i];
        }
        if (st + 1 < M) {
            fetch(pk_next, st + 1);
        }
#pragma unroll
        for (int i = 0; i < GS / 8; ++i) {
            const char * T = reinterpret_cast<const char *>(s_T[(st * (GS / 8) + i) * 8]);
            acc += *reinterpret_cast<const float *>(T + ((pk[i] << 2) & 0x3c));
#pragma unroll
            for (int u = 1; u < 8; ++u) {
                acc += *reinterpret_cast<const float *>(T + u * 64 + ((pk[i] >> (4 * u - 2)) & 0x3c));
            }
        }
    }

    if (row < m) {
        if (part) {
            part[((size_t) (iw * a.n_tokens * a.n_ids + pair) * n_split + sk) * m + row] = acc;
        } else {
            a.dst[(size_t) tok * a.d_stride2 + (size_t) slot * a.d_stride1 + row] = acc * w.alpha[(size_t) e * m + row];
        }
    }
}

template <int NW>
static __global__ void wrlut_moe_sm_reduce_kernel(
    const wrlut_moe_args a, const float * __restrict__ part, const int n_split)
{
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= a.m) {
        return;
    }
    const int slot  = blockIdx.y;
    const int tok   = blockIdx.z;
    const int pair  = tok * a.n_ids + slot;
    const int e     = a.ids[(size_t) tok * a.ids_stride1 + (size_t) slot * a.ids_stride0];

    float v[NW];
#pragma unroll
    for (int w = 0; w < NW; ++w) {
        const float * pw = part + (size_t) (w * a.n_tokens * a.n_ids + pair) * n_split * a.m + row;
        float sum = 0.0f;
        for (int k = 0; k < n_split; ++k) {
            sum += pw[(size_t) k * a.m];
        }
        v[w] = sum * a.w[w].alpha[(size_t) e * a.m + row];
    }
    if constexpr (NW == 2) {
        v[0] = ggml_cuda_op_glu_single(a.glu_op, v[1], v[0], a.glu_limit);
    }
    a.dst[(size_t) tok * a.d_stride2 + (size_t) slot * a.d_stride1 + row] = v[0];
}

// --------------------------------- dispatch ---------------------------------

// Up to this many tokens the shared memory LUT kernel is used, the measured break-even on sm_86.
static constexpr int WRLUT_MOE_MAX_SM_TOKENS = 32;

template <int M>
static void wrlut_moe_run_sm(ggml_backend_cuda_context & ctx, const wrlut_moe_args & a, const int nw) {
    cudaStream_t stream = ctx.stream();

    const int  n_split = a.n / (WRLUT_SM_GROUPS * 4);
    const int  pairs   = a.n_ids * a.n_tokens;
    const bool direct  = n_split == 1 && nw == 1;

    ggml_cuda_pool_alloc<float> part(ctx.pool());
    if (!direct) {
        part.alloc((size_t) nw * pairs * n_split * a.m);
    }

    const dim3 grid((a.m + WRLUT_SM_ROWS - 1) / WRLUT_SM_ROWS, n_split * nw, pairs);
    wrlut_moe_sm_kernel<M><<<grid, WRLUT_SM_ROWS, 0, stream>>>(a, direct ? nullptr : part.get(), n_split, nw);
    if (!direct) {
        const dim3 grid_r((a.m + 255) / 256, a.n_ids, a.n_tokens);
        if (nw == 2) {
            wrlut_moe_sm_reduce_kernel<2><<<grid_r, 256, 0, stream>>>(a, part.get(), n_split);
        } else {
            wrlut_moe_sm_reduce_kernel<1><<<grid_r, 256, 0, stream>>>(a, part.get(), n_split);
        }
    }
}

template <int M>
static void wrlut_moe_run_tc(ggml_backend_cuda_context & ctx, const wrlut_moe_args & a, const int nw) {
    cudaStream_t stream = ctx.stream();

    ggml_cuda_pool_alloc<int32_t> exp_off(ctx.pool(), (size_t) a.E + 1);
    ggml_cuda_pool_alloc<int32_t> sorted_ts(ctx.pool(), (size_t) a.n_ids * a.n_tokens);

    wrlut_moe_group_kernel<<<1, 1024, 0, stream>>>(
        a.ids, exp_off.get(), sorted_ts.get(), a.E, a.n_ids, a.n_tokens, a.ids_stride0, a.ids_stride1);

    const dim3 grid((a.m + WRLUT_TC_ROWS - 1) / WRLUT_TC_ROWS, a.E);
    if (nw == 2) {
        wrlut_moe_tc_kernel<M, 2><<<grid, wrlut_tc_geom<2>::THREADS, 0, stream>>>(a, exp_off.get(), sorted_ts.get());
    } else {
        wrlut_moe_tc_kernel<M, 1><<<grid, wrlut_tc_geom<1>::THREADS, 0, stream>>>(a, exp_off.get(), sorted_ts.get());
    }
}

static bool wrlut_moe_tc_supported(const ggml_tensor * src0, const ggml_tensor * src1) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    return cc >= GGML_CUDA_CC_AMPERE && src0->ne[0] % WRLUT_TC_COLS == 0 && src0->ne[1] % WRLUT_TC_ROWS == 0 &&
        src0->ne[2] <= WRLUT_MOE_MAX_EXPERTS && src1->ne[2] < 32768;
}

static bool wrlut_moe_sm_supported(const ggml_tensor * src0) {
    return src0->ne[0] % (WRLUT_SM_GROUPS * 4) == 0;
}

static wrlut_moe_mat wrlut_moe_get_mat(const ggml_tensor * src0) {
    const auto * meta = static_cast<const ggml_wrlut_extra *>(src0->extra);
    GGML_ASSERT(meta != nullptr && meta->cb != nullptr && meta->alpha != nullptr);
    wrlut_moe_mat w;
    w.codes         = static_cast<const uint32_t *>(src0->data);
    w.cb            = static_cast<const __half *>(meta->cb->data);
    w.alpha         = static_cast<const float *>(meta->alpha->data);
    w.cid           = meta->cid ? static_cast<const int32_t *>(meta->cid->data) : nullptr;
    w.cb_per_expert = !meta->cid && src0->ne[2] > 1 && meta->cb->ne[3] == src0->ne[2];
    return w;
}

// returns false if no V4 kernel supports the shapes, glu == nullptr: plain matmul with weight up
static bool wrlut_moe_run(
    ggml_backend_cuda_context & ctx, const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu,
    const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst)
{
    const int  M      = static_cast<const ggml_wrlut_extra *>(up->extra)->M;
    const bool use_sm = wrlut_moe_sm_supported(up) &&
        (src1->ne[2] <= WRLUT_MOE_MAX_SM_TOKENS || !wrlut_moe_tc_supported(up, src1));
    if (!use_sm && !wrlut_moe_tc_supported(up, src1)) {
        return false;
    }

    wrlut_moe_args a = {};
    a.w[0]        = wrlut_moe_get_mat(up);
    a.x           = static_cast<const float *>(src1->data);
    a.ids         = static_cast<const int32_t *>(ids->data);
    a.dst         = static_cast<float *>(dst->data);
    a.n           = (int) up->ne[0];
    a.m           = (int) up->ne[1];
    a.E           = (int) up->ne[2];
    a.ne11        = (int) src1->ne[1];
    a.n_ids       = (int) ids->ne[0];
    a.n_tokens    = (int) src1->ne[2];
    a.x_stride1   = (int) (src1->nb[1] / sizeof(float));
    a.x_stride2   = (int) (src1->nb[2] / sizeof(float));
    a.ids_stride0 = (int) (ids->nb[0] / sizeof(int32_t));
    a.ids_stride1 = (int) (ids->nb[1] / sizeof(int32_t));
    a.d_stride1   = (int) (dst->nb[1] / sizeof(float));
    a.d_stride2   = (int) (dst->nb[2] / sizeof(float));

    int nw = 1;
    if (glu) {
        nw          = 2;
        a.w[1]      = wrlut_moe_get_mat(gate);
        a.glu_op    = ggml_get_glu_op(glu);
        a.glu_limit = ggml_get_op_params_f32(glu, 3);
    }

    switch (M) {
        case 2: use_sm ? wrlut_moe_run_sm<2>(ctx, a, nw) : wrlut_moe_run_tc<2>(ctx, a, nw); break;
        case 3: use_sm ? wrlut_moe_run_sm<3>(ctx, a, nw) : wrlut_moe_run_tc<3>(ctx, a, nw); break;
        case 4: use_sm ? wrlut_moe_run_sm<4>(ctx, a, nw) : wrlut_moe_run_tc<4>(ctx, a, nw); break;
        default: GGML_ABORT("fatal error");
    }
    return true;
}

// Batch size independent on purpose: graph_optimize has to make the same decision for every ubatch size.
bool ggml_cuda_wrlut_moe_glu_fusable(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu) {
    if (up->op != GGML_OP_MUL_MAT_ID || gate->op != GGML_OP_MUL_MAT_ID || glu->op != GGML_OP_GLU) {
        return false;
    }
    const ggml_tensor * wu = up->src[0];
    const ggml_tensor * wg = gate->src[0];
    if (!ggml_is_wrlut_type(wu->type) || wu->type != wg->type || !ggml_are_same_shape(wu, wg) || !wu->extra || !wg->extra) {
        return false;
    }
    if (up->src[1]->type != GGML_TYPE_F32 || glu->type != GGML_TYPE_F32) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    return cc >= GGML_CUDA_CC_AMPERE && wu->ne[0] % (WRLUT_SM_GROUPS * 4) == 0 && wu->ne[1] % WRLUT_TC_ROWS == 0 && wu->ne[2] <= WRLUT_MOE_MAX_EXPERTS && up->src[1]->ne[2] < 32768;
}

void ggml_cuda_op_mul_mat_id_wrlut_fused_glu(
    ggml_backend_cuda_context & ctx, const ggml_tensor * up, const ggml_tensor * gate, ggml_tensor * glu)
{
    const bool ok = wrlut_moe_run(ctx, up->src[0], gate->src[0], glu, up->src[1], up->src[2], glu);
    GGML_ASSERT(ok);
}

void ggml_cuda_op_mul_mat_id_wrlut(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0,
    const ggml_tensor * src1,
    const ggml_tensor * ids,
    ggml_tensor * dst)
{
    GGML_ASSERT(src0->extra != nullptr);
    GGML_ASSERT(src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32);

    const auto * meta = static_cast<const ggml_wrlut_extra *>(src0->extra);
    GGML_ASSERT(meta->cb != nullptr && meta->alpha != nullptr);

    const int M        = meta->M;
    const int n        = (int)src0->ne[0];
    const int m        = (int)src0->ne[1];
    const int E        = (int)src0->ne[2];
    const int ne11     = (int)src1->ne[1];
    const int n_tokens = (int)src1->ne[2];
    const int n_ids    = (int)ids->ne[0];
    const int K_cb     = (int)meta->cb->ne[3];
    GGML_ASSERT((n % 32) == 0 && (M >= 2 && M <= 4));
    GGML_ASSERT(n_tokens == (int)ids->ne[1] && n_tokens == (int)dst->ne[2] && n_ids == (int)dst->ne[1]);

    if (wrlut_moe_run(ctx, src0, nullptr, nullptr, src1, ids, dst)) {
        return;
    }
    // Fallback: V2 kernels, for architectures without mma.sync.aligned.m16n8k16 and unusual shapes.

    const int G  = n / 4;
    const int G2 = G / 2;
    const int P2 = (G * M) / 2;
    const int P8 = (G * M) / 8;

    const int s1_stride1  = (int)(src1->nb[1] / sizeof(float));
    const int s1_stride2  = (int)(src1->nb[2] / sizeof(float));
    const int ids_stride0 = (int)(ids->nb[0]  / sizeof(int32_t));
    const int ids_stride1 = (int)(ids->nb[1]  / sizeof(int32_t));
    const int d_stride1   = (int)(dst->nb[1]  / sizeof(float));
    const int d_stride2   = (int)(dst->nb[2]  / sizeof(float));

    const uint32_t * d_Codes = static_cast<const uint32_t *>(src0->data);
    const __half   * d_CB    = static_cast<const __half *>(meta->cb->data);
    const float    * d_alpha = static_cast<const float *>(meta->alpha->data);
    const int32_t  * d_cid   = meta->cid ? static_cast<const int32_t *>(meta->cid->data) : nullptr;
    const float    * d_X     = static_cast<const float *>(src1->data);
    const int32_t  * d_ids   = static_cast<const int32_t *>(ids->data);
    float          * d_Y     = static_cast<float *>(dst->data);

    cudaStream_t stream = ctx.stream();
    const bool shared_lut = (K_cb == 1 && ne11 == 1);

    if (n_tokens <= 4) {
        const int n_luts = shared_lut ? n_tokens : (n_tokens * n_ids);
        ggml_cuda_pool_alloc<float> d_T(ctx.pool(), (size_t)n_luts * P2 * 32);

        if (shared_lut) {
            if (M == 2)      wrlut_mmid_build_lut_shared_kernel<2><<<dim3(G2, n_tokens), 32, 0, stream>>>(d_X, d_CB, d_T.get(), G, s1_stride2);
            else if (M == 3) wrlut_mmid_build_lut_shared_kernel<3><<<dim3(G2, n_tokens), 32, 0, stream>>>(d_X, d_CB, d_T.get(), G, s1_stride2);
            else             wrlut_mmid_build_lut_shared_kernel<4><<<dim3(G2, n_tokens), 32, 0, stream>>>(d_X, d_CB, d_T.get(), G, s1_stride2);
        } else {
            if (M == 2)      wrlut_mmid_build_lut_slot_kernel<2><<<dim3(G2, n_ids, n_tokens), 32, 0, stream>>>(d_X, d_CB, d_ids, d_cid, d_T.get(), G, n_ids, ne11, E, K_cb, s1_stride1, s1_stride2, ids_stride0, ids_stride1);
            else if (M == 3) wrlut_mmid_build_lut_slot_kernel<3><<<dim3(G2, n_ids, n_tokens), 32, 0, stream>>>(d_X, d_CB, d_ids, d_cid, d_T.get(), G, n_ids, ne11, E, K_cb, s1_stride1, s1_stride2, ids_stride0, ids_stride1);
            else             wrlut_mmid_build_lut_slot_kernel<4><<<dim3(G2, n_ids, n_tokens), 32, 0, stream>>>(d_X, d_CB, d_ids, d_cid, d_T.get(), G, n_ids, ne11, E, K_cb, s1_stride1, s1_stride2, ids_stride0, ids_stride1);
        }

        const int blocks_m    = (m + 511) / 512;
        const int total_pairs = n_tokens * n_ids;
        const int blocks_sk1  = blocks_m * total_pairs;
        int split_k = 1;
        if (blocks_sk1 < 256) {
            split_k = min(P8, max(1, (256 + blocks_sk1 - 1) / blocks_sk1));
        }
        if (split_k > 1) {
            if (ggml_is_contiguous(dst)) {
                CUDA_CHECK(cudaMemsetAsync(d_Y, 0, ggml_nbytes(dst), stream));
            } else {
                wrlut_zero_dst_strided_kernel<<<dim3((m + 127) / 128, n_ids, n_tokens), 128, 0, stream>>>(d_Y, m, n_ids, n_tokens, d_stride1, d_stride2);
            }
        }
        wrlut_mmid_splitk_r4_kernel<<<dim3(blocks_m, split_k, total_pairs), 128, 0, stream>>>(
            d_Codes, d_T.get(), d_alpha, d_ids, d_Y, m, P8, P2, split_k, n_ids, shared_lut,
            ids_stride0, ids_stride1, d_stride1, d_stride2);
        return;
    }

    // Path B V2 (n_tokens > 4): FP16 LUT allows B_CHUNK=64..128 within <= 64 MiB temp pool!
    const size_t lut_bytes_per_entry = (size_t)P2 * 32 * sizeof(__half);
    const size_t max_lut_budget = 64ULL * 1024 * 1024; // 64 MiB max
    int max_entries = (int)(max_lut_budget / lut_bytes_per_entry);
    const int B_CHUNK = shared_lut
        ? max(1, min(128, max_entries))
        : max(1, min(128, max_entries / max(1, n_ids)));
    const int max_N    = B_CHUNK * n_ids;
    const int max_luts = shared_lut ? B_CHUNK : max_N;

    ggml_cuda_pool_alloc<int32_t> d_counts(ctx.pool(), (size_t)E);
    ggml_cuda_pool_alloc<int32_t> d_exp_off(ctx.pool(), (size_t)(E + 1));
    ggml_cuda_pool_alloc<int32_t> d_exp_cur(ctx.pool(), (size_t)E);
    ggml_cuda_pool_alloc<int32_t> d_sorted_ts(ctx.pool(), (size_t)max_N);
    ggml_cuda_pool_alloc<int32_t> d_sorted_exp(ctx.pool(), (size_t)max_N);
    ggml_cuda_pool_alloc<__half>  d_T_h(ctx.pool(), (size_t)max_luts * P2 * 32);

    const int blocks_m = (m + 511) / 512;

    for (int t0 = 0; t0 < n_tokens; t0 += B_CHUNK) {
        const int chunk_B = min(B_CHUNK, n_tokens - t0);
        const int N = chunk_B * n_ids;

        CUDA_CHECK(cudaMemsetAsync(d_counts.get(), 0, (size_t)E * sizeof(int32_t), stream));
        wrlut_mmid_hist_kernel<<<(N + 255) / 256, 256, 0, stream>>>(d_ids, d_counts.get(), t0, chunk_B, n_ids, ids_stride0, ids_stride1);
        wrlut_mmid_scan_kernel<<<1, 1, 0, stream>>>(d_counts.get(), d_exp_off.get(), d_exp_cur.get(), E);
        wrlut_mmid_scatter_kernel<<<(N + 255) / 256, 256, 0, stream>>>(d_ids, d_exp_cur.get(), d_sorted_ts.get(), d_sorted_exp.get(), t0, chunk_B, n_ids, ids_stride0, ids_stride1);

        if (shared_lut) {
            const float * d_X_chunk = d_X + (size_t)t0 * s1_stride2;
            if (M == 2)      wrlut_mmid_build_lut_h16_shared_kernel<2><<<dim3(G2, chunk_B), 32, 0, stream>>>(d_X_chunk, d_CB, d_T_h.get(), G, s1_stride2);
            else if (M == 3) wrlut_mmid_build_lut_h16_shared_kernel<3><<<dim3(G2, chunk_B), 32, 0, stream>>>(d_X_chunk, d_CB, d_T_h.get(), G, s1_stride2);
            else             wrlut_mmid_build_lut_h16_shared_kernel<4><<<dim3(G2, chunk_B), 32, 0, stream>>>(d_X_chunk, d_CB, d_T_h.get(), G, s1_stride2);
        } else {
            if (M == 2)      wrlut_mmid_build_lut_h16_sorted_kernel<2><<<dim3(G2, N), 32, 0, stream>>>(d_X, d_CB, d_sorted_ts.get(), d_sorted_exp.get(), d_cid, d_T_h.get(), t0, G, ne11, E, K_cb, s1_stride1, s1_stride2);
            else if (M == 3) wrlut_mmid_build_lut_h16_sorted_kernel<3><<<dim3(G2, N), 32, 0, stream>>>(d_X, d_CB, d_sorted_ts.get(), d_sorted_exp.get(), d_cid, d_T_h.get(), t0, G, ne11, E, K_cb, s1_stride1, s1_stride2);
            else             wrlut_mmid_build_lut_h16_sorted_kernel<4><<<dim3(G2, N), 32, 0, stream>>>(d_X, d_CB, d_sorted_ts.get(), d_sorted_exp.get(), d_cid, d_T_h.get(), t0, G, ne11, E, K_cb, s1_stride1, s1_stride2);
        }

        wrlut_mmid_grouped_r4_kernel<<<dim3(blocks_m, 1, E), 128, 0, stream>>>(
            d_Codes, d_T_h.get(), d_alpha, d_exp_off.get(), d_sorted_ts.get(), d_Y,
            t0, m, P8, P2, shared_lut, d_stride1, d_stride2);
    }
}
