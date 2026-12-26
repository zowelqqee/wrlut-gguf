# WR-LUT Binary Format & Architecture Specification

**WR-LUT** (*Weight-Residual Lookup-Table*) is a 4D Residual Vector Quantization + Post-VQ Optimal Row-Scaling format designed for ultra-compact, high-throughput **3D Mixture-of-Experts (MoE)** and 2D linear projections in `ggml` / `llama.cpp`.

---

## 1. Mathematical Representation

For a 3D MoE weight tensor $W \in \mathbb{R}^{E \times m \times n}$ (with $n$ divisible by 32, $G = n / 4$ four-dimensional input groups, and $M \in \{2, 3, 4\}$ residual stages):

Each 4-element weight group $(e, r, 4g \dots 4g+3)$ is reconstructed as:

$$W_{e, r, 4g:4g+3} = \alpha_{e,r} \sum_{s=0}^{M-1} C_{\text{cid}(e),\, s \cdot G + g,\, \text{code}(e, r, s, g)}$$

where:
- $C \in \mathbb{F}_{16}^{K_{\text{cb}} \times P \times 16 \times 4}$ (`wrlut_cb`) is a set of $K_{\text{cb}}$ FP16 4D codebooks ($P = M \cdot G$, 16 entries of 4 FP16 values per $(s, g)$ plane). For Qwen4-35B-A3B (`E = 256` experts), a single shared codebook $K_{\text{cb}} = 1$ achieves mean weight cosine similarity `0.9770` (`M = 3`) and `0.9906` (`M = 4`) while costing only `~0.14 GiB` across the entire 35B model.
- $\text{code}(e, r, s, g) \in \{0, \dots, 15\}$ is a 4-bit centroid index (packed into `codes`).
- $\alpha_{e,r} \in \mathbb{F}_{32}$ (`wrlut_alpha`) is a closed-form optimal per-row FP32 scale computed after vector quantization:
  $$\alpha^*_{e,r} = \frac{\langle \hat{U}_{e,r}, W_{e,r} \rangle}{\|\hat{U}_{e,r}\|_2^2}$$

### Effective Bits Per Weight (MoE Experts)

| Type | `ggml_type` ID | Stages $M$ | `blck_size` | `type_size` (bytes) | Code bpw | Metadata Overhead ($K_{\text{cb}}=1$, $E=256$) |
|---|---:|---:|---:|---:|---:|---:|
| `GGML_TYPE_WRLUT2` | `44` | `2` | `32` | `8` | `2.00` | `~0.03 bpw` |
| `GGML_TYPE_WRLUT3` | `45` | `3` | `32` | `12` | `3.00` | `~0.04 bpw` |
| `GGML_TYPE_WRLUT4` | `46` | `4` | `32` | `16` | `4.00` | `~0.05 bpw` |

---

## 2. GGUF Tensor Layout

Each quantized weight tensor `<prefix>.weight` of logical `ggml` shape `[n_in, m_out, E]` (or `[n_in, m_out]` for 2D) is accompanied by two (or three) sidecar tensors in the same GGUF shard:

1. **`<prefix>.weight`** (`GGML_TYPE_WRLUT{2,3,4}`, logical dims `[n_in, m_out, E]`):
   - Stored **transposed** for coalesced warp-wide GPU loads as `uint32_t[E, P8, m_out]`, where `P = (n_in / 4) * M` and `P8 = P / 8`.
   - Each `uint32_t` at `[e, s, row]` packs 8 consecutive 4-bit codebook indices (`sub = 0..7`, plane `p = s * 8 + sub`):
     ```c
     uint32_t code = (packed >> (sub * 4)) & 0xF;
     ```
2. **`<prefix>.wrlut_cb`** (`GGML_TYPE_F16`, dims `[4, 16, P]` for $K_{\text{cb}} = 1$, or `[4, 16, P, K_cb]`):
   - Contiguous FP16 codebook vectors `cb[cid][p][code][0..3]`.
3. **`<prefix>.wrlut_alpha`** (`GGML_TYPE_F32`, dims `[m_out, E]` or `[m_out]`):
   - Per-row FP32 scales `alpha[e][row]`.
4. **`<prefix>.wrlut_cid`** *(optional, `GGML_TYPE_I32`, dims `[E]`)*:
   - Maps expert `e` to codebook index `cid` when `1 < K_cb < E`.

At load time (`src/llama-model.cpp`), `llama.cpp` attaches a `struct ggml_wrlut_extra { cb, alpha, cid, M }` pointer to `weight->extra`.

---

## 3. CUDA Execution Architecture (`llama_cpp_patch/wrlut.cu`)

- **Interactive Decode (`B <= 24`, Path A):**
  - Precomputes input-dependent LUT dot products $T[s, g, k] = \langle x_{4g:4g+3}, C_{s,g,k} \rangle$ in XOR-swizzled shared memory (eliminating SMEM bank conflicts).
  - Fused 3D MoE **`gate + up + SwiGLU`** kernel enabled across all layers via `fusion.cu` (zero intermediate global buffer writes, zero `atomicAdd`, 100% CUDA Graph capture safe).
- **Batched Prefill (`B > 24`, Path B):**
  - Single-kernel GPU expert grouping (histogram + prefix scan + scatter without CPU sync).
  - Column-permuted 64-bit codebook lookups unpack weights **directly into `mma.sync.aligned.m16n8k16` Tensor Core A-fragment registers** (Ampere `sm_80`/`sm_86`, Ada `sm_89`, Hopper `sm_90`, Blackwell `sm_120+`), avoiding any FP16 weight round-trip to global memory.
- **CPU Fallback (`ggml-cpu.c`):**
  - Exact FP32 reference LUT matvec implementation (`CPU vs Ref rel_rmse < 1e-6`).
