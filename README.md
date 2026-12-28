# wrlut-gguf — 4D Vector Quantization Converter & `llama.cpp` Tensor Core Patcher

**Compress sparse MoE GGUF models to `WR-LUT2.5-256K` (`13.10 GiB` — full 256K context on a single 16 GB GPU!), `WR-LUT3`, or `WR-LUT4` with higher quality than standard `IQ4_XS` and full Ampere/Ada/Hopper/Blackwell Tensor Core speed in `llama.cpp`.**

- **Pre-quantized 16 GB GPU models & runtimes (Windows + Linux, ready to run):** [`zowelqqe/Qwen4-35B-A3B-WR-LUT3`](https://huggingface.co/zowelqqe/Qwen4-35B-A3B-WR-LUT3)
- **Pre-built Portable Windows x64 CUDA 12 Runtime (no CUDA Toolkit required):** [`v1.0.0-win-cuda12`](https://github.com/zowelqqee/wrlut-gguf/releases/tag/v1.0.0-win-cuda12) (`llama.cpp-wrlut-win-x64-cuda12.zip`, bundled CUDA 12 + MSVC DLLs + one-click `.bat` launchers)
- **Live 1× RTX A4000 16 GB results on Qwen4-35B-A3B (56.4B with Engram):**
  - **`WR-LUT2.5-256K` (recommended 16 GB 256K preset):** **`13.10 GiB`** active weights → **full `256K` (`262,144`) context 100% on 1× 16 GB GPU (`14.95 GiB` net VRAM, zero layers on CPU!)** at **`2,135 tok/s` prefill / `79.1 tok/s` decode** (`71.8–75.9 tok/s` live HTTP at 256K), while STILL beating 4-bit `IQ4_XS` (`18.74 GiB`) on both WikiText-2 PPL (`7.107` vs `7.189`) and Code PPL (`1.448` vs `1.500`)!
  - **`WR-LUT3` (max-quality 16 GB up to 64K–128K):** **`14.60 GiB`** active weights (`14.63 GiB` net VRAM @ 32K) at **`2,155 tok/s` prefill / `80.7 tok/s` decode**, beating `IQ4_XS` on every metric and beating `Q4_K_M` (`20.60 GiB`) on Code PPL (`1.377` vs `1.388`) — completely **data-free** (no imatrix needed!).

---

## Repository Structure

```
wrlut-gguf/
├── patch_llama_cpp.py              # 1-command llama.cpp patcher
├── FORMAT_SPEC.md                  # Binary format, GGUF layout & CUDA math specification
├── requirements.txt                # PyTorch + NumPy (for quantization only)
├── quantizer/
│   ├── quantize_moe.py             # Streaming GPU 4D VQ quantizer (WR-LUT2/3/4, resumable)
│   └── assemble_gguf.py            # Streaming GGUF writer (single-shard or multi-shard)
├── llama_cpp_patch/
│   ├── wrlut.cu                    # CUDA kernels (mma.sync Tensor Core prefill + fused MoE SwiGLU decode)
│   ├── wrlut.cuh                   # Header
│   ├── ggml_hooks.patch            # Unified git-apply patch for llama.cpp (9 files)
│   ├── apply_wrlut_qwen4_patch.py  # Resilient idempotent Python patcher (UTF-8 safe on Windows & Linux)
│   └── windows/                    # One-click Windows .bat launchers & README
└── tests/
    ├── test_qwen4_wrlut_mmid.cpp   # 14-test CUDA/CPU exactness + latency microbenchmark
    └── test_wrlut_moe_fused.cpp    # Random-code fused gate+up+SwiGLU verification
```

---

## 1. Pre-Built Binaries (Windows & Linux) or Build `llama.cpp` from Source

- **Windows 10/11 x64 (NVIDIA GPU, no CUDA Toolkit needed):** download [`llama.cpp-wrlut-win-x64-cuda12.zip`](https://github.com/zowelqqee/wrlut-gguf/releases/download/v1.0.0-win-cuda12/llama.cpp-wrlut-win-x64-cuda12.zip) (also in `runtime/` on Hugging Face), extract, and run `run-256k-16gb.bat` or `run-16gb.bat`.
- **Linux x86_64 (CUDA 12):** download `runtime/llama.cpp-wrlut-linux-x86_64-cuda12.tar.gz` from [`zowelqqe/Qwen4-35B-A3B-WR-LUT3`](https://huggingface.co/zowelqqe/Qwen4-35B-A3B-WR-LUT3).

Or patch and compile from source (Linux or Windows):

```bash
git clone https://github.com/ggml-org/llama.cpp.git
python3 patch_llama_cpp.py ./llama.cpp

cd llama.cpp
# Linux (adjust CMAKE_CUDA_ARCHITECTURES to your GPU: 80=A100, 86=RTX30xx/A4000, 89=RTX40xx, 90=H100, 120=RTX50xx)
cmake -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="80-real;86-real;89-real;90-real;90-virtual" \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF

cmake --build build -j $(nproc) --target llama-server llama-bench llama-cli llama-perplexity

# Windows (x64 Native Tools Command Prompt for VS 2022 + CUDA 12 + Ninja):
# cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="80-real;86-real;89-real;90-real;90-virtual" -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
# cmake --build build --parallel --target llama-server llama-bench llama-cli llama-perplexity
```

---

## 2. Quantize Your Own MoE GGUF (`Q8_0` / `F16` / `BF16` → `WR-LUT3` / `WR-LUT4`)

The streaming quantizer processes one 3D MoE tensor at a time in `< 2 GiB` VRAM, supports multi-GPU parallel workers via lockfiles, and is 100% resumable:

```bash
pip install -r requirements.txt

# Step 1a: Quantize all 3D MoE expert tensors to M=3 (WR-LUT3)
python3 quantizer/quantize_moe.py \
  --src-gguf /path/to/Model-Q8_0-00001-of-00002.gguf \
  --M 3 \
  --ckpt-dir ./ckpts_m3

# Step 1b (for WR-LUT2.5-256K): Quantize ONLY middle DeltaNet gate/up (blk.4..35) to M=2
python3 quantizer/quantize_moe.py \
  --src-gguf /path/to/Model-Q8_0-00001-of-00002.gguf \
  --M 2 --middle-deltanet-gate-up \
  --ckpt-dir ./ckpts_m2

# Step 2: Assemble output GGUF (keeps all non-MoE tensors and Shard 2 Engram untouched byte-for-byte!)
# For WR-LUT2.5-256K (13.10 GiB active weights -> 256K context 100% on 1x 16 GB GPU!):
python3 quantizer/assemble_gguf.py \
  --src-gguf /path/to/Model-Q8_0-00001-of-00002.gguf \
  --mode wrlut25 \
  --ckpt-m2 ./ckpts_m2 \
  --ckpt-m3 ./ckpts_m3 \
  --out-dir ./out_wrlut25 \
  --prefix Model-WRLUT25
```

Supported `--mode` presets in `assemble_gguf.py`:
- `wrlut25` *(recommended for 16 GB + 256K context)* — middle DeltaNet `gate/up` (`blk.4..35`) in `M=2`, all `down`, Full-Attention, edge layers (`blk.0..3`, `blk.36..39`) in `M=3`, all non-MoE untouched `Q8_0`
- `wrlut3` *(recommended for 16 GB max quality, up to 64K–128K)* — all MoE `gate/up/down` in `M=3` (`3.00 bpw` codes)
- `wrlut34` — `gate/up` in `M=3`, `down` in `M=4` (`3.33 bpw`, requires both `--ckpt-m3` and `--ckpt-m4`)
- `wrlut4` — all MoE `gate/up/down` in `M=4` (`4.00 bpw` codes)
- `wrlut2` — all MoE in `M=2` (`2.00 bpw` codes)

---

## 3. Benchmarks (`Qwen4-35B-A3B`)

| Variant | Shard 1 Size | Live VRAM | WikiText-2 PPL (↓) | Code PPL (↓) | Mean KL vs `Q8_0` (↓) | 30-Task Eval | `pp512` (`tok/s`) | `tg128` (`tok/s`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Gold `Q8_0` | `35.61 GiB` | — | `6.486` | `1.272` | `0.0000` | `27/30` | — | — |
| `Q4_K_M` | `20.60 GiB` | — | `6.734` | `1.388` | `0.1420` | `27/30` | — | — |
| `IQ4_XS` | `18.43 GiB` | `18.74 GiB` | `7.189` | `1.500` | `0.2105` | `27/30` | `2,029` | `81.4` |
| `Q3_K_M` | `16.33 GiB` | `16.74 GiB` | `15.661` | `2.122` | `0.8430` | `26/30` | `2,017` | `82.0` |
| **`WR-LUT4`** | **`18.45 GiB`** | **`18.52 GiB`** | **`6.706`** | **`1.312`** | **`0.1040`** | **`27/30`** | **`1,818`** | **`75.6`** |
| **`WR-LUT3+4`** | **`15.89 GiB`** | **`16.01 GiB`** | **`6.868`** | **`1.348`** | **`0.1816`** | **`27/30`** | **`2,016`** | **`76.6`** |
| **`WR-LUT3` (1× 16 GB, 32K–128K)** | **`14.60 GiB`** | **`14.63 GiB`** *(32K)* | **`6.974`** | **`1.377`** | **`0.2074`** | **`27/30`** | **`2,155`** | **`80.7`** |
| **`WR-LUT2.5-256K` (1× 16 GB, 256K!)** | **`13.10 GiB`** | **`14.95 GiB`** *(256K!)* | **`7.107`** | **`1.448`** | `0.3042` | — | **`2,135`** | **`79.1`** |

See [`FORMAT_SPEC.md`](./FORMAT_SPEC.md) for the complete binary format and CUDA kernel design.

---

## License

Apache 2.0 (see [`LICENSE`](./LICENSE)).
