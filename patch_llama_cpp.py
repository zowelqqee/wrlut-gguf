#!/usr/bin/env python3
"""
One-command llama.cpp patcher for native GGML_TYPE_WRLUT2 / WRLUT3 / WRLUT4 support
(CPU reference backend + Ampere/Ada/Hopper/Blackwell Tensor Core CUDA kernels + fused MoE SwiGLU).

Usage:
    python3 patch_llama_cpp.py /path/to/llama.cpp
"""
import os
import shutil
import subprocess
import sys


def main():
    if len(sys.argv) != 2 or sys.argv[1] in ("-h", "--help"):
        print("Usage: python3 patch_llama_cpp.py /path/to/llama.cpp")
        sys.exit(0 if len(sys.argv) == 2 else 1)

    repo = os.path.abspath(sys.argv[1])
    if not os.path.isdir(os.path.join(repo, "ggml", "src", "ggml-cuda")):
        print(f"Error: {repo} does not look like a llama.cpp checkout (missing ggml/src/ggml-cuda).")
        sys.exit(2)

    here = os.path.dirname(os.path.abspath(__file__))
    patch_dir = os.path.join(here, "llama_cpp_patch")

    # 1. Copy WR-LUT CUDA kernels
    cuda_dst = os.path.join(repo, "ggml", "src", "ggml-cuda")
    for fname in ("wrlut.cu", "wrlut.cuh"):
        src = os.path.join(patch_dir, fname)
        dst = os.path.join(cuda_dst, fname)
        shutil.copy2(src, dst)
        print(f"Copied {fname} -> {dst}")

    # 2. Apply hooks using resilient Python patcher (idempotent)
    patcher = os.path.join(patch_dir, "apply_wrlut_qwen4_patch.py")
    subprocess.run([sys.executable, patcher, repo], check=True)

    print("\n=== Patched llama.cpp successfully! ===")
    print("Next step — build with CUDA (adjust CMAKE_CUDA_ARCHITECTURES to your GPU):")
    print(f"  cd {repo}")
    print("  # Linux:")
    print('  cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="75;80;86;89;90;120"')
    print("  cmake --build build -j $(nproc) --target llama-server llama-bench llama-cli llama-perplexity")
    print("  # Windows (Developer PowerShell / x64 Native Tools Command Prompt with CUDA 12):")
    print('  cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="75;80;86;89;90;120" -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DLLAMA_CURL=OFF')
    print("  cmake --build build --config Release -j --target llama-server llama-bench llama-cli llama-perplexity")


if __name__ == "__main__":
    main()
