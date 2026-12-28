Qwen4-35B-A3B WR-LUT — Portable Windows x64 CUDA 12 Runtime
===========================================================
Compiled for NVIDIA GPUs: sm_80 (A100), sm_86 (RTX 30xx/A4000), sm_89 (RTX 40xx),
sm_90 (H100), plus sm_90 PTX forward-compatibility for RTX 50xx (Blackwell).

Requirements:
  - Windows 10/11 x64 + NVIDIA driver (528+ / CUDA 12 compatible)
  - NO CUDA Toolkit installation required (cudart64_12.dll & cublas64_12.dll are bundled!)
  - 16 GB GPU VRAM + 32 GB system RAM recommended
    (the 20.27 GiB Engram table stays lazily memory-mapped in RAM via -ot per_layer_token_embd=CPU)

Quick Start:
  1) Extract this folder next to the downloaded WRLUT25/ or WRLUT3/ folder.
  2) Double-click run-256k-16gb.bat (recommended 256K context preset)
     OR run-16gb.bat (max-quality WR-LUT3 32K preset).
  3) Open http://127.0.0.1:8080 in your browser (or connect any OpenAI-compatible client).

Manual CLI example:
  llama-server.exe -m ..\WRLUT25\Qwen4-35B-A3B-WRLUT25-00001-of-00002.gguf ^
    -ot per_layer_token_embd=CPU -fa on -ngl 99 -c 262144 -b 512 -ub 128 -ctk q4_0 -ctv q4_0 ^
    --host 127.0.0.1 --port 8080
