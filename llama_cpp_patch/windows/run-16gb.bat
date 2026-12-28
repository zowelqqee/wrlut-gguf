@echo off
setlocal
set "SCRIPT_DIR=%~dp0"
set "MODEL=%~1"
if "%MODEL%"=="" set "MODEL=%SCRIPT_DIR%..\WRLUT3\Qwen4-35B-A3B-WRLUT3-00001-of-00002.gguf"
if not exist "%MODEL%" (
  echo [ERROR] Model file not found: %MODEL%
  echo Usage: run-16gb.bat [path\to\Qwen4-35B-A3B-WRLUT3-00001-of-00002.gguf]
  pause
  exit /b 1
)
echo Starting Qwen4-35B-A3B WR-LUT3 (32K Q8_0 KV) on 1x 16 GB GPU (http://127.0.0.1:8080)...
"%SCRIPT_DIR%llama-server.exe" ^
  -m "%MODEL%" ^
  -ot per_layer_token_embd=CPU -fa on -ngl 99 ^
  -c 32768 -ctk q8_0 -ctv q8_0 ^
  --host 127.0.0.1 --port 8080
