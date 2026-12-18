@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
rem 18010 stays outside the common 1024-15000 dynamic range used by proxies such as Clash.
set "TTS_PORT=18010"

if not exist ".venv\Scripts\python.exe" (
  echo [ERROR] .venv not found. Run install.ps1 first:
  echo         powershell -ExecutionPolicy Bypass -File .\install.ps1
  pause
  exit /b 1
)

if not exist "models\Qwen3-TTS-12Hz-1.7B-VoiceDesign\model.safetensors" (
  echo [ERROR] Model not found under models\Qwen3-TTS-12Hz-1.7B-VoiceDesign
  echo Download it from:
  echo   https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign
  echo or re-run install.ps1 without -SkipModelDownload.
  pause
  exit /b 1
)

echo Starting optimized Qwen3-TTS service (Triton + CUDA Graph) on http://127.0.0.1:%TTS_PORT% ...
echo First startup compiles Triton kernels and captures CUDA graphs; it may take ~15 seconds.
echo Keep this window open while using the service. Press Ctrl+C to stop.
echo.

".venv\Scripts\python.exe" "server.py" --port %TTS_PORT% --device cuda:0 --dtype bfloat16 %*
if errorlevel 1 (
  echo.
  echo [ERROR] TTS service failed to start.
  echo If the error above mentions a port conflict (WinError 10013/10048), close the program using port %TTS_PORT% or change TTS_PORT in this file.
)

pause
