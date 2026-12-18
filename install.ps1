#requires -Version 5.1
<#
.SYNOPSIS
Set up the native-Windows Qwen3-TTS VoiceDesign server.

.DESCRIPTION
Creates .venv, installs the exact tested CUDA 12.8 PyTorch + Triton +
faster-qwen3-tts + qwen3-tts-triton package set, optionally downloads the
Qwen3-TTS-12Hz-1.7B-VoiceDesign model, and prints the next command.

.PARAMETER Python
Path to a Python 3.12 x64 interpreter. If omitted, the script looks for
"py -3.12", then python3.12/python on PATH.

.PARAMETER SkipModelDownload
Do not download the ~4.2 GB model. Download it manually as described in the
README before running start.bat.

.PARAMETER CheckOnly
Check Python 3.12 x64 and the NVIDIA GPU, then exit without installing
anything. Useful for troubleshooting before a long download.

.EXAMPLE
powershell -ExecutionPolicy Bypass -File .\install.ps1
.EXAMPLE
powershell -ExecutionPolicy Bypass -File .\install.ps1 -Python "C:\Python312\python.exe" -SkipModelDownload
#>
[CmdletBinding()]
param(
    [string]$Python = "",
    [switch]$SkipModelDownload,
    [switch]$CheckOnly
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RepoRoot

$VenvDir = Join-Path $RepoRoot ".venv"
$VenvPython = Join-Path $VenvDir "Scripts\python.exe"
$ModelDir = Join-Path $RepoRoot "models\Qwen3-TTS-12Hz-1.7B-VoiceDesign"
$ModelFile = Join-Path $ModelDir "model.safetensors"

function Get-PythonCommand {
    param([string]$Requested)

    $candidates = @()
    if ($Requested) {
        $candidates += @{ File = $Requested; Args = @() }
    } else {
        $py = Get-Command "py.exe" -ErrorAction SilentlyContinue
        if ($py) {
            $candidates += @{ File = $py.Source; Args = @("-3.12") }
        }
        foreach ($name in @("python3.12.exe", "python.exe")) {
            $cmd = Get-Command $name -ErrorAction SilentlyContinue
            if ($cmd) {
                $candidates += @{ File = $cmd.Source; Args = @() }
            }
        }
    }

    foreach ($candidate in $candidates) {
        try {
            $versionArgs = @($candidate.Args) + @("-c", "import sys; print('%d.%d' % sys.version_info[:2])")
            $out = & $candidate.File @versionArgs 2>$null
            $version = (($out | Select-Object -First 1) | Out-String).Trim()
            if ($LASTEXITCODE -eq 0 -and $version -eq "3.12") {
                $bitsArgs = @($candidate.Args) + @("-c", "import struct; print(struct.calcsize('P') * 8)")
                $bits = & $candidate.File @bitsArgs 2>$null
                $bitCount = (($bits | Select-Object -First 1) | Out-String).Trim()
                if ($LASTEXITCODE -eq 0 -and $bitCount -eq "64") {
                    return $candidate
                }
            }
        } catch {
            # Try the next candidate.
        }
    }

    throw @"
No 64-bit Python 3.12 was found.
Install Python 3.12 (python.org, 64-bit) or pass its path:
  powershell -ExecutionPolicy Bypass -File .\install.ps1 -Python 'C:\Path\python.exe'
"@
}

function Ensure-NvidiaGpu {
    $smi = Get-Command "nvidia-smi.exe" -ErrorAction SilentlyContinue
    if (-not $smi) {
        throw "nvidia-smi.exe was not found. This project needs an NVIDIA GPU and a CUDA-capable driver."
    }
    $gpu = & $smi.Source --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>$null | Select-Object -First 1
    if (-not $gpu) {
        throw "No NVIDIA GPU was detected by nvidia-smi."
    }
    Write-Host "Detected GPU: $gpu" -ForegroundColor Green
}

Write-Host "== Qwen3-TTS native-Windows setup ==" -ForegroundColor Cyan
$base = Get-PythonCommand -Requested $Python
Write-Host ("Using Python: {0} {1}" -f $base.File, ($base.Args -join " "))

Ensure-NvidiaGpu

if ($CheckOnly) {
    Write-Host "Prerequisite check passed. (No software was installed.)" -ForegroundColor Green
    return
}

if (-not (Test-Path $VenvPython)) {
    Write-Host "[1/5] Creating .venv ..."
    $venvArgs = @($base.Args) + @("-m", "venv", $VenvDir)
    & $base.File @venvArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to create .venv."
    }
} else {
    Write-Host "[1/5] Reusing existing .venv."
}

Write-Host "[2/5] Upgrading pip/setuptools/wheel ..."
& $VenvPython -m pip install --upgrade pip setuptools wheel
if ($LASTEXITCODE -ne 0) {
    throw "Failed to upgrade pip/setuptools/wheel."
}

Write-Host "[3/5] Installing PyTorch 2.9.1 (CUDA 12.8, ~3 GB download) ..."
& $VenvPython -m pip install "torch==2.9.1+cu128" "torchaudio==2.9.1+cu128" --extra-index-url https://download.pytorch.org/whl/cu128
if ($LASTEXITCODE -ne 0) {
    throw "Failed to install PyTorch/torchaudio."
}

Write-Host "[4/5] Installing pinned Qwen3-TTS + Triton + CUDA Graph packages ..."
& $VenvPython -m pip install -r (Join-Path $RepoRoot "requirements-win.txt")
if ($LASTEXITCODE -ne 0) {
    throw "Failed to install requirements-win.txt."
}
# qwen3-tts-triton declares the Linux `triton` distribution; on Windows we
# already installed triton-windows, which provides the same `triton` module.
& $VenvPython -m pip install "qwen3-tts-triton==0.3.0" --no-deps
if ($LASTEXITCODE -ne 0) {
    throw "Failed to install qwen3-tts-triton."
}

Write-Host "Verifying imports ..."
& $VenvPython -c "import torch, triton, qwen_tts, faster_qwen3_tts, qwen3_tts_triton; print('torch', torch.__version__, 'cuda_available', torch.cuda.is_available(), 'gpu', torch.cuda.get_device_name(0))"
if ($LASTEXITCODE -ne 0) {
    throw "Import verification failed."
}

Write-Host "[5/5] Model weights ..."
if (Test-Path $ModelFile) {
    Write-Host "Model already present: $ModelDir"
} elseif ($SkipModelDownload) {
    Write-Host "Skipping model download (-SkipModelDownload)." -ForegroundColor Yellow
    Write-Host "Download Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign into:"
    Write-Host "  $ModelDir"
} else {
    Write-Host "Downloading Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign (~4.2 GB) ..."
    Write-Host "If Hugging Face is unreachable, set HF_ENDPOINT=https://hf-mirror.com and retry."
    $env:QWEN_MODEL_DIR = $ModelDir
    & $VenvPython -c "import os; from huggingface_hub import snapshot_download; snapshot_download(repo_id='Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign', local_dir=os.environ['QWEN_MODEL_DIR'])"
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $ModelFile)) {
        throw "Model download failed. See README.md for manual Hugging Face / ModelScope instructions."
    }
    Write-Host "Model downloaded." -ForegroundColor Green
}

Write-Host ""
Write-Host "Setup complete." -ForegroundColor Green
Write-Host "Run:"
Write-Host "  .\start.bat"
Write-Host "or:"
Write-Host "  .\.venv\Scripts\python.exe server.py --port 18010"
