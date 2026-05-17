$ErrorActionPreference = "Stop"

$backendDir = Join-Path $PSScriptRoot "backend"
$logsDir = Join-Path $PSScriptRoot "logs"
New-Item -ItemType Directory -Force -Path $logsDir | Out-Null

Write-Host "Preparing Ollama Gemma4 runtime..."
$ollamaExe = Join-Path $env:LOCALAPPDATA "Programs\Ollama\ollama.exe"
$ollamaLog = Join-Path $logsDir "ollama.log"
if (Test-Path $ollamaExe) {
  Get-Process | Where-Object { $_.ProcessName -like "ollama*" } | Stop-Process -Force -ErrorAction SilentlyContinue
  Remove-Item -LiteralPath $ollamaLog -Force -ErrorAction SilentlyContinue
  $ollamaCommand = @"
`$env:OLLAMA_NO_MMAP='1'
`$env:OLLAMA_KEEP_ALIVE='30m'
`$env:OLLAMA_CONTEXT_LENGTH='2048'
`$env:OLLAMA_NUM_PARALLEL='1'
`$env:OLLAMA_MAX_LOADED_MODELS='1'
`$env:OLLAMA_FLASH_ATTENTION='1'
& '$ollamaExe' serve *> '$ollamaLog'
"@
  Start-Process -FilePath powershell -ArgumentList @("-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", $ollamaCommand) -WindowStyle Hidden
}

Set-Location $backendDir

if (-not (Test-Path ".venv")) {
  python -m venv .venv
}

.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt

python -c "import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)"
if ($LASTEXITCODE -ne 0) {
  Write-Host "CPU-only PyTorch detected. Installing CUDA PyTorch wheel..."
  pip uninstall -y torch torchvision
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
}

python -c "import torch; print('torch', torch.__version__); print('cuda_available', torch.cuda.is_available()); print('cuda', torch.version.cuda); print('device', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"

$env:LATENTCAM_FAKE_MODE = "false"
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
