$ErrorActionPreference = "Stop"

$root = $PSScriptRoot
$backendDir = Join-Path $root "backend"
$logsDir = Join-Path $root "logs"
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
  $ollamaDeadline = (Get-Date).AddSeconds(30)
  do {
    try {
      Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/tags" -TimeoutSec 2 | Out-Null
      $ollamaReady = $true
      break
    } catch {
      Start-Sleep -Milliseconds 500
    }
  } while ((Get-Date) -lt $ollamaDeadline)
  if (-not $ollamaReady) {
    Write-Host "Ollama did not become ready. Last Ollama log:"
    Get-Content -Tail 80 -LiteralPath $ollamaLog -ErrorAction SilentlyContinue
  }
} else {
  Write-Host "Ollama executable not found at $ollamaExe"
}

Write-Host "Stopping old LatentCam processes on port 8000..."
$listeners = Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue
foreach ($listener in $listeners) {
  Stop-Process -Id $listener.OwningProcess -Force -ErrorAction SilentlyContinue
}

Write-Host "Starting GPU backend. This also serves the phone web app at /phone/ ..."
$backendLog = Join-Path $logsDir "backend.log"
Remove-Item -LiteralPath $backendLog -Force -ErrorAction SilentlyContinue

$backendCommand = @"
`$env:LATENTCAM_FAKE_MODE='false'
Set-Location '$backendDir'
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 8000 *> '$backendLog'
"@

Start-Process -FilePath powershell -ArgumentList @("-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", $backendCommand) -WindowStyle Hidden

$deadline = (Get-Date).AddMinutes(3)
do {
  Start-Sleep -Seconds 3
  $ready = Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue
  if ($ready) { break }
} while ((Get-Date) -lt $deadline)

if (-not $ready) {
  Write-Host "Backend failed to start. Last backend log:"
  Get-Content -Tail 80 -LiteralPath $backendLog -ErrorAction SilentlyContinue
  exit 1
}

Write-Host ""
Write-Host "Backend is running on GPU. Local phone page:"
Write-Host "  http://127.0.0.1:8000/phone/"
Write-Host ""
Write-Host "Starting HTTPS tunnel. Open the printed https URL + /phone/ on your phone."
Write-Host ""
Write-Host "When the tunnel prints e.g. https://abc.lhr.life, open:"
Write-Host "  https://abc.lhr.life/phone/"
Write-Host ""

ssh -o StrictHostKeyChecking=no -o ServerAliveInterval=30 -R 80:127.0.0.1:8000 nokey@localhost.run
