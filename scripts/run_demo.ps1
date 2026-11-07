# Starts the demo: checks the setup, starts the server, opens the browser. Works with no internet.
#   .\scripts\run_demo.ps1            normal start
#   .\scripts\run_demo.ps1 -Smoke     also analyses one sample clip first (a good rehearsal check)
param([switch]$Smoke, [int]$Port = 8000)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)
if (Test-Path ".\.venv\Scripts\Activate.ps1") { . .\.venv\Scripts\Activate.ps1 }
$args2 = @("scripts/check_demo.py"); if ($Smoke) { $args2 += "--smoke" }
python @args2
if ($LASTEXITCODE -ne 0) { Write-Host "`nFix the problems above, then run this again." -ForegroundColor Red; exit 1 }
$env:DEMO_WARMUP = "1"            # load the models in the background so the first analysis is quick
$env:HF_HUB_OFFLINE = "1"         # never try the network
Start-Job -ScriptBlock { param($p) Start-Sleep -Seconds 6; Start-Process "http://127.0.0.1:$p" } -ArgumentList $Port | Out-Null
Write-Host "`nStarting the demo at http://127.0.0.1:$Port  (press Ctrl+C to stop)" -ForegroundColor Green
uvicorn api.app:app --host 127.0.0.1 --port $Port
