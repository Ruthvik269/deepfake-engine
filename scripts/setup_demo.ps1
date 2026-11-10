# Sets up the demo on another Windows laptop, from the folder made by scripts\pack_demo.py. Internet is needed once (packages).
#   powershell -ExecutionPolicy Bypass -File setup_demo.ps1          GPU build of PyTorch if an NVIDIA GPU is found, else CPU
#   powershell -ExecutionPolicy Bypass -File setup_demo.ps1 -Cpu     always the CPU build
param([switch]$Cpu)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$full = (Get-Content PYTHON_VERSION.txt -Raw).Trim()               # for example 3.14.3
$minor = ($full -split '\.')[0..1] -join '.'                       # 3.14
Write-Host "Creating .venv with Python $minor (the main laptop uses $full) ..."
if (Get-Command uv -ErrorAction SilentlyContinue) {
    uv venv --seed --python $minor .venv
} elseif (Get-Command py -ErrorAction SilentlyContinue) {
    py -$minor -m venv .venv
} else {
    Write-Host "Neither uv nor the Python launcher was found. Install uv (see SETUP.txt), then run this again." -ForegroundColor Red
    exit 1
}
if ($LASTEXITCODE -ne 0) { Write-Host "Could not create the environment with Python $minor. Install uv (see SETUP.txt) and run this again." -ForegroundColor Red; exit 1 }
. .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
$index = "https://download.pytorch.org/whl/cpu"
if (-not $Cpu -and (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) { $index = "https://download.pytorch.org/whl/cu126"; Write-Host "NVIDIA GPU found: installing the GPU build of PyTorch" }
else { Write-Host "Installing the CPU build of PyTorch (the demo works, analyses are slower)" }
python -m pip install -r torch.txt --index-url $index
if ($LASTEXITCODE -ne 0) { Write-Host "PyTorch install failed (see above)." -ForegroundColor Red; exit 1 }
python -m pip install -r requirements.demo.txt
if ($LASTEXITCODE -ne 0) { Write-Host "Package install failed (see above)." -ForegroundColor Red; exit 1 }
python scripts/check_demo.py --smoke
if ($LASTEXITCODE -ne 0) { Write-Host "`nNot ready yet: fix what is listed above." -ForegroundColor Red; exit 1 }
Write-Host "`nREADY. Start the demo with:  powershell -ExecutionPolicy Bypass -File scripts\run_demo.ps1 -Smoke" -ForegroundColor Green
