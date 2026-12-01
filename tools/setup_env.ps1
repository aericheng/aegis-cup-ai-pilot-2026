# Rebuild the project .venv on a new Windows machine (e.g. the finals laptop).
# Run from the project root in Windows PowerShell 5.1:
#   powershell -ExecutionPolicy Bypass -File tools/setup_env.ps1 -Torch cpu
# -Torch: cpu (default, works everywhere), cu128 (RTX 50xx), cu126 (RTX 20/30/40xx).
# Then: bootstrap.py (official working copy) and preflight.py (self-check).

param(
    [ValidateSet("cpu", "cu128", "cu126")]
    [string]$Torch = "cpu",
    [switch]$SkipChecks
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "[FAIL] uv not found. Install: powershell -ExecutionPolicy Bypass -c `"irm https://astral.sh/uv/install.ps1 | iex`""
    exit 1
}

$py = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
    Write-Host "[setup] creating .venv (Python 3.10.20)"
    uv venv --python 3.10.20 .venv
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

# torch first, so stable-baselines3 does not pull a different build from PyPI.
Write-Host "[setup] installing torch 2.11.0 ($Torch)"
uv pip install --python $py "torch==2.11.0" "torchvision==0.26.0" "torchaudio==2.11.0" --index-url "https://download.pytorch.org/whl/$Torch"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[setup] installing pinned packages from requirements-lock.txt"
uv pip install --python $py -r requirements-lock.txt
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

if ($SkipChecks) { exit 0 }

Write-Host "[setup] rebuilding AirCombat_Train_Test/ from official zip"
& $py tools/bootstrap.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[setup] running preflight"
& $py tools/preflight.py
exit $LASTEXITCODE
