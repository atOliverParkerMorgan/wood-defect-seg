# One-command bootstrap for wood-defect-seg (Windows / PowerShell).
#   ./setup.ps1              install + register trainer + unit tests + full smoke test
#   ./setup.ps1 -SkipSmoke   skip the (slower) end-to-end nnU-Net smoke test
param([switch]$SkipSmoke)

$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

Write-Host "== wood-defect-seg setup ==" -ForegroundColor Cyan

Write-Host "`n[1/4] Installing dependencies (poetry install)..." -ForegroundColor Cyan
poetry install

Write-Host "`n[2/4] Registering nnUNetTrainerWoodDefect into nnU-Net..." -ForegroundColor Cyan
poetry run wood-seg register-trainer

Write-Host "`n[3/4] Running fast unit tests..." -ForegroundColor Cyan
poetry run pytest -q -m "not slow"

if ($SkipSmoke) {
    Write-Host "`n[4/4] Skipping end-to-end smoke test (-SkipSmoke)." -ForegroundColor Yellow
} else {
    Write-Host "`n[4/4] Running end-to-end smoke test (synthetic data, CPU, ~a few minutes)..." -ForegroundColor Cyan
    poetry run wood-seg smoke-test
}

Write-Host "`nSetup complete." -ForegroundColor Green
Write-Host "Next: put data in data/raw/{images,labels}, then 'poetry run wood-seg prepare ...'."
