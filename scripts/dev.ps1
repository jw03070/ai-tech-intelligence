# AI Tech Atlas — Single-Command Windows Native Dev Launcher (ADR-0001)
$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$env:Path = [System.Environment]::GetEnvironmentVariable("Path","Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path","User") + ";$env:LOCALAPPDATA\Microsoft\WinGet\Links;$env:USERPROFILE\.local\bin"
if (Get-Command fnm -ErrorAction SilentlyContinue) {
    fnm env --use-on-cd --shell power-shell | Out-String | Invoke-Expression
}

Write-Host "Starting AI Tech Atlas FastAPI Backend (http://127.0.0.1:8000)..." -ForegroundColor Green
$apiProc = Start-Process -FilePath "uv" -ArgumentList "run","uvicorn","apps.api.main:app","--host","0.0.0.0","--port","8000" -WorkingDirectory $RepoRoot -PassThru

Write-Host "Starting AI Tech Atlas Next.js PWA Frontend (http://localhost:3000)..." -ForegroundColor Cyan
$webProc = Start-Process -FilePath "pnpm" -ArgumentList "--dir","apps/web","dev","--hostname","0.0.0.0","--port","3000" -WorkingDirectory $RepoRoot -PassThru

Write-Host "Both servers launched. Press Ctrl+C or close windows to stop." -ForegroundColor Yellow
Write-Host "  Desktop UI : http://localhost:3000"
Write-Host "  API Docs   : http://localhost:8000/docs"

try {
    Wait-Process -Id $apiProc.Id, $webProc.Id
} finally {
    if (-not $apiProc.HasExited) { Stop-Process -Id $apiProc.Id -Force }
    if (-not $webProc.HasExited) { Stop-Process -Id $webProc.Id -Force }
}
