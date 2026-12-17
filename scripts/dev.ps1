# AI Tech Atlas — Unified Windows Native Launcher (ADR-0001)
# Launches FastAPI (:8000), Next.js PWA (:3000), and Fixed-URL Mobile Tunnel together.
param(
    [ValidateSet("prod", "dev")]
    [string]$Mode = "prod",
    [switch]$NoTunnel,
    [switch]$Hidden
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$env:Path = [System.Environment]::GetEnvironmentVariable("Path", "Machine") + ";" +
            [System.Environment]::GetEnvironmentVariable("Path", "User") + ";" +
            "$env:LOCALAPPDATA\Microsoft\WinGet\Links;$env:USERPROFILE\.local\bin;$env:LOCALAPPDATA\Programs\Git\cmd"

if (Get-Command fnm -ErrorAction SilentlyContinue) {
    fnm env --use-on-cd --shell power-shell | Out-String | Invoke-Expression
}

$winStyle = if ($Hidden) { "Hidden" } else { "Normal" }
$logDir = Join-Path $RepoRoot "data\logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

# Helper: check if port is already bound
function Test-PortListening([int]$Port) {
    $conn = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
    return ($null -ne $conn)
}

$procs = @()

# 1. FastAPI Backend (:8000)
if (-not (Test-PortListening 8000)) {
    Write-Host "[1/3] Starting FastAPI Backend (:8000)..." -ForegroundColor Green
    $apiProc = Start-Process -FilePath "uv" `
        -ArgumentList "run", "uvicorn", "apps.api.main:app", "--host", "0.0.0.0", "--port", "8000" `
        -WorkingDirectory $RepoRoot `
        -WindowStyle $winStyle `
        -RedirectStandardOutput (Join-Path $logDir "api.out.log") `
        -RedirectStandardError (Join-Path $logDir "api.err.log") `
        -PassThru
    $procs += $apiProc
} else {
    Write-Host "[1/3] FastAPI Backend (:8000) already running." -ForegroundColor DarkGray
}

# 2. Next.js PWA Frontend (:3000)
if (-not (Test-PortListening 3000)) {
    $webDir = Join-Path $RepoRoot "apps\web"
    if ($Mode -eq "prod") {
        if (-not (Test-Path (Join-Path $webDir ".next\BUILD_ID"))) {
            Write-Host "[2/3] Building Next.js PWA bundle first..." -ForegroundColor Cyan
            & pnpm --dir apps/web build
        }
        Write-Host "[2/3] Starting Next.js Production PWA (:3000)..." -ForegroundColor Cyan
        $webArgs = @("start", "-H", "0.0.0.0", "-p", "3000")
    } else {
        Write-Host "[2/3] Starting Next.js Dev Server (:3000)..." -ForegroundColor Cyan
        $webArgs = @("dev", "--hostname", "0.0.0.0", "--port", "3000")
    }
    $webProc = Start-Process -FilePath "pnpm" `
        -ArgumentList $webArgs `
        -WorkingDirectory $webDir `
        -WindowStyle $winStyle `
        -RedirectStandardOutput (Join-Path $logDir "web.out.log") `
        -RedirectStandardError (Join-Path $logDir "web.err.log") `
        -PassThru
    $procs += $webProc
} else {
    Write-Host "[2/3] Next.js PWA (:3000) already running." -ForegroundColor DarkGray
}

# 3. Permanent Fixed-URL Mobile Tunnel (if key exists)
$keyFile = Join-Path $RepoRoot "data\tunnel_ed25519"
$subFile = Join-Path $RepoRoot "data\tunnel_subdomain.txt"
if (-not $NoTunnel -and (Test-Path $keyFile) -and (Test-Path $subFile)) {
    $subdomain = (Get-Content $subFile -Raw).Trim()
    $existingSsh = Get-CimInstance Win32_Process -Filter "Name = 'ssh.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -like "*$subdomain*" }
    if (-not $existingSsh) {
        Write-Host "[3/3] Starting Permanent Mobile Tunnel (https://$subdomain.serveousercontent.com)..." -ForegroundColor Magenta
        $tunnelScript = Join-Path $PSScriptRoot "mobile_tunnel.ps1"
        $tunProc = Start-Process -FilePath "powershell.exe" `
            -ArgumentList "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $tunnelScript `
            -WorkingDirectory $RepoRoot `
            -WindowStyle $winStyle `
            -PassThru
        $procs += $tunProc
    } else {
        Write-Host "[3/3] Mobile Tunnel (https://$subdomain.serveousercontent.com) already running." -ForegroundColor DarkGray
    }
}

Write-Host "AI Tech Atlas is ready:" -ForegroundColor Yellow
Write-Host "  Local Web : http://localhost:3000"
Write-Host "  Local API : http://localhost:8000/docs"
if (Test-Path $subFile) {
    $sub = (Get-Content $subFile -Raw).Trim()
    Write-Host "  Mobile URL: https://$sub.serveousercontent.com"
}

if (-not $Hidden -and $procs.Count -gt 0) {
    Write-Host "Press Ctrl+C to stop launched services." -ForegroundColor DarkYellow
    try {
        Wait-Process -Id ($procs | ForEach-Object { $_.Id })
    } finally {
        foreach ($p in $procs) {
            if (-not $p.HasExited) { Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue }
        }
    }
}
