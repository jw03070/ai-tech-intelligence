<#
.SYNOPSIS
    Starts a Cloudflare Quick Tunnel (HTTP/2) to local Next.js PWA (:3000) and saves the active HTTPS URL.
    Falls back to Serveo SSH only if `-Provider serveo` is explicitly requested.
#>
param(
    [int]$LocalPort = 3000,
    [ValidateSet("cloudflare", "serveo")]
    [string]$Provider = "cloudflare",
    [string]$Subdomain = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$LogDir = Join-Path $RepoRoot "data\logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

if ($Provider -eq "cloudflare") {
    $env:Path = [System.Environment]::GetEnvironmentVariable("Path", "Machine") + ";" +
                [System.Environment]::GetEnvironmentVariable("Path", "User") + ";" +
                "$env:USERPROFILE\.local\bin"
    $cf = Get-Command cloudflared -ErrorAction SilentlyContinue
    if (-not $cf) {
        $candidate = Join-Path $env:USERPROFILE ".local\bin\cloudflared.exe"
        if (Test-Path $candidate) { $cf = Get-Item $candidate }
    }
    if (-not $cf) {
        Write-Error "cloudflared.exe not found. Download from https://github.com/cloudflare/cloudflared/releases"
        exit 1
    }
    $cfPath = if ($cf.Source) { $cf.Source } else { $cf.FullName }
    $logFile = Join-Path $LogDir "cloudflared.log"
    $urlFile = Join-Path $RepoRoot "data\cloudflare_tunnel_url.txt"

    Write-Host "Starting Cloudflare Quick Tunnel (HTTP/2) -> http://127.0.0.1:$LocalPort" -ForegroundColor Cyan
    while ($true) {
        Remove-Item $logFile -Force -ErrorAction SilentlyContinue
        $proc = Start-Process -FilePath $cfPath `
            -ArgumentList "tunnel", "--no-autoupdate", "--protocol", "http2", "--url", "http://127.0.0.1:$LocalPort", "--logfile", $logFile `
            -NoNewWindow -PassThru

        # Capture and persist the active trycloudflare URL for quick lookup
        for ($i = 0; $i -lt 30; $i++) {
            if ($proc.HasExited) { break }
            if (Test-Path $logFile) {
                $m = Select-String -Path $logFile -Pattern "https://[a-z0-9-]+\.trycloudflare\.com" | Select-Object -Last 1
                if ($m) {
                    $activeUrl = $m.Matches[0].Value
                    Set-Content -Path $urlFile -Value $activeUrl -Encoding UTF8
                    Write-Host "Active Cloudflare URL: $activeUrl" -ForegroundColor Green
                    break
                }
            }
            Start-Sleep -Seconds 1
        }
        Wait-Process -Id $proc.Id -ErrorAction SilentlyContinue
        Write-Host "Cloudflare tunnel exited. Reconnecting in 5s..." -ForegroundColor Yellow
        Start-Sleep -Seconds 5
    }
}

# Optional legacy Serveo fallback
$KeyPath = Join-Path $RepoRoot "data\tunnel_ed25519"
$SubFile = Join-Path $RepoRoot "data\tunnel_subdomain.txt"
if (-not $Subdomain -and (Test-Path $SubFile)) {
    $Subdomain = (Get-Content $SubFile -Raw).Trim()
}
if (-not (Test-Path $KeyPath)) {
    ssh-keygen -t ed25519 -f $KeyPath -N '""' -C "ai-tech-atlas-local"
}
while ($true) {
    ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=NUL -o ServerAliveInterval=30 `
        -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes -i $KeyPath `
        -R "${Subdomain}:80:127.0.0.1:${LocalPort}" serveo.net
    Start-Sleep -Seconds 3
}
