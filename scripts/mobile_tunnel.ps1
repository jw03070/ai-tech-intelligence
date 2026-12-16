<#
.SYNOPSIS
    Starts a persistent, auto-reconnecting fixed-URL HTTPS mobile tunnel via built-in OpenSSH + Serveo.
    Private SSH key and subdomain are stored locally inside gitignored `data/` (ADR-0005).
#>
param(
    [int]$LocalPort = 3000,
    [string]$Subdomain = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$KeyPath = Join-Path $RepoRoot "data\tunnel_ed25519"
$SubFile = Join-Path $RepoRoot "data\tunnel_subdomain.txt"

if (-not $Subdomain) {
    if (Test-Path $SubFile) {
        $Subdomain = (Get-Content $SubFile -Raw).Trim()
    } else {
        Write-Error "Set -Subdomain <name> or write your reserved subdomain into data\tunnel_subdomain.txt"
        exit 1
    }
}

if (-not (Test-Path $KeyPath)) {
    Write-Host "Generating local SSH key at data\tunnel_ed25519..."
    ssh-keygen -t ed25519 -f $KeyPath -N '""' -C "ai-tech-atlas-local"
}

Write-Host "Connecting fixed mobile HTTPS tunnel: https://$Subdomain.serveousercontent.com -> 127.0.0.1:$LocalPort"
while ($true) {
    ssh -o StrictHostKeyChecking=no `
        -o UserKnownHostsFile=NUL `
        -o ServerAliveInterval=30 `
        -o ServerAliveCountMax=3 `
        -o ExitOnForwardFailure=yes `
        -i $KeyPath `
        -R "${Subdomain}:80:127.0.0.1:${LocalPort}" `
        serveo.net
    Write-Host "Tunnel disconnected. Reconnecting in 3s..."
    Start-Sleep -Seconds 3
}
