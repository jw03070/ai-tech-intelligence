# AI Tech Atlas — Zero-UAC Windows Boot Auto-Start Registrar (ADR-0001)
# Registers/removes a silent user-level Startup shortcut (no Administrator / UAC popup required).
param(
    [switch]$Uninstall
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$StartupDir = [Environment]::GetFolderPath("Startup")
$VbsPath = Join-Path $StartupDir "AI-Tech-Atlas-AutoStart.vbs"
$DevScript = Join-Path $RepoRoot "scripts\dev.ps1"

if ($Uninstall) {
    if (Test-Path $VbsPath) {
        Remove-Item -Path $VbsPath -Force
        Write-Host "Removed Windows boot auto-start entry: $VbsPath" -ForegroundColor Yellow
    } else {
        Write-Host "No Windows boot auto-start entry found." -ForegroundColor DarkGray
    }
    exit 0
}

$vbsContent = @"
Set WshShell = CreateObject("WScript.Shell")
WshShell.Run "powershell.exe -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File ""$DevScript"" -Mode prod -Hidden", 0, False
"@

Set-Content -Path $VbsPath -Value $vbsContent -Encoding ASCII
Write-Host "Registered zero-UAC Windows boot auto-start successfully!" -ForegroundColor Green
Write-Host "  Startup File : $VbsPath"
Write-Host "  Launches     : FastAPI (:8000) + Next.js PWA (:3000) + Fixed Mobile Tunnel on login"
Write-Host "  To disable   : powershell -File scripts\register_startup.ps1 -Uninstall"
