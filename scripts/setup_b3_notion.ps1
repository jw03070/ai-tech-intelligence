<#
.SYNOPSIS
    AI Tech Atlas B-3 Setup: Safely save NOTION_TOKEN and NOTION_PORTFOLIO_PARENT_PAGE_ID to local .env and verify.
#>
param(
    [switch]$TestOnly
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$EnvPath = Join-Path $RepoRoot ".env"
$ExamplePath = Join-Path $RepoRoot ".env.example"

if (-not (Test-Path $EnvPath)) {
    Copy-Item $ExamplePath $EnvPath
}

if (-not $TestOnly) {
    Write-Host ""
    Write-Host "=== AI Tech Atlas B-3: Notion 공식 API 단방향 발행 설정 ===" -ForegroundColor Cyan
    Write-Host "1. https://www.notion.so/profile/integrations 접속 -> '새 API 통합' 생성 -> 시크릿 토큰(ntn_...) 복사"
    Write-Host "2. Notion에서 노트를 모아둘 상위 페이지 열기 -> 우측 상단 '...' -> '연결(Connections)'에서 방금 만든 통합 추가"
    Write-Host "3. 그 상위 페이지의 URL(또는 페이지 ID)을 복사"
    Write-Host ""

    $secTok = Read-Host -Prompt "NOTION_TOKEN 입력 (ntn_... / 입력 내용 숨김)" -AsSecureString
    $bstr = [System.Runtime.InteropServices.Marshal]::SecureStringToBSTR($secTok)
    try {
        $plainTok = [System.Runtime.InteropServices.Marshal]::PtrToStringAuto($bstr).Trim()
    } finally {
        [System.Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr)
    }

    $rawPage = (Read-Host -Prompt "상위 Notion 페이지 URL 또는 ID 붙여넣기").Trim()

    if ([string]::IsNullOrWhiteSpace($plainTok) -or [string]::IsNullOrWhiteSpace($rawPage)) {
        Write-Host "[Abort] 토큰 또는 페이지 ID가 비어 있어 .env를 변경하지 않았습니다." -ForegroundColor Yellow
        exit 1
    }

    $lines = Get-Content $EnvPath -Encoding UTF8
    $seenTok = $false
    $seenPage = $false
    $newLines = foreach ($line in $lines) {
        if ($line -match '^\s*NOTION_TOKEN=') {
            $seenTok = $true
            "NOTION_TOKEN=""$plainTok"""
        } elseif ($line -match '^\s*NOTION_PORTFOLIO_PARENT_PAGE_ID=') {
            $seenPage = $true
            "NOTION_PORTFOLIO_PARENT_PAGE_ID=""$rawPage"""
        } else {
            $line
        }
    }
    if (-not $seenTok) { $newLines += "NOTION_TOKEN=""$plainTok""" }
    if (-not $seenPage) { $newLines += "NOTION_PORTFOLIO_PARENT_PAGE_ID=""$rawPage""" }
    Set-Content -Path $EnvPath -Value $newLines -Encoding UTF8
    Write-Host "[Saved] .env에 Notion 설정을 안전하게 저장했습니다 (Git 추적 제외)." -ForegroundColor Green
}

Write-Host ""
Write-Host "[Verify] Notion 공식 API 연결 테스트 실행 중..." -ForegroundColor Cyan
Push-Location $RepoRoot
try {
    & uv run python scripts/verify_notion_api.py
    $code = $LASTEXITCODE
} finally {
    Pop-Location
}
exit $code
