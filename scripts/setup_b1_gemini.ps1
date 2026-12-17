<#
.SYNOPSIS
    AI Tech Atlas B-1 Setup: Safely save Google AI Studio GEMINI_FREE_API_KEY into local .env and verify.
.DESCRIPTION
    - Masks input so your API key is never echoed or saved to shell history.
    - Writes ONLY to local .env (strictly excluded from Git by .gitignore & ADR-0005).
    - Runs a $0 live smoke test against gemini-2.5-flash and optionally analyzes 1 queued radar paper.
#>
param(
    [switch]$TestOnly,
    [switch]$DrainOne
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$EnvPath = Join-Path $RepoRoot ".env"
$ExamplePath = Join-Path $RepoRoot ".env.example"

if (-not (Test-Path $EnvPath)) {
    Copy-Item $ExamplePath $EnvPath
    Write-Host "[Init] Created local .env from .env.example" -ForegroundColor Cyan
}

if (-not $TestOnly) {
    Write-Host ""
    Write-Host "=== AI Tech Atlas B-1: Google AI Studio 무료 API 키 등록 ===" -ForegroundColor Cyan
    Write-Host "1. https://aistudio.google.com/apikey 접속 (결제 카드 불필요, 무료 프로젝트 사용)"
    Write-Host "2. 'API 키 만들기' 클릭 후 복사한 키를 아래에 붙여넣고 Enter를 누르세요 (입력 내용은 숨겨집니다)."
    Write-Host ""
    $secure = Read-Host -Prompt "GEMINI_FREE_API_KEY 입력" -AsSecureString
    $bstr = [System.Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
    try {
        $plainKey = [System.Runtime.InteropServices.Marshal]::PtrToStringAuto($bstr).Trim()
    } finally {
        [System.Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr)
    }

    if ([string]::IsNullOrWhiteSpace($plainKey)) {
        Write-Host "[Abort] 빈 값이 입력되어 .env를 변경하지 않았습니다." -ForegroundColor Yellow
        exit 1
    }

    $lines = Get-Content $EnvPath -Encoding UTF8
    $updated = $false
    $newLines = foreach ($line in $lines) {
        if ($line -match '^\s*GEMINI_FREE_API_KEY=') {
            $updated = $true
            "GEMINI_FREE_API_KEY=""$plainKey"""
        } else {
            $line
        }
    }
    if (-not $updated) {
        $newLines += "GEMINI_FREE_API_KEY=""$plainKey"""
    }
    Set-Content -Path $EnvPath -Value $newLines -Encoding UTF8
    Write-Host "[Saved] .env에 GEMINI_FREE_API_KEY를 안전하게 저장했습니다 (Git 추적 제외)." -ForegroundColor Green
}

Write-Host ""
Write-Host "[Verify] $0 Gemini Free API 연결 테스트 실행 중..." -ForegroundColor Cyan
$pyArgs = @("run", "python", "scripts/verify_gemini_free_api.py")
if ($DrainOne) { $pyArgs += "--drain-one" }

Push-Location $RepoRoot
try {
    & uv @pyArgs
    $code = $LASTEXITCODE
} finally {
    Pop-Location
}

if ($code -eq 0) {
    Write-Host ""
    Write-Host "[Done] 연결 성공! FastAPI 서버를 재시작하면 자동 심층 분석이 즉시 활성화됩니다." -ForegroundColor Green
}
exit $code
