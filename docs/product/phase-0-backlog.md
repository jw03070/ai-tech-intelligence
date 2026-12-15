# Phase 0 실행 이슈 백로그 — 환경 구성 및 핵심 기술 검증 (PoC)

> **기준 문서**: [concept-v0.2.md](./concept-v0.2.md) 15~16장 · [AGENTS.md](../../AGENTS.md)
> **원칙**: 16장 협업 규칙 1번에 따라 모든 구현 작업을 검증 가능한 작은 이슈로 분해하고 완료 기준(DoD)을 사전 정의한다.

---

## 이슈 요약 매트릭스

| 이슈 ID | 제목 | 선행 의존성 | 핵심 산출물 | 상태 |
|---|---|---|---|---|
| `P0-00` | 컨셉 v0.2 확정, Study 블루프린트 및 ADR 5종 초기화 | 없음 | `docs/product/*`, `docs/adr/0001~0005`, `AGENTS.md`, `.gitignore` | **Done** |
| `P0-01` | Windows 로컬 경량 개발 툴체인 구성 및 Git 저장소 초기화 | `P0-00` | `git`, `Python 3.12 + uv`, `Node.js 22 LTS + pnpm`, `.env.example`, pre-commit 가드 | **Done** |
| `P0-02` | 모노레포 기본 스캐폴딩 (`apps/api`, `apps/web`, `workers`, `tests`) | `P0-01` | `pyproject.toml`, `package.json`, `scripts/dev.ps1`, 기본 헬스체크 테스트 | **Done** |
| `P0-03` | \$0 4단계 `LLMProvider` 인터페이스 및 구독 CLI 비대화형 PoC | `P0-02` | `LLMProvider` 프로토콜, `MockProvider`, `WorkspaceQueueProvider`, CLI 실측 리포트 | **Done** |
| `P0-04` | Tier 1 공식 소스(arXiv, GitHub, Hugging Face, Lab RSS) 접근 및 Rate-Limit PoC | `P0-02` | 소스별 응답 스키마 샘플, Rate-limit/ETag 정책 검증 스크립트 및 테스트 픽스처 | **Done** |
| `P0-05` | SQLite 핵심 논리 스키마(WAL, FTS5) 및 영속 작업 큐(`jobs`) 마이그레이션 | `P0-02` | SQLite 초기화·마이그레이션 모듈, 5대 도메인·21개 모듈 시드 로더, 스키마 테스트 | **Done** |
| `P0-06` | 무료 신경망 TTS(`edge-tts`) 구어 대본 오디오 변환 및 PWA 오프라인 캐시 PoC | `P0-02` | 샘플 `spoken_script_ko` → 오디오 생성 스크립트 및 모바일 오프라인 재생 검증 | **Done** |

---

## 이슈별 상세 범위 및 완료 기준 (Definition of Done)

### `P0-01` — Windows 로컬 경량 개발 툴체인 구성 및 Git 저장소 초기화

- **배경**: 사전 환경 점검 결과 로컬 PC에 `winget`은 설치되어 있으나 `git`, 정식 `python`, `uv`, `node`, `pnpm`이 아직 설치되어 있지 않다.
- **작업 내용**:
  1. `winget`을 이용해 `Git.Git`, `Python.Python.3.12`, `astral-sh.uv`, `OpenJS.NodeJS.LTS`를 설치하고 `pnpm`(`corepack enable`)을 활성화한다.
  2. `git init -b main`으로 로컬 Git 저장소를 초기화한다.
  3. `.env.example`과 스테이징 보안 검사 스크립트(`scripts/check_public_boundary.py` 또는 PowerShell 훅)를 작성하여 `data/`, `knowledge/drafts/`, `.env`가 절대 커밋되지 않게 강제한다.
- **완료 기준 (DoD)**:
  - `git --version`, `uv --version`, `python --version`, `node --version`, `pnpm --version` 모두 정상 출력
  - 금지 경로(`data/test.db`, `knowledge/drafts/sample.md`)가 `git check-ignore` 및 경계 검사 스크립트에서 100% 차단됨을 확인

---

### `P0-02` — 모노레포 기본 스캐폴딩 및 원클릭 로컬 기동 스크립트

- **작업 내용**:
  1. Python 워크스페이스(`pyproject.toml`: `fastapi`, `pydantic`, `httpx`, `pytest`, `ruff`) 및 `apps/api`, `workers/`, `tests/` 패키지 골격을 생성한다.
  2. Next.js + TypeScript + Tailwind CSS(`apps/web`) 초기 앱을 구성한다.
  3. Docker 없이 Windows에서 백엔드와 프론트엔드를 한 번에 실행·종료하는 `scripts/dev.ps1`을 작성한다.
- **완료 기준 (DoD)**:
  - `uv run pytest` 통과 (`GET /api/v1/health` 200 응답 검증)
  - `pnpm --dir apps/web build` 및 타입체크(`tsc --noEmit`) 오류 0건

---

### `P0-03` — \$0 4단계 `LLMProvider` 어댑터 및 구독 CLI 비대화형 PoC ([ADR-0002](../adr/0002-zero-cost-two-tier-llm-runtime.md))

- **작업 내용**:
  1. `workers/agents/providers/`에 `LLMProvider` 프로토콜, Pydantic 출력 검증기, 5시간/일일 예산 스로틀러(`QuotaBudgetGuard`), `MockProvider`, `WorkspaceQueueProvider`를 구현한다.
  2. 로컬에 `gemini` CLI 및 `codex` CLI 설치·로그인 가능 여부를 확인하고, `shell=True` 없는 안전한 서브프로세스 어댑터(`GeminiCLIProvider`, `CodexCLIProvider`)로 샘플 논문 초록 1건의 구조화 JSON 추출을 실측한다.
  3. CLI 미설치·인증 만료·429 발생 시 작업이 데이터 유실 없이 `data/queues/pending_tasks/`에 직렬화되고, 반입 명령으로 DB/파이프라인에 반영되는 흐름을 단위 테스트로 검증한다.
- **완료 기준 (DoD)**:
  - `HARD_COST_CAP_USD = 0.0` 설정 하에 스키마 검증 성공·실패·429 폴백·프롬프트 인젝션 문자열 격리 단위 테스트 100% 통과
  - 실측 결과(응답 시간, 토큰/쿼터 동작, 활성 기본 제공자 순서)를 `docs/experiments/p0-llm-provider-poc.md`에 기록

---

### `P0-04` — Tier 1 공식 소스 접근성 및 증분 수집 조건 검증

- **작업 내용**:
  1. arXiv API, Hugging Face Daily Papers API, GitHub Releases REST API, 주요 연구소 공식 RSS(OpenAI, Anthropic, DeepMind, Meta/DeepSeek/Qwen/NVIDIA 등), Hacker News Algolia API에 대해 실제 HTTP 응답 형식, `ETag`/`If-Modified-Since` 지원 여부, Rate-limit 헤더를 확인한다.
  2. 네트워크 없이도 반복 테스트할 수 있도록 익명화·경량화된 응답 픽스처를 `tests/fixtures/sources/`에 저장한다.
- **완료 기준 (DoD)**:
  - Tier 1 6개 소스별 엔드포인트·레이트리밋·접근 제약 검증 표 완성 및 픽스처 파싱 테스트 통과 (접근 불가 피드가 있을 경우 즉시 대체 공식 피드 지정)

---

### `P0-05` — SQLite 논리 스키마(WAL, FTS5) 및 택소노미 시드 초기화

- **작업 내용**:
  1. `data/platform.db`(로컬 전용)에 생성될 핵심 테이블(`sources`, `source_items`, `papers`, `tech_topics`, `topic_relations`, `study_documents`, `document_versions`, `radar_items`, `evidences`, `questions`, `attempts`, `skill_states`, `review_tasks`, `jobs`) DDL 및 FTS5 가상 테이블을 작성한다.
  2. [study-curriculum-blueprint.md](./study-curriculum-blueprint.md)에 정의된 **5대 도메인·21개 모듈·24개 정예 시드 토픽 메타데이터와 선수 지식 간선(`topic_relations`)**을 DB에 멱등 시딩(Idempotent Seeding)하는 스크립트를 작성한다.
- **완료 기준 (DoD)**:
  - 인메모리/임시 SQLite 대상 마이그레이션, FTS5 한글+영문 기술 용어 검색, 선수 지식 그래프 조회, `jobs` 상태 전이 단위 테스트 통과

---

### `P0-06` — 무료 TTS(`edge-tts`) 청취용 오디오 생성 및 오프라인 캐싱 PoC ([ADR-0003](../adr/0003-dual-mode-voice-tutor-and-mcp.md))

- **작업 내용**:
  1. 수식이 포함된 샘플 브리핑 문단을 구어체 `spoken_script_ko`로 변환한 뒤 `edge-tts` 한국어 음성으로 오디오 파일(`data/audio/...`)을 생성하는 모듈을 검증한다.
  2. 오디오 생성 실패 또는 오프라인 상태일 때 브라우저 `Web Speech API`로 매끄럽게 폴백되는지 확인한다.
- **완료 기준 (DoD)**:
  - 추가 비용 \$0로 3분 분량 샘플 브리핑 오디오 파일 생성 성공 및 생성 파일이 `.gitignore`에 의해 Git 추적에서 제외됨을 확인
