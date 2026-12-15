# ADR-0005: Public 포트폴리오 모노레포와 로컬 개인 학습 데이터의 물리적 보안 경계

- **상태**: Accepted
- **작성일**: 2026-12-16
- **관련 문서**: [concept-v0.2.md](../product/concept-v0.2.md) 13장, 14장

## 1. 배경 및 문제 (Context)

1. 시스템 설계, 수집·검증 파이프라인 코드, ADR, 자동화 테스트, 그리고 직접 검증을 마친 기술 노트는 처음부터 **Public GitHub 저장소**로 운영하여 AI 엔지니어링 포트폴리오로 활용한다.
2. 반면 사용자의 개인 학습 진도, 시험 점수·오답 노트, 구술 음성 녹음 파일, 아직 직접 읽고 검증하지 않은 `AI Draft` 교재, 로컬 API/CLI 인증 설정은 외부에 공개되어서는 안 된다.
3. 별도의 Private 저장소와 Public 저장소 두 개를 수동 동기화하면 1인 개발 유지보수 부담이 커진다.

## 2. 결정 사항 (Decision)

**단일 Public Git 모노레포(`ai-tech-intelligence`)** 구조를 사용하되, 디렉터리 수준에서 공개 영역과 로컬 전용 비공개 영역을 물리적으로 분리하고 다중 차단 장치를 둔다.

### 2.1 경로별 공개·비공개 경계

| 경로 | 공개 분류 | Git 추적 여부 | 저장 대상 |
|---|---|---|---|
| `apps/`, `workers/`, `tests/`, `scripts/` | Public | 추적함 | 프론트엔드·백엔드·수집기·에이전트 어댑터·테스트 코드 |
| `docs/product/`, `docs/architecture/`, `docs/adr/`, `docs/experiments/` | Public | 추적함 | 기획·설계·ADR 및 직접 수행한 공개 실험 보고서 |
| `knowledge/public/` | Public (`Class C`) | 추적함 | 사용자가 직접 검증·편집 후 `Class C` 공개 승인한 Markdown 기술 노트 |
| `knowledge/drafts/` | Local Private | **엄격 차단** | AI가 생성한 미검토 Study 초안 및 개인 학습용 교재 |
| `data/` | Local Private | **엄격 차단** | `platform.db`(SQLite: 개인 점수·오답·숙련도·세션), TTS/STT 오디오 파일, `queues/` 대기 작업 번들 |
| `.env`, `.env.local`, `*.pem`, `*secret*`, `*token*` | Secret | **엄격 차단** | 환경변수, GitHub PAT, Notion 토큰, MCP 인증 토큰 (`.env.example`만 Git 추적) |

### 2.2 유출 방지 3중 안전장치

1. **`.gitignore` 기본 차단**: 저장소 초기화 시점(코드 작성 이전)에 `data/`, `knowledge/drafts/`, `*.db`, `*.sqlite*`, `.env*`(`!.env.example`), 오디오·캐시 경로를 먼저 등록한다.
2. **Pre-commit 경로·시크릿 검사 스크립트**: 커밋 전 스테이징 목록에 금지 경로(`data/`, `knowledge/drafts/`), API 키 패턴, 또는 `visibility != 'public_verified'` 프론트매터가 있는 `knowledge/public/` 문서가 포함되면 커밋을 실패시킨다.
3. **Notion 단방향 싱크(One-way Sink)**: 로컬 SQLite + Markdown만 단일 원본(SSOT)으로 취급하며, Notion 발행 역시 `Class C` 승인된 문서만 지정된 포트폴리오 페이지 하위로 단방향 내보내기/업데이트한다.

## 3. 결과 및 가드레일 (Consequences)

- **장점**: 단일 저장소에서 개발의 모든 히스토리와 ADR이 자연스럽게 포트폴리오로 축적되면서도, 개인 학습 기록과 미검증 AI 초안이 외부에 노출될 위험을 구조적으로 차단한다.
