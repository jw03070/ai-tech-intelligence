# AI Tech Atlas (`ai-tech-intelligence`)

> **AI/LLM 연구자·개발자를 위한 살아 있는 기술 백과사전, 연구 동향 레이더, 출퇴근 음성 AI 튜터**

본 프로젝트는 최신 AI/LLM 논문·기술 보고서·오픈소스 릴리스를 수집·검증하여 **수식·텐서 shape·원리 구현 코드·안티패턴까지 담긴 고밀도 기술 지식 베이스(`Study`)**로 축적하고, **루브릭 기반 평가 및 간격 반복 복습(`Assessment & My Learning`)**과 **오프라인 출퇴근 음성 학습(`Commute Voice Studio & MCP`)**으로 연결하는 개인용 연구·학습 플랫폼입니다.

---

## 현재 구현 완료 현황 (v0.2 · Production Local-First PWA)

- **6대 도메인 고밀도 Study 백과사전 (총 36토픽 · 108문서 · 182문항 · 45 선수지식 DAG)**:
  - `LLM Basic` (6) · `Foundations for LLMs` (4) · `LLM Core` (9) · `LLM Applications` (10) · `AI Systems` (3) · `AI Hardware` (4)
  - 전 `Lv.3+` 문서 **5대 내실화 하드 게이트(G1 정량 병목 · G2 수식/Shape · G3 From-scratch 코드+프로덕션 매핑 · G4 대안 비교/When NOT to Use · G5 원전 근거/음성 스크립트)** 100% 통과 (`108/108`) + oEmbed 검증 유튜브 학습 영상 포함
- **2-Tier \$0 연구 동향 레이더 + Top-tier 학회 채택 논문 자동 수집**:
  - Tier 1 (LLM 호출 0회): arXiv, Hugging Face Daily, GitHub Releases, Frontier Lab RSS, HN/Reddit, **NeurIPS/ICML/ICLR/CVPR 공식 Accepted Lists + OpenAlex ACL/EMNLP/AAAI**, 프론티어 모델 기술 보고서 트래커, OpenAlex/ORCID 관심 연구자 추적
  - Tier 2 (추가 비용 \$0): 예산 보호 가드(`시간당 3건 · 5시간 5건 · 일일 11건`) 하에 4단계 `LLMProvider`(`CodexCLI` · `GeminiCLI` · `GeminiFreeAPI` · `WorkspaceQueue`)로 자동 구조화 심층 분석
- **모바일 핀테크 라이트 퍼스트 PWA & 출퇴근 음성 학습**:
  - 모바일 최적화 5탭 네비게이션, 1문항씩 집중 퀴즈 스텝퍼, AST 보안 격리 Python 코딩 과제 샌드박스, `Saved for Desk` 복습함, 자연스러운 한국어 신경망 TTS(`edge-tts` / Supertone), 오프라인 출퇴근 팩, PC OFF용 **정적 클라우드 미러 생성기**(`scripts/export_static_mirror.py`)
- **3단계 승인 거버넌스 & 공개 보안 경계 (ADR-0004 / ADR-0005)**:
  - `Class B` Diff 승인, `Class C` 직접 검증 노트 공개 및 공식 Notion API 단방향 발행, Pre-commit 훅 기반 개인 데이터(`data/`, `.env`, `knowledge/drafts/`) 100% 물리 격리

---

## 빠른 시작 (Windows 로컬 원클릭 실행)

```powershell
# 1. Python / Frontend 의존성 설치
uv sync --all-extras
pnpm --dir apps/web install

# 2. 환경 설정 (.env는 Git 추적 제외)
Copy-Item .env.example .env

# 3. 백엔드(:8000) + 프론트엔드(:3000) 통합 기동
powershell -ExecutionPolicy Bypass -File scripts\dev.ps1

# 4. 자동화 테스트 & 린트 검증
uv run ruff check apps workers scripts tests
uv run pytest -q
pnpm --dir apps/web typecheck
```

---

## 핵심 설계 특징

1. **LLM-Centric 고밀도 Study 커리큘럼**: `LLM Basic`, `Foundations for LLMs`, `LLM Core`, `LLM Applications`, `AI Systems`, `AI Hardware` 6대 영역을 선수 지식 그래프(45개 엣지)와 5대 내실화 하드 게이트로 관리합니다.
2. **추가 운영 비용 \$0 (`2-Tier Pipeline`)**: 수집·정규화·중복 제거·1차 스코어링(Tier 1)은 LLM 호출 없이 순수 Python 규칙으로 처리하고, 상위 선별 항목만 일일 예산 제한 하에 4단계 교체형 `LLMProvider`(`CodexCLI` / `GeminiCLI` → `GeminiFreeAPI` → `WorkspaceQueue`)로 분석합니다.
3. **간헐적 로컬 PC 가동 & 오프라인 출퇴근 PWA**: 상시 서버 없이 개인 Windows PC를 켜면 `Windowed Catch-up Scheduler`가 누락 구간을 자동 증분 수집하고, 스마트폰 `PWA Offline Commute Pack`에 브리핑 오디오·교재·복습 퀴즈를 캐싱하여 PC가 꺼진 출퇴근길에도 완벽히 동작합니다.
4. **엄격한 근거 분리 & 3단계 승인 거버넌스**: 원문 확인 사실(`Verified Fact`), 저자 주장(`Author Claim`), 커뮤니티 재현(`Community Report`), AI 가설(`AI Interpretation`)을 분리 표기하고, 본문 갱신(`Class B` Diff 승인)과 외부 포트폴리오 공개(`Class C` 직접 검증 전용)를 통제합니다.
5. **Public 포트폴리오 & 개인 데이터 물리 격리**: 아키텍처·코드·ADR·검증 완료 기술 노트(`knowledge/public/`)는 Public 저장소로 공개하고, 개인 학습 DB(`data/`)와 미검토 초안(`knowledge/drafts/`)은 로컬 비공개로 격리합니다.

---

## 문서 및 아키텍처 기준선

- **제품 기획 및 전체 명세**: [docs/product/concept-v0.2.md](./docs/product/concept-v0.2.md)
- **Study 마스터 커리큘럼 블루프린트**: [docs/product/study-curriculum-blueprint.md](./docs/product/study-curriculum-blueprint.md)
- **Phase 0 실행 이슈 백로그**: [docs/product/phase-0-backlog.md](./docs/product/phase-0-backlog.md)
- **에이전트 협업 규칙**: [AGENTS.md](./AGENTS.md)
- **Architecture Decision Records (ADR)**:
  - [ADR-0001: 간헐적 로컬 PC 가동 대응 및 오프라인 출퇴근 PWA 아키텍처](./docs/adr/0001-local-on-demand-and-offline-commute-pwa.md)
  - [ADR-0002: 추가 비용 \$0 원칙을 위한 2-Tier 파이프라인 및 4단계 LLMProvider 체인](./docs/adr/0002-zero-cost-two-tier-llm-runtime.md)
  - [ADR-0003: 출퇴근 음성 학습을 위한 Dual-Mode AI Tutor 및 권한 분리형 REST/MCP 설계](./docs/adr/0003-dual-mode-voice-tutor-and-mcp.md)
  - [ADR-0004: 7단계 결정론적 숙련도 상태 머신 v1 및 3단계 지식 발행 승인 거버넌스](./docs/adr/0004-mastery-state-machine-and-governance.md)
  - [ADR-0005: Public 포트폴리오 모노레포와 로컬 개인 학습 데이터의 물리적 보안 경계](./docs/adr/0005-public-monorepo-private-data-boundary.md)

---

## 목표 디렉터리 구조

```text
ai-tech-intelligence/
├── apps/
│   ├── web/            # Next.js + TypeScript + Tailwind + PWA (Offline Commute Pack)
│   └── api/            # FastAPI + Pydantic v2 + SQLite FTS5 + FastMCP
├── workers/
│   ├── collectors/     # arXiv, Hugging Face, GitHub, Frontier Labs, HN/Reddit 수집기
│   ├── pipeline/       # 정규화, 중복 제거, 규칙 랭커, Windowed Catch-up Scheduler
│   └── agents/         # 4단계 $0 LLMProvider 어댑터, 연구 분석기, 근거 검증기
├── knowledge/
│   ├── public/         # [Git 추적] 직접 검증·편집 완료된 공개 기술 문서 (Class C)
│   └── drafts/         # [Git 제외] 미검토 AI 초안 및 개인 학습용 비공개 노트
├── data/               # [Git 제외] 로컬 SQLite DB(platform.db), TTS 오디오 캐시, 대기 큐
├── docs/               # 제품 명세, 아키텍처, ADR, 직접 수행한 실험 보고서
├── tests/              # 단위·통합·스키마·보안 경계 자동화 테스트
├── scripts/            # Windows 로컬 실행(dev.ps1), Pre-commit 보안 검사, PoC 스크립트
└── AGENTS.md           # 코딩·분석 에이전트 작업 규칙 및 가드레일
```

---

## 개발 로드맵 완료 내역

- **Phase 0**: 로컬 개발 런타임 구성, 저장소·ADR-0005 가드레일 초기화, 구독 CLI 비대화형 출력 및 Tier 1 수집 PoC ✅
- **Phase 1**: Radar MVP (SQLite + FTS5, `Windowed Catch-up Scheduler`, Tier 1 수집·중복 제거·규칙 선별, Top-tier 학회 채택 리스트 연동) ✅
- **Phase 2**: Study MVP (6대 도메인 택소노미·45개 선수 지식 그래프, 36토픽 108문서 전량 5대 내실화 하드 게이트 통과, 수식·코드·유튜브 뷰어) ✅
- **Phase 3**: Assessment & My Learning (루브릭 평가, 이의 정정, 7단계 숙련도 상태 머신, `1/3/7/14/30일` 간격 반복, 모바일 1문항 퀴즈 스텝퍼) ✅
- **Phase 4**: Living Knowledge & Insight (`Class A/B` 문서 갱신 Diff 워크플로, 프론티어 모델 기술 보고서 트래커, OpenAlex/ORCID 관심 연구자 추적) ✅
- **Phase 5**: Dual-Mode AI Tutor (한국어 신경망 TTS, 모바일 `PWA Offline Commute Pack` 오프라인 동기화, `Saved for Desk` 큐, FastMCP) ✅
- **Phase 6**: Portfolio 발행 (`Class C` 공개 승격 자동 검사, 공식 Notion API 단방향 발행, PC OFF용 정적 클라우드 미러 생성기) ✅
- **Phase 7**: Wave 2 전체 시드 확장 (`Foundations`/`AI Hardware` 확장 완료), AST 격리 코딩 과제 샌드박스 러너, Windows 자동 기동 통합 ✅
