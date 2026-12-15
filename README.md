# AI Tech Atlas (`ai-tech-intelligence`)

> **AI/LLM 연구자·개발자를 위한 살아 있는 기술 백과사전, 연구 동향 레이더, 출퇴근 음성 AI 튜터**

본 프로젝트는 최신 AI/LLM 논문·기술 보고서·오픈소스 릴리스를 수집·검증하여 **수식·텐서 shape·원리 구현 코드·안티패턴까지 담긴 고밀도 기술 지식 베이스(`Study`)**로 축적하고, **루브릭 기반 평가 및 간격 반복 복습(`Assessment & My Learning`)**과 **오프라인 출퇴근 음성 학습(`Commute Voice Studio & MCP`)**으로 연결하는 개인용 연구·학습 플랫폼입니다.

---

## 핵심 설계 특징

1. **LLM-Centric 고밀도 Study 커리큘럼**: `Foundations for LLMs`, `LLM Core (7모듈)`, `LLM Applications (6모듈)`, `AI Systems`, `AI Hardware` 5대 영역을 선수 지식 그래프와 5대 내실화 하드 게이트(정량 병목·수식/Shape·From-scratch 코드+프로덕션 매핑·안티패턴·원전 근거)로 관리합니다.
2. **추가 운영 비용 \$0 (`2-Tier Pipeline`)**: 수집·정규화·중복 제거·1차 스코어링(Tier 1)은 LLM 호출 없이 순수 Python 규칙으로 처리하고, 상위 선별 항목만 일일 예산 제한 하에 4단계 교체형 `LLMProvider`(`GeminiCLI` → `CodexCLI` → `GeminiFreeAPI` → `WorkspaceQueue`)로 분석합니다.
3. **간헐적 로컬 PC 가동 & 오프라인 출퇴근 PWA**: 상시 서버 없이 개인 Windows PC를 켜면 `Windowed Catch-up Scheduler`가 누락 구간을 자동 증분 수집하고, 스마트폰 `PWA Offline Commute Pack`에 브리핑 오디오(`edge-tts`)·교재·복습 퀴즈를 캐싱하여 PC가 꺼진 출퇴근길에도 완벽히 동작합니다.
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

## 개발 로드맵 요약

- **Phase 0**: 로컬 개발 런타임 구성, 저장소·가드레일 초기화, 구독 CLI 비대화형 출력 및 Tier 1 수집 API PoC *(현재 단계)*
- **Phase 1**: Radar MVP (SQLite + FTS5, `Windowed Catch-up Scheduler`, Tier 1 수집·중복 제거·규칙 선별, 피드 UI)
- **Phase 2**: Study MVP (5대 도메인 택소노미·선수 지식 그래프, Wave 1 정예 시드 및 5대 내실화 게이트, 수식·코드 뷰어)
- **Phase 3**: Assessment & My Learning (루브릭 평가, 이의 정정, 7단계 숙련도 상태 머신, `1/3/7/14/30일` 간격 반복)
- **Phase 4**: Living Knowledge & Insight (`Class A/B` 문서 갱신 Diff 워크플로, 4종 근거 분리 일간·주간 리포트)
- **Phase 5**: Dual-Mode AI Tutor (`edge-tts` 오디오, 모바일 `PWA Offline Commute Pack` 오프라인 동기화, 원탭 패킷, FastMCP)
- **Phase 6**: Portfolio 발행 (`Class C` 공개 승격 자동 검사, Notion 호환 번들 및 공식 API 단방향 발행)
- **Phase 7**: Wave 2 전체 시드 확장, Tier 2 학회(OpenReview/ACL/DBLP) 연동, 격리 코딩 과제 러너 고도화
