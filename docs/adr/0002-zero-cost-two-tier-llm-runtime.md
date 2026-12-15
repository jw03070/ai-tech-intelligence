# ADR-0002: 추가 비용 \$0 원칙을 위한 2-Tier 파이프라인 및 4단계 LLMProvider 체인

- **상태**: Accepted
- **작성일**: 2026-12-16
- **관련 문서**: [concept-v0.2.md](../product/concept-v0.2.md) 8.1절, 9장

## 1. 배경 및 문제 (Context)

1. 사용자는 이미 ChatGPT Plus 및 Google AI Pro를 구독 중이며, 앱 운영을 위해 별도 유료 종량제 LLM API 비용을 지출하지 않는 **`HARD_COST_CAP_USD = 0.0`** 원칙을 채택했다.
2. 사전 기술 조사 결과:
   - **OpenAI Codex CLI (`codex exec`)**는 ChatGPT Plus의 5시간 롤링 윈도우 및 주간 쿼터를 웹 대화형 세션과 공유하므로, 매시간 다량의 논문을 무인 분석하면 사용자의 본업 대화 쿼터가 고갈될 위험이 있다.
   - **Google Gemini CLI (`gemini -p`)**는 비대화형 JSON 출력을 지원하나, 매 프로세스 기동 시 콜드 컨텍스트로 인해 토큰 소모량이 증가하며 소비자 구독 티어의 CLI 쿼터 매핑을 실제 계정에서 검증해야 한다.
3. 비공식 웹 UI 자동화, 쿠키/세션 탈취, 이용약관 위반 우회는 보안 및 정책상 절대 허용하지 않는다.

## 2. 결정 사항 (Decision)

### 2.1 쿼터 보호형 2-Tier 파이프라인 분리

1. **Tier 1 — 무제한 결정론적 파이프라인 (`0 LLM Calls`)**:
   - `Collector → Normalizer → Deduplicator → RuleRanker` 전 과정을 순수 Python 규칙(택소노미 키워드 매칭, BM25/TF 가중치, 카테고리, 추적 연구진/저장소, 릴리스 중요도)으로 실행한다.
   - 부팅 시 수백 건의 누락 논문을 Catch-up 수집하더라도 LLM 쿼터 소비는 `0`이다.
2. **Tier 2 — 예산 제어형 LLM 분석 큐 (`LLMJobQueue`)**:
   - Tier 1에서 `rule_score >= 65` 이상으로 선별된 상위 후보만 `pending_analysis` 큐에 등록한다.
   - 사용자의 대화형 구독 쿼터 보호를 위해 아래 기본 스로틀링 상한을 강제한다(설정 파일에서 조정 가능):
     - `MAX_AUTO_JOBS_PER_HOUR = 3`
     - `MAX_AUTO_JOBS_PER_5H_WINDOW = 5`
     - `MAX_AUTO_JOBS_PER_DAY = 11` (심층 분석 10건 + 일간 브리핑 1건)

### 2.2 교체 가능한 4단계 `LLMProvider` 우선순위 체인

모든 LLM 호출은 단일 `LLMProvider` 프로토콜과 Pydantic v2 스키마 검증기를 거치며, 아래 순서로 폴백한다.

1. **`GeminiCLIProvider` (1순위 배치 분석)**: 공식 `gemini` CLI 비대화형 JSON 호출. 논문 구조화 요약, 구어체 브리핑 대본(`spoken_script_ko`), 1차 퀴즈 초안 담당.
2. **`CodexCLIProvider` (2순위 정밀 검증)**: 공식 `codex exec --ephemeral --sandbox read-only --output-schema <schema.json>` 호출. 5시간 공유 쿼터 보호를 위해 일 3~5건 이내의 고난도 근거 대조(`Verifier`) 및 Study 문서 수정 Diff 작성에만 제한 할당.
3. **`GeminiFreeAPIProvider` (3순위 선택적 공식 무료 티어)**: 과금 수단이 연결되지 않은 프로젝트의 Google AI Studio 무료 티어 키가 설정된 경우에 한해 경량 분류·대본 변환 수행.
4. **`WorkspaceQueueProvider` (4순위 100% 무과금 보장 폴백)**: 위 제공자들이 쿼터 소진(HTTP 429), 인증 만료, 미설치 상태일 때 작업을 폐기하지 않고 `data/queues/pending_tasks/<job_id>.json`에 표준 프롬프트+원문 초록+출력 JSON Schema 번들로 직렬화한다. 사용자는 Antigravity 또는 Codex 대화형 세션에서 대기 작업 일괄 분석을 실행한 뒤 검증된 결과 JSON을 반입(`import`)할 수 있다.

### 2.3 보안 및 명령 주입 방어

- CLI 서브프로세스 호출 시 `shell=True`를 절대 사용하지 않는다(`asyncio.create_subprocess_exec` 인자 배열 고정).
- 외부 논문 제목·초록·코드는 명령행 인자 문자열에 직접 이어붙이지 않고 `stdin` 또는 격리된 임시 입력 파일로만 전달하며, 프롬프트 내 `<untrusted_source_data>` 태그로 감싸 지시문 실행을 차단한다.

## 3. 검토한 대안 (Alternatives Considered)

- **대안 A — 수집되는 모든 논문에 즉시 LLM 호출**: 하루 수백 건의 arXiv 프리프린트로 인해 구독 쿼터가 수십 분 내에 고갈되므로 기각.
- **대안 B — 로컬 소형 오픈웨이트 모델(Ollama 7B/8B) 단독 사용**: 비용은 \$0이나 개인 PC GPU 자원 점유가 크고 최신 논문 수식·실험 조건 정밀 분석 품질이 프론티어 모델보다 낮다. 단, `LLMProvider` 인터페이스를 통해 추후 선택적 보조 제공자(`LocalModelProvider`)로 쉽게 추가할 수 있게 열어 둔다.

## 4. 결과 및 가드레일 (Consequences)

- **장점**: 추가 비용 \$0를 100% 보장하면서도 사용자의 본업용 ChatGPT Plus / Google AI Pro 웹 쿼터를 안전하게 보호하고, 최악의 쿼터 소진 상황에서도 `WorkspaceQueueProvider`를 통해 데이터 파이프라인이 멈추지 않는다.
- **선행 검증**: Phase 0에서 현재 PC에 설치·인증된 CLI의 비대화형 JSON 응답 구조와 종료 코드를 실측 테스트한다.
