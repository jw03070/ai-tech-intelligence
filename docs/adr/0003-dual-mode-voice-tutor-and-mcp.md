# ADR-0003: 출퇴근 음성 학습을 위한 Dual-Mode AI Tutor 및 권한 분리형 REST/MCP 설계

- **상태**: Accepted
- **작성일**: 2026-12-16
- **관련 문서**: [concept-v0.2.md](../product/concept-v0.2.md) 7장, 11.2절

## 1. 배경 및 문제 (Context)

1. 출퇴근 시간(차량 운전 또는 대중교통 이동)에 음성으로 일간 연구 브리핑을 듣고, 기술 원리를 토론하며, 구술 복습을 진행하는 것이 핵심 사용 목적이다.
2. 그러나 상용 모바일 AI 앱(ChatGPT 모바일 실시간 Voice Mode, Gemini Live 등)은 음성 스트리밍 도중 외부 Custom GPT Action이나 원격 MCP 서버를 실시간 호출하는 기능에 플랫폼별 제약이 존재한다.
3. 또한 외출 중에는 집 로컬 PC가 꺼져 있는 경우가 많아, 실시간 원격 서버 호출에만 의존하면 출퇴근 음성 학습이 작동하지 않는다.

## 2. 결정 사항 (Decision)

특정 외부 비서 앱에 종속되지 않도록 **모바일 PWA 내장 음성 스튜디오(Mode A)**와 **외부 AI 비서 표준 연동(Mode B)**을 결합한 **Dual-Mode 아키텍처**를 채택한다.

### 2.1 Mode A — 모바일 PWA 내장 `Commute Voice Studio` (오프라인 기본 주력)

1. **시각 본문과 청취 대본(`spoken_script_ko`)의 분리**:
   - 모든 브리핑과 Study 단원 요약은 눈으로 읽는 Markdown과 별도로, LaTeX 수식·텐서 shape·비교표를 자연스러운 한국어+영문 기술 용어 구어체로 풀어쓴 `spoken_script_ko`를 생성한다.
2. **\$0 신경망 오디오 사전 생성 + 브라우저 음성 폴백**:
   - PC 가동 시 백엔드에서 무료 `edge-tts`로 브리핑 및 핵심 요약 MP3/Opus 오디오를 사전 생성하여 `Offline Commute Pack`에 포함한다.
   - 사전 생성 오디오가 없는 항목은 모바일 브라우저 내장 `Web Speech API (speechSynthesis)`로 즉시 읽어준다.
3. **핸즈프리 제어 및 안전 규칙**:
   - `MediaSession API`를 구현하여 스마트폰 잠금화면, 차량 블루투스, 이어폰 버튼만으로 재생/일시정지/이전·다음 세그먼트 이동을 지원한다.
   - 긴 코드 작성이나 복잡한 수식 유도 문항은 음성 모드에서 자동 제외하고 `Saved for Desk` 큐로 분류한다.
4. **음성 구술 응답 처리**:
   - 브라우저 `SpeechRecognition` 무료 STT 또는 오디오 녹음 후 PC 재연결 시 로컬 전사·루브릭 채점을 수행한다.

### 2.2 Mode B — 외부 AI 비서 연동 (`One-Tap Context Packet` + `REST/FastMCP`)

1. **원탭 외부 음성 비서 컨텍스트 패킷 (`One-Tap Voice Prompt`)**:
   - 서버 연결이 없는 외출 중에도 ChatGPT 모바일 음성 모드나 Gemini Live로 자유로운 양방향 기술 토론·압박 구술면접을 진행할 수 있도록, PWA에서 버튼 한 번으로 `오늘의 브리핑 요약 + 현재 복습 토픽 핵심 근거 + 나의 최근 오개념 + 구술 채점 기준`이 구조화된 프롬프트 패킷을 복사/공유 시트로 전달한다.
2. **동일 서비스 계층 기반 REST API + `FastMCP` 서버**:
   - PC 가동 시 로컬 코딩 에이전트나 원격 MCP 클라이언트가 접근할 수 있도록 FastAPI 서비스 계층을 공유하는 OpenAPI 3.1 REST 엔드포인트와 `FastMCP` 서버를 구현한다.
   - **최소 권한 분리**:
     - `read` 토큰: 브리핑·지식 검색·학습 상태·출제 문항(정답 제외) 조회만 허용
     - `write` 토큰: 퀴즈 답안 제출(`submit_quiz_answer`) 및 학습 세션 기록(`record_learning_session`) 허용, 호출 시 반드시 `user_confirmed=true` 인자와 감사 로그(`audit_log`) 기록을 강제

## 3. 검토한 대안 (Alternatives Considered)

- **대안 A — 외부 상용 음성 비서의 실시간 MCP 도구 호출만 단독 지원**: 모바일 음성 모드의 도구 호출 제한 및 집 PC 종료 시 사용 불가 문제로 실사용성이 크게 떨어져 기각.
- **대안 B — OpenAI Realtime Voice API 등 유료 양방향 음성 스트리밍 API 직접 연동**: 분당 오디오 토큰 과금이 크므로 \$0 비용 원칙에 위배되어 기각.

## 4. 결과 및 가드레일 (Consequences)

- **장점**: 추가 비용 \$0, 집 PC 전원 종료, 특정 상용 AI 앱의 정책 변화와 무관하게 언제나 작동하는 출퇴근 음성 학습 환경을 확보하면서도 표준 MCP 확장성을 함께 갖출 수 있다.
