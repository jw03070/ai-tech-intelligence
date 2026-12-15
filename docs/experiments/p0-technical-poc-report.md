# Phase 0 기술 검증(PoC) 실측 보고서

- **실행 시각**: 2026-12-16
- **검증 범위**: `P0-03`(\$0 LLMProvider & 인젝션 격리), `P0-04`(Tier 1 공식 소스 7개 엔드포인트), `P0-05`(SQLite WAL/FTS5 & 24 시드), `P0-06`(`edge-tts` 무료 한국어 음성 합성)

## 1. SQLite 스키마 및 \$0 LLMProvider 체인 검증 (`P0-03`, `P0-05`)

- **시드 초기화 결과**: 토픽 `24`개, 선수 지식 간선 `24`개, Tier 1 소스 `6`개 정상 적재
- **로컬 CLI 감지 상태**: `gemini` CLI = `False`, `codex` CLI = `False`
- **프롬프트 인젝션 경계 태그 탈출 차단(`</untrusted_source_data>`)**: `True`
- **폴백 실행 결과**: `queued_workspace` (`provider_used = workspace_queue`, 대기 큐 번들 생성 = `True`, 과금 비용 = `\$0.00`)

## 2. Tier 1 공식 데이터 소스 실시간 응답 검증 (`P0-04`)

| 소스 프로브 | HTTP 상태 | 응답 시간 | 파싱 건수 | ETag 지원 | 잔여 Rate-Limit | 실제 수집 첫 항목 제목 (일부) |
|---|---:|---:|---:|---|---|---|
| `arxiv_api` | 200 | 577.5 ms | 3 | No | N/A | AtomHarness: Atomic-Level Harnessing for Efficient Agentic Robots |
| `huggingface_daily_papers` | 200 | 218.8 ms | 3 | Yes | N/A | HiDream Video: Advancing Physical and Causal Intelligence from Native Generation to Agenti |
| `github_vllm_releases` | 200 | 373.9 ms | 2 | Yes | 59 | v0.35.0 |
| `openai_news_rss` | 200 | 102.9 ms | 1467 | No | N/A | AI use is accelerating. So is the gap between companies. |
| `huggingface_blog_rss` | 200 | 265.7 ms | 937 | Yes | N/A | Building Robust and Domain-Adapted Tabular Foundation Models |
| `hackernews_algolia` | 200 | 416.7 ms | 3 | No | N/A | Show HN: Grad – open-source post-training stack for developers |
| `reddit_localllama_rss` | 404 | 216.1 ms | 0 | No | 0.0 |  |

## 3. 출퇴근 오디오 무료 신경망 TTS 검증 (`P0-06`)

- **음성 모델**: `ko-KR-SunHiNeural` (`edge-tts`, 추가 비용 `\$0.00`)
- **생성 파일**: `data\audio\p0_poc_briefing_ko.mp3` (`.gitignore`에 의해 Git 추적 자동 제외)
- **파일 크기 / 합성 지연**: `107424 bytes` / `1802.1 ms` (성공 여부: `True`)
