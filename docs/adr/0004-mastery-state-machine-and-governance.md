# ADR-0004: 7단계 결정론적 숙련도 상태 머신 v1 및 3단계 지식 발행 승인 거버넌스

- **상태**: Accepted
- **작성일**: 2026-12-16
- **관련 문서**: [concept-v0.2.md](../product/concept-v0.2.md) 6장, 8.2절 · [study-curriculum-blueprint.md](../product/study-curriculum-blueprint.md)

## 1. 배경 및 문제 (Context)

1. 많은 학습 앱이 "문서를 끝까지 스크롤함"이나 불투명한 단일 점수만으로 숙련도를 표시하여, 실제 원리 설명 및 구현 능력과 괴리가 발생한다.
2. 반대로 신규 논문이 나올 때마다 AI 에이전트가 기존 Study 교재를 사용자 검토 없이 덮어쓰면 환각이나 미검증 주장이 지식 베이스에 누적되며, 이미 치른 시험의 채점 기준까지 흔들릴 수 있다.

## 2. 결정 사항 (Decision)

### 2.1 7단계 숙련도 상태 머신 v1 (Mastery State Machine)

열람 이력과 평가 통과 이력을 완전히 분리하고, 아래 결정론적 전이 조건을 적용한다.

| 상태 코드 | 표시명 | 진입 조건 |
|---|---|---|
| `unstarted` | 미학습 | 열람 및 평가 기록 없음 |
| `studying` | 학습 중 | Study 문서 열람, 오디오 청취, 또는 튜터 대화 1회 이상 (시험 미통과 시 최대 도달 한계) |
| `concept_understood` | 개념 이해 | `Lv.1~2` 단원 퀴즈 누적 최소 5문항 이상 응시 및 최근 세션 정답률 `>= 80%` |
| `principle_explainable` | 원리 설명 가능 | `concept_understood` 충족 + `Lv.3` 계산(수식·텐서 shape·복잡도) 및 서술·구술 평가(최소 3문항) 체크포인트 루브릭 평균 `>= 80%` |
| `applicable` | 응용 가능 | `principle_explainable` 충족 + `Lv.4` 병목 진단·트레이드오프 시나리오 평가 `>= 80%` 또는 격리 코딩 과제 단위 테스트 통과 |
| `research_ready` | 연구 수준 | `applicable` 충족 + `Lv.5` 원논문 실험·한계 비판 과제 통과 또는 직접 검증·재현한 실험 노트(`human_verified = true`) 연결 |
| `review_needed` | 복습 필요 | 기존 `peak_state`가 `concept_understood` 이상인 토픽에서 ① 재평가 점수 `< 75%` 발생, ② 하위 선수 개념 심각 오답 발생, 또는 ③ 복습 예정일(`due_at`) 경과 후 `+7일` 초과 미복습 시 전환 (`peak_state`는 보존하며 재평가 `>= 80%` 통과 시 즉시 복원) |

### 2.2 채점 투명성 및 간격 반복(Spaced Repetition) 규칙

- **불변 평가 스냅샷**: 모든 `Attempt`는 응시 시점의 `question_version`과 `document_version_id`를 고정 참조한다.
- **루브릭 공개 및 이의 정정**: 서술·구술 평가는 4~5개 핵심 개념 체크리스트 달성 여부를 항목별로 표시하며, 사용자가 AI 판정 오류를 발견하면 `override_score`와 사유를 기록해 즉시 정정할 수 있다.
- **복습 간격 조정**:
  - `>= 80%` 통과: `1일 → 3일 → 7일 → 14일 → 30일` 단계 전진
  - `70% ~ 79%`: 현재 간격 단계 유지
  - `< 70%`: `1일` 단계로 리셋 + 오답 문항과 연결된 `prerequisite` 선수 토픽에 복습 태스크 자동 생성

### 2.3 3단계 지식 발행 승인 거버넌스 (Class A / B / C)

1. **Class A (즉시 자동 반영)**: Radar 신규 수집 항목 등록, Study 문서 하단 `관련 신규 논문·코드 링크` 슬롯 추가, 일간 브리핑 초안 생성. 단, 모든 자동 생성물에는 `AI Draft` 및 검증 상태 배지를 강제 부착한다.
2. **Class B (1-Click Diff 승인 대기)**: 기존 Study 문서 본문 수정안(수식·설명·비교표·코드), 신규 토픽·선수 관계 간선 추가, 신규 생성 문항의 정식 문제은행 등록. `draft` 버전으로 격리 저장되며 UI에서 Unified Markdown Diff와 원문 근거(Section/Eq/Table)를 확인하고 승인해야 현재 버전으로 승격된다. 언제든 직전 승인 버전으로 원클릭 `Revert` 가능해야 한다.
3. **Class C (사용자 수동 검토·실행 전용)**: `knowledge/public/` 공개 승격, GitHub/Notion 외부 포트폴리오 발행, `Human Verified` / `Reproduced` 배지 부여, 외부 비서 `write` 권한 토큰 발급. 에이전트가 자동 실행할 수 없으며 사용자의 명시적 편집·승인 액션으로만 실행된다.

## 3. 결과 및 가드레일 (Consequences)

- **장점**: 숙련도 지표가 실제 설명·계산·응용 역량을 정직하게 반영하며, Living Knowledge 자동 갱신과 지식 베이스 무결성·포트폴리오 진실성을 동시에 달성한다.
