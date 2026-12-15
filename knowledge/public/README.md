# Public Verified Knowledge Base (`Class C`)

이 디렉터리(`knowledge/public/`)는 Public GitHub 포트폴리오로 공개되는 기술 문서 전용 경로입니다([ADR-0004](../../docs/adr/0004-mastery-state-machine-and-governance.md), [ADR-0005](../../docs/adr/0005-public-monorepo-private-data-boundary.md)).

## 등록 규칙

1. AI 에이전트가 자동 생성하거나 수정한 초안은 로컬 전용 비공개 경로인 `knowledge/drafts/`에 저장됩니다.
2. 사용자가 직접 원문 수식·코드·실험 근거를 검토하고 개인 인사이트를 반영하여 **Class C 공개 승인**을 수행한 문서만 본 폴더로 승격됩니다.
3. 본 폴더의 모든 기술 문서(`README.md` 제외)는 아래 YAML 프론트매터를 포함해야 하며, `scripts/check_public_boundary.py` Pre-commit 훅이 이를 강제 검증합니다.

```yaml
---
topic_slug: attention-gqa-mla-rope
level: 3
visibility: public_verified
human_verified: true
verified_at: "2026-12-16"
---
```
