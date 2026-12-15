"""Phase 4: 4-Label Grounded Insight Reports, Daily Briefing, One-Tap Voice Prompt & Living Knowledge Diff."""

from __future__ import annotations

import json
import re
import sqlite3
from datetime import UTC, datetime, timedelta
from typing import Any

from apps.api.services.study_service import propose_class_b_document_draft


def clean_text_for_speech(text: str) -> str:
    """Removes raw LaTeX/URLs/symbols so TTS reads technical Korean+English naturally."""
    s = re.sub(r"https?://\S+", "", text or "")
    s = re.sub(r"[`*_#>~]", " ", s)
    s = re.sub(r"\\[a-zA-Z]+", " ", s)
    s = s.replace("$$", " ").replace("$", " ")
    s = s.replace("->", "에서 ").replace("→", "에서 ")
    return re.sub(r"\s+", " ", s).strip()


def generate_daily_briefing(
    conn: sqlite3.Connection,
    minutes: int = 15,
    user_id: str = "owner",
) -> dict[str, Any]:
    """Builds an evidence-separated Daily Briefing + Spoken Script + One-Tap External Voice Tutor Packet."""
    now_dt = datetime.now(UTC)
    now_iso = now_dt.replace(microsecond=0).isoformat()
    start_iso = (now_dt - timedelta(days=3)).replace(microsecond=0).isoformat()
    date_tag = now_dt.strftime("%Y-%m-%d")
    slug = f"daily-briefing-{date_tag}-{minutes}m"

    item_limit = max(4, min(10, minutes // 2))
    top_items = conn.execute(
        """
        SELECT * FROM radar_items
        ORDER BY importance_score DESC, published_at DESC
        LIMIT ?
        """,
        (item_limit,),
    ).fetchall()

    weak_topics = conn.execute(
        """
        SELECT tt.slug, tt.name_ko, tt.key_question_ko, ss.current_state, ss.weak_Point_note
        FROM skill_states ss
        JOIN tech_topics tt ON tt.id = ss.topic_id
        WHERE ss.user_id = ? AND ss.current_state IN ('review_needed', 'studying', 'unstarted')
        ORDER BY CASE ss.current_state
            WHEN 'review_needed' THEN 0
            WHEN 'studying' THEN 1
            ELSE 2
        END, tt.seed_wave ASC, tt.is_flagship DESC
        LIMIT 3
        """,
        (user_id,),
    ).fetchall()

    verified_facts: list[str] = []
    author_claims: list[str] = []
    community_reports: list[str] = []
    spoken_segments: list[str] = [
        f"안녕하세요. {date_tag} AI Tech Atlas {minutes}분 출퇴근 연구 브리핑을 시작합니다."
    ]
    radar_ids: list[int] = []

    for idx, item in enumerate(top_items, start=1):
        radar_ids.append(int(item["id"]))
        tags = ", ".join(json.loads(item["topic_tags_json"] or "[]")[:2]) or "AI/LLM"
        line = (
            f"- **[{item['title']}]({item['primary_url']})** "
            f"(`{item['item_type']}` · 발표 `{item['published_at'][:10]}` · 중요도 `{item['importance_score']}` · 연결 토픽 `{tags}`)\n"
            f"  - 핵심 메커니즘: {item['core_mechanism']}\n"
            f"  - 실험 조건/한계: {item['experiment_conditions']} / {item['limitations']}"
        )
        badge = item["verification_badge"]
        if badge == "verified_fact":
            verified_facts.append(line)
            spoken_prefix = "공식 검증 릴리스 소식입니다."
        elif badge == "community_report":
            community_reports.append(line)
            spoken_prefix = "커뮤니티 실사용 동향입니다."
        else:
            author_claims.append(line)
            spoken_prefix = "신규 연구 논문 저자 발표입니다."

        spoken_title = clean_text_for_speech(item["title"])
        spoken_mech = clean_text_for_speech(item["core_mechanism"])[:180]
        spoken_segments.append(f"{idx}번째 항목, {spoken_prefix} 제목은 {spoken_title} 입니다. 핵심 내용은 {spoken_mech}")

    ai_synthesis = (
        "- **[AI Interpretation]** 최근 수집된 상위 항목들은 ① 장문 KV 메모리 및 서빙 효율화(`vLLM`/`SGLang`/`MLA` 계열), "
        "② 검증 가능 보상 기반 추론 사후학습(`RLVR`/`GRPO`), ③ 신뢰할 수 있는 에이전트 도구 실행 및 하이브리드 검색 그라운딩 축으로 수렴하고 있습니다. "
        "단, 서로 다른 배치 크기·하드웨어·벤치마크에서 보고된 처리량과 정확도 수치는 동일 선상에서 단순 비교하지 말고 원문 Table의 베이스라인 설정을 확인해야 합니다."
    )

    if weak_topics:
        focus_names = ", ".join(w["name_ko"] for w in weak_topics[:2])
        spoken_segments.append(
            f"오늘의 추천 복습 단원은 {clean_text_for_speech(focus_names)} 입니다. 브리핑 청취 후 구술 퀴즈 탭에서 핵심 원리를 직접 말로 설명해 보세요."
        )

    body_md = f"""# {date_tag} Daily AI Research & Systems Briefing ({minutes}분 구성)

> 본 리포트는 원문 사실, 저자 주장, 커뮤니티 반응, AI 해석을 엄격히 분리하여 기록합니다.

## 1. `[Verified Fact]` 공식 코드 릴리스 및 검증된 변경 사항
{chr(10).join(verified_facts) if verified_facts else "- 해당 구간 내 신규 공식 릴리스 항목 없음"}

## 2. `[Author Claim]` 신규 논문 및 기술 보고서 핵심 주장 (독립 재현 전)
{chr(10).join(author_claims) if author_claims else "- 해당 구간 내 신규 논문 항목 없음"}

## 3. `[Community Report]` 오픈소스 및 연구 커뮤니티 실사용 반응
{chr(10).join(community_reports) if community_reports else "- 해당 구간 내 주요 커뮤니티 항목 없음"}

## 4. `[AI Interpretation]` 연구 흐름 종합 및 학습 연결 가설
{ai_synthesis}
"""

    spoken_script_ko = " ".join(spoken_segments)

    # ADR-0003 Mode B: One-Tap Context Packet for ChatGPT Voice Mode / Gemini Live (works offline from server!)
    oral_targets = "\n".join(
        f"  {i}. [{w['name_ko']}] 핵심 구술 질문: {w['key_question_ko']}"
        for i, w in enumerate(weak_topics, start=1)
    )
    top_digest_compact = "\n".join(
        f"  - ({it['verification_badge']}) {it['title']}: {it['core_mechanism'][:140]}"
        for it in top_items[:4]
    )
    one_tap_prompt = (
        "너는 나의 출퇴근 전담 시니어 LLM 연구 튜터야. 화면 조작 없이 음성 대화만으로 진행하자.\n"
        "수식은 기호를 읽지 말고 물리적·수학적 의미로 풀어서 말해줘.\n\n"
        f"[오늘의 핵심 연구 동향 요약]\n{top_digest_compact}\n\n"
        f"[오늘 나의 집중 학습·구술 점검 대상]\n{oral_targets}\n\n"
        "진행 순서:\n"
        "1) 먼저 오늘 동향 중 가장 중요한 기술 변화 2가지를 기존 기술과의 차이 중심으로 2분 내로 브리핑해 줘.\n"
        "2) 이어서 위 구술 점검 질문을 하나씩 나에게 묻고, 내 답변에서 빠진 수식적 전제나 안티패턴을 날카롭게 압박 질문해 줘.\n"
        "3) 마지막에 내 이해도를 100점 만점 루브릭으로 요약해 줘."
    )

    conn.execute(
        """
        INSERT INTO insight_reports (
            slug, report_type, title, period_start, period_end,
            body_markdown, spoken_script_ko, one_tap_voice_prompt,
            related_radar_ids_json, created_at
        ) VALUES (?, 'daily_briefing', ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(slug) DO UPDATE SET
            body_markdown = excluded.body_markdown,
            spoken_script_ko = excluded.spoken_script_ko,
            one_tap_voice_prompt = excluded.one_tap_voice_prompt,
            related_radar_ids_json = excluded.related_radar_ids_json
        """,
        (
            slug,
            f"{date_tag} Daily AI Tech Briefing ({minutes}m)",
            start_iso,
            now_iso,
            body_md,
            spoken_script_ko,
            one_tap_prompt,
            json.dumps(radar_ids),
            now_iso,
        ),
    )
    report_row = conn.execute("SELECT * FROM insight_reports WHERE slug = ?", (slug,)).fetchone()
    return dict(report_row)


def generate_weekly_digest(conn: sqlite3.Connection) -> dict[str, Any]:
    """Generates a Weekly Research Digest comparing top items by domain with explicit experimental caveats."""
    now_dt = datetime.now(UTC)
    now_iso = now_dt.replace(microsecond=0).isoformat()
    start_iso = (now_dt - timedelta(days=7)).replace(microsecond=0).isoformat()
    slug = f"weekly-digest-{now_dt.strftime('%Y-W%W')}"

    rows = conn.execute(
        "SELECT * FROM radar_items ORDER BY importance_score DESC, reliability_score DESC LIMIT 12"
    ).fetchall()

    table_lines = [
        "| 구분 | 제목 | 검증 배지 | 중요도 / 신뢰도 | 핵심 메커니즘 요약 | 실험 조건·주의사항 |",
        "|---|---|---|---:|---|---|",
    ]
    radar_ids = []
    for r in rows:
        radar_ids.append(int(r["id"]))
        safe_title = r["title"].replace("|", "/")[:65]
        safe_mech = r["core_mechanism"].replace("|", "/")[:85]
        safe_exp = r["experiment_conditions"].replace("|", "/")[:70]
        table_lines.append(
            f"| `{r['item_type']}` | [{safe_title}]({r['primary_url']}) | `{r['verification_badge']}` | "
            f"`{r['importance_score']}` / `{r['reliability_score']}` | {safe_mech} | {safe_exp} |"
        )

    body_md = f"""# 주간 LLM & AI Systems 연구 종합 리포트 ({now_dt.strftime('%Y-W%W')})

## 1. 상위 연구·릴리스 정규화 비교표
{chr(10).join(table_lines)}

## 2. 핵심 관찰 및 Research Gap
- **`[Verified Fact]` 오픈소스 서빙 스택 가속**: `vLLM`, `SGLang`, `Transformers`, `TRL` 등 핵심 프레임워크의 릴리스 주기가 빨라지며 논문 발표 후 수 주 내에 커널·사후학습 구현체가 통합되고 있습니다.
- **`[Author Claim]` 주의 사항**: 신규 Preprint들의 벤치마크 향상 수치는 베이스라인 컨텍스트 길이·양자화 정밀도·토큰 예산(Thinking Budget)이 통일되지 않은 경우가 많으므로 Study 문서 본문 반영 전 `Class B` Diff 검토가 필수입니다.
- **`[AI Interpretation]` 다음 주 추천 심층 학습**: 수집된 동향과 가장 많이 연결된 Wave 1 대표 토픽(`MLA & RoPE`, `Hybrid/Agentic RAG`, `Flash/PagedAttention`)의 `Lv.3~4` 계산·비교 평가를 우선 완료하는 것을 권장합니다.
"""
    spoken = (
        f"이번 주 AI Tech Atlas 주간 연구 다이제스트입니다. 총 {len(rows)}개의 핵심 논문과 프레임워크 릴리스를 비교 분석했습니다. "
        "서빙 엔진 최적화와 추론 강화학습 분야의 변화가 두드러지며, 상세 비교표는 데스크톱 Insight 화면에서 확인하실 수 있습니다."
    )

    conn.execute(
        """
        INSERT INTO insight_reports (
            slug, report_type, title, period_start, period_end,
            body_markdown, spoken_script_ko, related_radar_ids_json, created_at
        ) VALUES (?, 'weekly_digest', ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(slug) DO UPDATE SET
            body_markdown = excluded.body_markdown,
            spoken_script_ko = excluded.spoken_script_ko,
            related_radar_ids_json = excluded.related_radar_ids_json
        """,
        (
            slug,
            f"Weekly AI Research Digest ({now_dt.strftime('%Y-W%W')})",
            start_iso,
            now_iso,
            body_md,
            spoken,
            json.dumps(radar_ids),
            now_iso,
        ),
    )
    return dict(conn.execute("SELECT * FROM insight_reports WHERE slug = ?", (slug,)).fetchone())


def create_living_knowledge_proposal_from_radar(
    conn: sqlite3.Connection,
    radar_item_id: int,
    document_id: int | None = None,
) -> dict[str, Any]:
    """Links a Radar item to a StudyDocument and generates a Class B Unified Diff update draft."""
    radar = conn.execute("SELECT * FROM radar_items WHERE id = ?", (radar_item_id,)).fetchone()
    if not radar:
        raise ValueError(f"Radar item {radar_item_id} not found.")

    if document_id is None:
        linked = conn.execute(
            """
            SELECT sd.id FROM radar_item_topics rit
            JOIN study_documents sd ON sd.topic_id = rit.topic_id
            WHERE rit.radar_item_id = ?
            ORDER BY rit.relevance_weight DESC, sd.level DESC
            LIMIT 1
            """,
            (radar_item_id,),
        ).fetchone()
        if not linked:
            raise ValueError("No linked StudyDocument found for this Radar item.")
        document_id = int(linked["id"])

    doc = conn.execute("SELECT * FROM study_documents WHERE id = ?", (document_id,)).fetchone()
    cur_ver = conn.execute("SELECT * FROM document_versions WHERE id = ?", (doc["current_version_id"],)).fetchone()

    update_section = (
        f"\n\n### Living Knowledge 최신 동향 보강 ({radar['published_at'][:10]})\n"
        f"- **연결 연구/릴리스**: [{radar['title']}]({radar['primary_url']}) (`{radar['verification_badge']}`)\n"
        f"- **핵심 메커니즘 요약**: {radar['core_mechanism']}\n"
        f"- **실험 조건 및 검증 주의사항**: {radar['experiment_conditions']} ({radar['limitations']})\n"
    )
    new_body = cur_ver["body_markdown"].rstrip() + update_section
    new_spoken = (
        cur_ver["spoken_script_ko"].rstrip()
        + f" 최신 보강 소식으로 {clean_text_for_speech(radar['title'])} 항목이 연결되었습니다."
    )

    return propose_class_b_document_draft(
        conn=conn,
        document_id=document_id,
        new_body_markdown=new_body,
        new_spoken_script_ko=new_spoken,
        change_type="supplement",
        change_reason=f"Radar #{radar_item_id} ({radar['title'][:60]}) 최신 근거 연결 제안",
        source_radar_item_id=radar_item_id,
        generated_by="living_knowledge_curator",
    )
