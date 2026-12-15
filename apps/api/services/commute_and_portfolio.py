"""Phase 5 & 6: Free Neural TTS, PWA Offline Commute Pack, Idempotent Sync & Class C Portfolio Exporter."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from pathlib import Path
from typing import Any

import edge_tts

from apps.api.config import Settings, get_settings
from apps.api.db import db_session, utc_now_iso
from apps.api.services.assessment_service import (
    STATE_LABELS_KO,
    record_study_activity,
    submit_assessment_answers,
)
from apps.api.services.insight_service import clean_text_for_speech, generate_daily_briefing


async def synthesize_korean_audio(
    audio_slug: str,
    spoken_script_ko: str,
    force: bool = False,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Generates $0 neural Korean MP3 via edge-tts and caches it under data/audio/ (gitignored)."""
    cfg = settings or get_settings()
    safe_slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", audio_slug).strip("_")
    filename = f"{safe_slug}.mp3"
    out_path = cfg.audio_cache_dir / filename
    cfg.audio_cache_dir.mkdir(parents=True, exist_ok=True)

    if out_path.exists() and out_path.stat().st_size > 1000 and not force:
        return {
            "status": "cached",
            "filename": filename,
            "audio_url": f"/api/v1/audio/{filename}",
            "size_bytes": out_path.stat().st_size,
        }

    cleaned_text = clean_text_for_speech(spoken_script_ko)
    if not cleaned_text:
        return {"status": "empty_script", "filename": "", "audio_url": "", "size_bytes": 0}

    try:
        comm = edge_tts.Communicate(
            text=cleaned_text[:6000],
            voice=cfg.edge_tts_voice_ko,
            rate=cfg.edge_tts_rate,
        )
        await comm.save(str(out_path))
        size = out_path.stat().st_size if out_path.exists() else 0
        return {
            "status": "generated",
            "filename": filename,
            "audio_url": f"/api/v1/audio/{filename}",
            "size_bytes": size,
        }
    except Exception as exc:
        # Graceful fallback to browser Web Speech Synthesis API when offline
        return {
            "status": "fallback_web_speech",
            "filename": "",
            "audio_url": "",
            "size_bytes": 0,
            "fallback_reason": str(exc)[:180],
        }


def _hash_offline_choice(question_id: int, normalized_choice: str) -> str:
    payload = f"atlas_v02:{question_id}:{normalized_choice.strip().upper()}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


async def build_offline_commute_pack(
    db_path: Path | None = None,
    minutes: int = 15,
    synthesize_audio: bool = True,
    user_id: str = "owner",
) -> dict[str, Any]:
    """ADR-0001 & ADR-0003: Complete bundle cached by Smartphone PWA before PC shuts down."""
    with db_session(db_path) as conn:
        briefing = generate_daily_briefing(conn, minutes=minutes, user_id=user_id)

    audio_info = {"audio_url": briefing.get("audio_rel_path") or "", "status": "skipped"}
    if synthesize_audio and briefing.get("spoken_script_ko"):
        audio_info = await synthesize_korean_audio(briefing["slug"], briefing["spoken_script_ko"])
        if audio_info.get("audio_url"):
            with db_session(db_path) as conn:
                conn.execute(
                    "UPDATE insight_reports SET audio_rel_path = ? WHERE id = ?",
                    (audio_info["audio_url"], briefing["id"]),
                )
            briefing["audio_rel_path"] = audio_info["audio_url"]

    with db_session(db_path) as conn:
        # Recommended Study lessons (prioritize review_needed -> studying -> Wave 1 flagships)
        lesson_rows = conn.execute(
            """
            SELECT
                sd.id AS document_id,
                sd.level,
                sd.title,
                tt.slug AS topic_slug,
                tt.name_ko AS topic_name_ko,
                tt.domain_label,
                tt.key_question_ko,
                COALESCE(ss.current_state, 'unstarted') AS mastery_state,
                dv.body_markdown,
                dv.spoken_script_ko
            FROM study_documents sd
            JOIN tech_topics tt ON tt.id = sd.topic_id
            JOIN document_versions dv ON dv.id = sd.current_version_id
            LEFT JOIN skill_states ss ON ss.topic_id = tt.id AND ss.user_id = ?
            WHERE sd.level IN (1, 2, 3)
            ORDER BY
                CASE COALESCE(ss.current_state, 'unstarted')
                    WHEN 'review_needed' THEN 0
                    WHEN 'studying' THEN 1
                    ELSE 2
                END,
                tt.is_flagship DESC,
                sd.level ASC
            LIMIT 6
            """,
            (user_id,),
        ).fetchall()

        lessons = [dict(r) for r in lesson_rows]

        # Due review tasks
        review_rows = conn.execute(
            """
            SELECT rt.id, rt.trigger_reason, rt.due_at, tt.slug AS topic_slug, tt.name_ko AS topic_name_ko
            FROM review_tasks rt
            JOIN tech_topics tt ON tt.id = rt.topic_id
            WHERE rt.user_id = ? AND rt.status = 'pending' AND rt.trigger_reason != 'saved_for_desk'
            ORDER BY rt.due_at ASC
            LIMIT 10
            """,
            (user_id,),
        ).fetchall()

        # Offline commute-compatible quiz deck (objective answer verification hashes without plaintext leak)
        quiz_rows = conn.execute(
            """
            SELECT q.id, q.level, q.question_type, q.prompt_ko, q.options_json,
                   q.correct_answer, q.explanation_ko, tt.slug AS topic_slug, tt.name_ko AS topic_name_ko
            FROM questions q
            JOIN tech_topics tt ON tt.id = q.topic_id
            WHERE q.commute_compatible = 1 AND q.approval_status = 'approved' AND q.level IN (1, 2, 3)
            ORDER BY tt.is_flagship DESC, q.level ASC, q.id ASC
            LIMIT 18
            """
        ).fetchall()

        offline_quizzes = []
        for q in quiz_rows:
            ans_clean = (q["correct_answer"] or "").strip()
            letter_m = re.match(r"^([A-Da-dOXox])(?:\b|[\.\)])", ans_clean)
            check_hash = _hash_offline_choice(int(q["id"]), letter_m.group(1)) if letter_m else ""
            offline_quizzes.append(
                {
                    "question_id": int(q["id"]),
                    "topic_slug": q["topic_slug"],
                    "topic_name_ko": q["topic_name_ko"],
                    "level": int(q["level"]),
                    "question_type": q["question_type"],
                    "prompt_ko": q["prompt_ko"],
                    "options": json.loads(q["options_json"] or "[]"),
                    "offline_choice_hash": check_hash,
                    "explanation_after_attempt_ko": q["explanation_ko"],
                }
            )

        # Top Radar snapshot for offline reading
        radar_rows = conn.execute(
            """
            SELECT id, item_type, title, primary_url, authors_or_org, published_at,
                   verification_badge, importance_score, reliability_score, summary_ko,
                   core_mechanism, topic_tags_json
            FROM radar_items
            ORDER BY importance_score DESC, published_at DESC
            LIMIT 15
            """
        ).fetchall()
        radar_snapshot = [
            {**dict(r), "topic_tags": json.loads(r["topic_tags_json"] or "[]")}
            for r in radar_rows
        ]

    return {
        "pack_version": "v0.2",
        "generated_at": utc_now_iso(),
        "briefing": {
            "id": briefing["id"],
            "slug": briefing["slug"],
            "title": briefing["title"],
            "body_markdown": briefing["body_markdown"],
            "spoken_script_ko": briefing["spoken_script_ko"],
            "one_tap_voice_prompt": briefing["one_tap_voice_prompt"],
            "audio_url": briefing.get("audio_rel_path") or "",
            "tts_status": audio_info.get("status", ""),
        },
        "recommended_lessons": lessons,
        "due_reviews": [dict(r) for r in review_rows],
        "offline_quizzes": offline_quizzes,
        "radar_snapshot": radar_snapshot,
    }


def sync_offline_commute_events(
    conn: sqlite3.Connection,
    events: list[dict[str, Any]],
    user_id: str = "owner",
) -> dict[str, Any]:
    """ADR-0001: Idempotently applies queued offline commute learning & quiz events when PC reconnects."""
    processed = 0
    duplicates = 0
    results = []

    for ev in events:
        client_event_id = str(ev.get("client_event_id") or "").strip()
        event_type = str(ev.get("event_type") or "").strip()
        if not client_event_id:
            continue

        existing = conn.execute(
            "SELECT id FROM audit_logs WHERE action = 'offline_sync_event' AND target_ref = ?",
            (client_event_id,),
        ).fetchone()
        if existing:
            duplicates += 1
            results.append({"client_event_id": client_event_id, "status": "duplicate_skipped"})
            continue

        if event_type in ("study_read", "audio_listened", "oral_session"):
            res = record_study_activity(
                conn=conn,
                topic_slug=str(ev["topic_slug"]),
                mode="commute_pwa",
                duration_minutes=int(ev.get("duration_minutes", 10)),
                summary_ko=str(ev.get("summary_ko", "출퇴근 오프라인 학습")),
                user_confirmed=True,
                client_event_id=client_event_id,
                user_id=user_id,
            )
            results.append({"client_event_id": client_event_id, "status": "synced", "detail": res})
        elif event_type == "offline_quiz_submit":
            topic_slug = str(ev["topic_slug"])
            target_level = int(ev.get("target_level", 2))
            answers = ev.get("answers") or []
            q_ids = [int(a["question_id"]) for a in answers]
            topic_row = conn.execute("SELECT id FROM tech_topics WHERE slug = ?", (topic_slug,)).fetchone()
            if not topic_row:
                continue
            now = utc_now_iso()
            cur = conn.execute(
                """
                INSERT INTO assessments (user_id, topic_id, target_level, mode, question_ids_json, status, started_at)
                VALUES (?, ?, ?, 'commute_pwa', ?, 'in_progress', ?)
                """,
                (user_id, int(topic_row["id"]), target_level, json.dumps(q_ids), now),
            )
            graded = submit_assessment_answers(
                conn=conn,
                assessment_id=int(cur.lastrowid),
                answers=answers,
                user_confirmed=True,
                user_id=user_id,
            )
            results.append({"client_event_id": client_event_id, "status": "synced", "detail": graded})
        else:
            continue

        conn.execute(
            """
            INSERT INTO audit_logs (actor, action, target_ref, detail_json, created_at)
            VALUES ('commute_pwa', 'offline_sync_event', ?, ?, ?)
            """,
            (client_event_id, json.dumps({"event_type": event_type}, ensure_ascii=False), utc_now_iso()),
        )
        processed += 1

    return {"processed": processed, "duplicates_skipped": duplicates, "results": results}


def export_notion_markdown_bundle(
    conn: sqlite3.Connection,
    document_id: int,
    personal_commentary: str = "",
) -> dict[str, Any]:
    """Phase 6: Exports Notion-ready Markdown bundle with verification callout, equations & evidences."""
    row = conn.execute(
        """
        SELECT sd.*, tt.slug AS topic_slug, tt.name_ko, tt.name_en, tt.domain_label, tt.module_code,
               dv.id AS ver_id, dv.version_num, dv.body_markdown
        FROM study_documents sd
        JOIN tech_topics tt ON tt.id = sd.topic_id
        JOIN document_versions dv ON dv.id = sd.current_version_id
        WHERE sd.id = ?
        """,
        (document_id,),
    ).fetchone()
    if not row:
        raise ValueError(f"StudyDocument {document_id} not found.")

    ev_rows = conn.execute(
        "SELECT * FROM evidences WHERE target_type = 'document_version' AND target_id = ?",
        (row["ver_id"],),
    ).fetchall()

    ver_badge = "✅ Human Verified (직접 검증 완료)" if int(row["human_verified"]) else "🤖 AI Seed Draft (직접 검증 전 개인 학습본)"
    ev_lines = "\n".join(
        f"- **[{e['source_locator']}]** ({e['evidence_label']}): {e['claim_text']} — {e['source_url']}"
        for e in ev_rows
    )

    comment_block = (
        f"\n## 나의 검증 노트 및 실무 관찰 (Personal Verification Notes)\n\n> {personal_commentary.strip()}\n"
        if personal_commentary.strip()
        else ""
    )

    notion_md = f"""# [{row['module_code']}] {row['title']} (Lv.{row['level']})

> 💡 **검증 상태**: {ver_badge}  
> **도메인**: {row['domain_label']} | **토픽**: `{row['topic_slug']}` | **버전**: `v{row['version_num']}` | **내보낸 시각**: `{utc_now_iso()}`

---
{comment_block}
{row['body_markdown']}

---

## 원전 근거 및 출처 위치 (Anchor Evidences)
{ev_lines if ev_lines else "- 등록된 세부 근거 없음"}
"""
    return {
        "document_id": document_id,
        "topic_slug": row["topic_slug"],
        "level": int(row["level"]),
        "human_verified": bool(row["human_verified"]),
        "suggested_filename": f"notion-{row['topic_slug']}-lv{row['level']}.md",
        "notion_markdown": notion_md,
    }


def promote_document_to_public_portfolio(
    conn: sqlite3.Connection,
    document_id: int,
    personal_commentary: str,
    human_verified_confirmed: bool,
    reproduced_experiment: bool = False,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """ADR-0004 & ADR-0005 Class C Governance: Promotes a human-verified Study note into `knowledge/public/`."""
    if not human_verified_confirmed:
        raise PermissionError(
            "Class C Governance Violation: Public promotion requires explicit `human_verified_confirmed=True`."
        )
    if len((personal_commentary or "").strip()) < 10:
        raise ValueError(
            "Class C Governance: Please include at least 10 characters of your own verification notes (`personal_commentary`)."
        )

    cfg = settings or get_settings()
    row = conn.execute(
        """
        SELECT sd.*, tt.slug AS topic_slug, tt.name_ko, tt.domain_label, tt.module_code,
               dv.id AS ver_id, dv.version_num, dv.body_markdown
        FROM study_documents sd
        JOIN tech_topics tt ON tt.id = sd.topic_id
        JOIN document_versions dv ON dv.id = sd.current_version_id
        WHERE sd.id = ?
        """,
        (document_id,),
    ).fetchone()
    if not row:
        raise ValueError(f"StudyDocument {document_id} not found.")

    now = utc_now_iso()
    date_only = now[:10]
    cfg.public_knowledge_dir.mkdir(parents=True, exist_ok=True)
    pub_file = cfg.public_knowledge_dir / f"{row['topic_slug']}-lv{row['level']}.md"

    frontmatter_and_body = f"""---
topic_slug: {row['topic_slug']}
title: "{row['title'].replace('"', "'")}"
domain: "{row['domain_label']}"
module: {row['module_code']}
level: {row['level']}
document_version: {row['version_num']}
visibility: public_verified
human_verified: true
experiment_reproduced: {'true' if reproduced_experiment else 'false'}
verified_at: "{date_only}"
---

> **Human-Verified Portfolio Note (`Class C`)**: 본 문서는 원문 수식·코드·실험 조건을 직접 검토하고 개인 검증 의견을 반영해 공개 승인한 기술 노트입니다.

## 직접 검증 요약 및 관찰 (Author's Verification Commentary)

{personal_commentary.strip()}

---

{row['body_markdown']}
"""
    pub_file.write_text(frontmatter_and_body, encoding="utf-8")

    conn.execute(
        """
        UPDATE study_documents
        SET human_verified = 1, reproduced = ?, visibility = 'public_verified', updated_at = ?
        WHERE id = ?
        """,
        (1 if reproduced_experiment else int(row["reproduced"]), now, document_id),
    )

    cur_pub = conn.execute(
        """
        INSERT INTO publications (
            document_version_id, target_channel, external_path_or_id,
            personal_commentary, human_verified_confirmed, published_at
        ) VALUES (?, 'github_public', ?, ?, 1, ?)
        """,
        (int(row["ver_id"]), str(pub_file.name), personal_commentary.strip(), now),
    )
    conn.execute(
        """
        INSERT INTO audit_logs (actor, action, target_ref, detail_json, created_at)
        VALUES ('owner_ui', 'class_c_public_promotion', ?, ?, ?)
        """,
        (
            str(pub_file.name),
            json.dumps({"document_id": document_id, "reproduced": reproduced_experiment}, ensure_ascii=False),
            now,
        ),
    )
    return {
        "publication_id": int(cur_pub.lastrowid),
        "public_file": f"knowledge/public/{pub_file.name}",
        "visibility": "public_verified",
        "human_verified": True,
        "state_label_ko": STATE_LABELS_KO["research_ready"] if reproduced_experiment else "검증 완료 공개 노트",
    }
