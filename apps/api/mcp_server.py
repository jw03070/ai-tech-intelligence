"""ADR-0003: Standard MCP Server (mcp 2.x MCPServer) with Read/Write Token & User-Confirmation Guardrails."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer

from apps.api.config import get_settings
from apps.api.db import db_session, utc_now_iso
from apps.api.services.assessment_service import (
    STATE_LABELS_KO,
    record_study_activity,
    start_assessment_session,
    submit_assessment_answers,
)
from apps.api.services.insight_service import generate_daily_briefing


def _verify_read_token(token: str) -> None:
    cfg = get_settings()
    if token not in (cfg.atlas_read_token, cfg.atlas_write_token, cfg.atlas_admin_token):
        raise PermissionError("Invalid MCP read token.")


def _verify_write_token(token: str, user_confirmed: bool) -> None:
    cfg = get_settings()
    if token not in (cfg.atlas_write_token, cfg.atlas_admin_token):
        raise PermissionError("Write operation denied: valid `write_token` is required (ADR-0003).")
    if not user_confirmed:
        raise PermissionError("Write operation denied: `user_confirmed=True` is mandatory (ADR-0003).")


def create_atlas_mcp_server(db_path: Path | None = None) -> MCPServer:
    mcp = MCPServer(
        "ai-tech-atlas",
        instructions=(
            "AI Tech Atlas MCP interface for Personal LLM Research Radar, Study Encyclopedia & Commute Voice Tutor. "
            "Read tools require `auth_token` (read or write scope). Write tools (`submit_quiz_answer`, "
            "`record_learning_session`) strictly require a write-scoped `auth_token` AND `user_confirmed=True`."
        ),
    )

    @mcp.tool(description="Fetch daily AI/LLM research briefing and spoken commute script.")
    def get_daily_briefing(
        minutes: int = 15,
        auth_token: str = "local-dev-read-token",
    ) -> dict[str, Any]:
        _verify_read_token(auth_token)
        with db_session(db_path) as conn:
            report = generate_daily_briefing(conn, minutes=minutes)
            return {
                "title": report["title"],
                "spoken_script_ko": report["spoken_script_ko"],
                "body_markdown": report["body_markdown"],
                "period_end": report["period_end"],
            }

    @mcp.tool(description="Full-text search across Study curriculum documents and Radar items.")
    def search_knowledge(
        query: str,
        limit: int = 8,
        auth_token: str = "local-dev-read-token",
    ) -> dict[str, Any]:
        _verify_read_token(auth_token)
        q_clean = query.strip()
        with db_session(db_path) as conn:
            like_pat = f"%{q_clean}%"
            study_hits = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT tt.slug AS topic_slug, sd.level, sd.title, sd.human_verified
                    FROM study_documents sd
                    JOIN tech_topics tt ON tt.id = sd.topic_id
                    JOIN document_versions dv ON dv.id = sd.current_version_id
                    WHERE sd.title LIKE ? OR dv.body_markdown LIKE ? OR tt.slug LIKE ?
                    ORDER BY tt.is_flagship DESC, sd.level ASC
                    LIMIT ?
                    """,
                    (like_pat, like_pat, like_pat, limit),
                ).fetchall()
            ]
            radar_hits = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT id, item_type, title, primary_url, published_at, verification_badge, importance_score, summary_ko
                    FROM radar_items
                    WHERE title LIKE ? OR summary_ko LIKE ? OR core_mechanism LIKE ?
                    ORDER BY importance_score DESC
                    LIMIT ?
                    """,
                    (like_pat, like_pat, like_pat, limit),
                ).fetchall()
            ]
            return {"query": q_clean, "study_matches": study_hits, "radar_matches": radar_hits}

    @mcp.tool(description="Retrieve Study content, spoken script, and anchor paper evidences by topic slug and level.")
    def get_study_content(
        topic_slug: str,
        level: int = 3,
        auth_token: str = "local-dev-read-token",
    ) -> dict[str, Any]:
        _verify_read_token(auth_token)
        with db_session(db_path) as conn:
            row = conn.execute(
                """
                SELECT sd.id AS document_id, sd.level, sd.title, sd.human_verified, sd.visibility,
                       dv.id AS version_id, dv.version_num, dv.body_markdown, dv.spoken_script_ko
                FROM study_documents sd
                JOIN tech_topics tt ON tt.id = sd.topic_id
                JOIN document_versions dv ON dv.id = sd.current_version_id
                WHERE tt.slug = ? AND sd.level = ?
                """,
                (topic_slug, level),
            ).fetchone()
            if not row:
                return {"error": f"No Study document found for topic='{topic_slug}' level={level}"}
            evs = [
                dict(e)
                for e in conn.execute(
                    "SELECT evidence_label, claim_text, source_url, source_locator FROM evidences WHERE target_type = 'document_version' AND target_id = ?",
                    (row["version_id"],),
                ).fetchall()
            ]
            return {**dict(row), "evidences": evs}

    @mcp.tool(description="Get prerequisite, downstream evolution, and flywheel topic relationships.")
    def get_related_topics(
        topic_slug: str,
        auth_token: str = "local-dev-read-token",
    ) -> dict[str, Any]:
        _verify_read_token(auth_token)
        with db_session(db_path) as conn:
            t = conn.execute("SELECT id, slug, name_ko FROM tech_topics WHERE slug = ?", (topic_slug,)).fetchone()
            if not t:
                return {"error": f"Unknown topic_slug '{topic_slug}'"}
            prereqs = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT tt.slug, tt.name_ko, tr.relation_type, tr.rationale_ko
                    FROM topic_relations tr
                    JOIN tech_topics tt ON tt.id = tr.source_topic_id
                    WHERE tr.target_topic_id = ?
                    """,
                    (t["id"],),
                ).fetchall()
            ]
            downstream = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT tt.slug, tt.name_ko, tr.relation_type, tr.rationale_ko
                    FROM topic_relations tr
                    JOIN tech_topics tt ON tt.id = tr.target_topic_id
                    WHERE tr.source_topic_id = ?
                    """,
                    (t["id"],),
                ).fetchall()
            ]
            return {"topic": dict(t), "incoming_prerequisites": prereqs, "outgoing_downstream": downstream}

    @mcp.tool(description="Retrieve structured analysis, verification badge, and original links for a Radar/Paper item.")
    def get_paper_analysis(
        radar_item_id: int,
        auth_token: str = "local-dev-read-token",
    ) -> dict[str, Any]:
        _verify_read_token(auth_token)
        with db_session(db_path) as conn:
            r = conn.execute("SELECT * FROM radar_items WHERE id = ?", (radar_item_id,)).fetchone()
            if not r:
                return {"error": f"Radar item {radar_item_id} not found"}
            evs = [
                dict(e)
                for e in conn.execute(
                    "SELECT evidence_label, claim_text, source_url, source_locator, experiment_setup FROM evidences WHERE target_type = 'radar_item' AND target_id = ?",
                    (radar_item_id,),
                ).fetchall()
            ]
            return {**dict(r), "evidences": evs}

    @mcp.tool(description="Check 7-state mastery levels, sample counts, and weak concepts across LLM topics.")
    def get_learning_status(
        auth_token: str = "local-dev-read-token",
    ) -> dict[str, Any]:
        _verify_read_token(auth_token)
        with db_session(db_path) as conn:
            rows = conn.execute(
                """
                SELECT tt.slug, tt.name_ko, tt.domain_label, tt.seed_wave,
                       ss.current_state, ss.peak_state, ss.sample_assessments_count,
                       ss.sample_questions_count, ss.last_score, ss.due_at, ss.weak_Point_note
                FROM skill_states ss
                JOIN tech_topics tt ON tt.id = ss.topic_id
                WHERE ss.user_id = 'owner'
                ORDER BY tt.seed_wave ASC, tt.id ASC
                """
            ).fetchall()
            items = [
                {**dict(r), "current_state_ko": STATE_LABELS_KO.get(r["current_state"], r["current_state"])}
                for r in rows
            ]
            return {"topics_count": len(items), "states": items}

    @mcp.tool(description="Recommend the single highest-priority next Study or Review topic based on mastery and due dates.")
    def get_next_lesson(
        auth_token: str = "local-dev-read-token",
    ) -> dict[str, Any]:
        _verify_read_token(auth_token)
        with db_session(db_path) as conn:
            due = conn.execute(
                """
                SELECT rt.trigger_reason, rt.due_at, tt.slug, tt.name_ko, tt.key_question_ko, ss.current_state
                FROM review_tasks rt
                JOIN tech_topics tt ON tt.id = rt.topic_id
                LEFT JOIN skill_states ss ON ss.topic_id = tt.id AND ss.user_id = 'owner'
                WHERE rt.user_id = 'owner' AND rt.status = 'pending'
                ORDER BY rt.due_at ASC LIMIT 1
                """
            ).fetchone()
            if due:
                return {"recommendation_type": "due_review", **dict(due)}

            nxt = conn.execute(
                """
                SELECT tt.slug, tt.name_ko, tt.summary_ko, tt.key_question_ko, COALESCE(ss.current_state, 'unstarted') AS current_state
                FROM tech_topics tt
                LEFT JOIN skill_states ss ON ss.topic_id = tt.id AND ss.user_id = 'owner'
                WHERE tt.seed_wave = 1 AND COALESCE(ss.current_state, 'unstarted') IN ('unstarted', 'studying', 'concept_understood')
                ORDER BY tt.is_flagship DESC, tt.id ASC LIMIT 1
                """
            ).fetchone()
            return {"recommendation_type": "seed_progression", **(dict(nxt) if nxt else {})}

    @mcp.tool(description="Start an assessment quiz session (answers and rubrics are masked).")
    def start_quiz(
        topic_slug: str,
        target_level: int = 2,
        mode: str = "external_voice",
        auth_token: str = "local-dev-read-token",
    ) -> dict[str, Any]:
        _verify_read_token(auth_token)
        with db_session(db_path) as conn:
            return start_assessment_session(conn, topic_slug=topic_slug, target_level=target_level, mode=mode)

    @mcp.tool(description="[WRITE SCOPE + USER CONFIRMATION REQUIRED] Submit answers for a quiz session and update mastery.")
    def submit_quiz_answer(
        assessment_id: int,
        answers: list[dict[str, Any]],
        user_confirmed: bool = False,
        auth_token: str = "",
    ) -> dict[str, Any]:
        _verify_write_token(auth_token, user_confirmed)
        with db_session(db_path) as conn:
            res = submit_assessment_answers(
                conn,
                assessment_id=assessment_id,
                answers=answers,
                user_confirmed=user_confirmed,
            )
            conn.execute(
                "INSERT INTO audit_logs (actor, action, target_ref, detail_json, created_at) VALUES ('mcp_write', 'submit_quiz_answer', ?, ?, ?)",
                (str(assessment_id), json.dumps({"score": res["total_score"]}, ensure_ascii=False), utc_now_iso()),
            )
            return res

    @mcp.tool(description="[WRITE SCOPE + USER CONFIRMATION REQUIRED] Record an external voice tutor learning session.")
    def record_learning_session(
        topic_slug: str,
        summary_ko: str,
        duration_minutes: int = 15,
        user_confirmed: bool = False,
        auth_token: str = "",
    ) -> dict[str, Any]:
        _verify_write_token(auth_token, user_confirmed)
        with db_session(db_path) as conn:
            res = record_study_activity(
                conn,
                topic_slug=topic_slug,
                mode="external_voice",
                duration_minutes=duration_minutes,
                summary_ko=summary_ko,
                user_confirmed=user_confirmed,
            )
            conn.execute(
                "INSERT INTO audit_logs (actor, action, target_ref, detail_json, created_at) VALUES ('mcp_write', 'record_learning_session', ?, ?, ?)",
                (topic_slug, json.dumps({"duration_minutes": duration_minutes}, ensure_ascii=False), utc_now_iso()),
            )
            return res

    return mcp


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AI Tech Atlas MCP Server.")
    parser.add_argument("--transport", choices=["stdio", "streamable-http"], default="stdio")
    args = parser.parse_args()
    server = create_atlas_mcp_server()
    server.run(transport=args.transport)


if __name__ == "__main__":
    main()
