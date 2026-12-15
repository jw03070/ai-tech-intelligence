"""Tier 2 Research Analyst & WorkspaceQueue Importer (ADR-0002)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from apps.api.db import db_session, rebuild_fts_indexes, utc_now_iso
from workers.agents.providers import LLMExecutionOutcome, LLMRouter


class StructuredRadarAnalysis(BaseModel):
    summary_ko: str = Field(min_length=20)
    problem_solved: str = Field(min_length=10)
    core_mechanism: str = Field(min_length=15)
    experiment_conditions: str = Field(min_length=10)
    limitations: str = Field(min_length=10)
    evidence_label: str = Field(pattern="^(verified_fact|author_claim|community_report|ai_interpretation)$")
    source_locator: str = Field(default="Abstract / Official Release")
    matched_topic_slugs: list[str] = Field(default_factory=list)


ANALYST_SYSTEM_PROMPT = (
    "You are a senior LLM research & systems analyst for AI Tech Atlas. "
    "Analyze the external paper/release metadata strictly based on explicit textual evidence. "
    "Separate verified facts from unverified author claims, identify exact experimental conditions "
    "(model scale, dataset, hardware, baseline if stated; otherwise state 'Not specified in abstract'), "
    "and explain the core mechanism in Korean mixed with accurate English technical terms."
)


async def analyze_radar_item_tier2(
    radar_item_id: int,
    router: LLMRouter | None = None,
    db_path: Path | None = None,
) -> LLMExecutionOutcome[StructuredRadarAnalysis]:
    with db_session(db_path) as conn:
        item = conn.execute("SELECT * FROM radar_items WHERE id = ?", (radar_item_id,)).fetchone()
        if not item:
            raise ValueError(f"Radar item {radar_item_id} not found.")
        src = conn.execute(
            "SELECT raw_summary FROM source_items WHERE radar_item_id = ? ORDER BY id ASC LIMIT 1",
            (radar_item_id,),
        ).fetchone()
        raw_text = src["raw_summary"] if src else item["summary_ko"]

    llm = router or LLMRouter(db_path=db_path)
    outcome = await llm.execute(
        task_type="analyze_radar",
        system_prompt=ANALYST_SYSTEM_PROMPT,
        user_payload={
            "radar_item_id": radar_item_id,
            "title": item["title"],
            "item_type": item["item_type"],
            "publication_status": item["publication_status"],
            "raw_content": raw_text,
        },
        response_schema=StructuredRadarAnalysis,
    )

    with db_session(db_path) as conn:
        if outcome.status == "succeeded" and outcome.output is not None:
            apply_radar_analysis(conn, radar_item_id, outcome.output)
        else:
            conn.execute(
                "UPDATE radar_items SET analysis_state = 'queued_workspace' WHERE id = ?",
                (radar_item_id,),
            )
    return outcome


def apply_radar_analysis(
    conn: Any,
    radar_item_id: int,
    analysis: StructuredRadarAnalysis,
) -> None:
    conn.execute(
        """
        UPDATE radar_items
        SET summary_ko = ?, problem_solved = ?, core_mechanism = ?,
            experiment_conditions = ?, limitations = ?, verification_badge = ?,
            analysis_state = 'analyzed'
        WHERE id = ?
        """,
        (
            analysis.summary_ko,
            analysis.problem_solved,
            analysis.core_mechanism,
            analysis.experiment_conditions,
            analysis.limitations,
            analysis.evidence_label,
            radar_item_id,
        ),
    )
    conn.execute(
        """
        INSERT INTO evidences (
            target_type, target_id, evidence_label, claim_text,
            source_url, source_locator, experiment_setup, verification_status, created_at
        )
        SELECT 'radar_item', id, ?, ?, primary_url, ?, ?, 'llm_verified', ?
        FROM radar_items WHERE id = ?
        """,
        (
            analysis.evidence_label,
            analysis.core_mechanism[:350],
            analysis.source_locator,
            analysis.experiment_conditions[:300],
            utc_now_iso(),
            radar_item_id,
        ),
    )
    for slug in analysis.matched_topic_slugs:
        t_row = conn.execute("SELECT id FROM tech_topics WHERE slug = ?", (slug,)).fetchone()
        if t_row:
            conn.execute(
                """
                INSERT INTO radar_item_topics (radar_item_id, topic_id, relevance_weight, link_origin)
                VALUES (?, ?, 8.0, 'llm_auto')
                ON CONFLICT(radar_item_id, topic_id) DO NOTHING
                """,
                (radar_item_id, int(t_row["id"])),
            )
    rebuild_fts_indexes(conn)


def import_workspace_queue_bundle(bundle_path: Path, db_path: Path | None = None) -> dict[str, Any]:
    """Import an Antigravity/Codex-completed JSON task bundle back into SQLite ($0 workflow)."""
    data = json.loads(bundle_path.read_text(encoding="utf-8"))
    completed = data.get("completed_output")
    if not completed:
        raise ValueError(f"Bundle {bundle_path.name} has no `completed_output` populated yet.")
    task_type = data.get("task_type")
    job_id = int(data["job_id"])

    if task_type == "analyze_radar":
        validated = StructuredRadarAnalysis.model_validate(completed)
        radar_item_id = int(data["isolated_untrusted_payload"]["radar_item_id"])
        with db_session(db_path) as conn:
            apply_radar_analysis(conn, radar_item_id, validated)
            conn.execute(
                "UPDATE jobs SET status = 'succeeded', result_json = ?, finished_at = ? WHERE id = ?",
                (validated.model_dump_json(), utc_now_iso(), job_id),
            )
        return {"job_id": job_id, "task_type": task_type, "radar_item_id": radar_item_id, "status": "imported"}

    raise ValueError(f"Unsupported bundle task_type: {task_type}")
