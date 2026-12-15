"""Study Service, G1-G5 Substance Hardware Gates & Class B Diff Governance (ADR-0004)."""

from __future__ import annotations

import difflib
import json
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from apps.api.config import get_settings
from apps.api.db import rebuild_fts_indexes, utc_now_iso

QUANT_RE = re.compile(
    r"(\b\d+(?:[.,]\d+)?\s*(?:GB|MB|KB|KiB|GiB|TB|TFLOPS|GFLOPS|GB/s|TB/s|ms|us|tok/s|bytes|%|배|바이트|토큰)|O\([^)]+\))",
    re.IGNORECASE,
)
MATH_OR_SCHEMA_RE = re.compile(r"(\$\$|\$[^$\n]+\$|JSON Schema|상태 전이|State Machine)", re.IGNORECASE)
SHAPE_OR_FAILURE_RE = re.compile(
    r"(\\mathbb\{R\}|\[B\s*,|\(B\s*,|shape|차원|Failure Mode|실패 모드|복잡도)",
    re.IGNORECASE,
)
PYTHON_BLOCK_RE = re.compile(r"```python\s*\n(.*?)```", re.DOTALL)
PROD_FRAMEWORK_RE = re.compile(
    r"\b(vLLM|SGLang|Transformers|HuggingFace|TRL|PEFT|DeepSpeed|PyTorch|FastMCP|XGrammar|Outlines|Triton|FlashAttention)\b",
    re.IGNORECASE,
)
MARKDOWN_TABLE_RE = re.compile(r"\|[^\n]+\|\s*\n\|[\s:\-|]+\|")
ANTIPATTERN_RE = re.compile(r"(When NOT to Use|안티패턴|쓰지 말아야|도입하면 안 되는|피해야 할)", re.IGNORECASE)
RAW_LATEX_IN_SPEECH_RE = re.compile(r"(\\frac|\\mathbb|\\sum|\\prod|\\sqrt|\\mathcal|\$\$)")


@dataclass
class EvidenceSeed:
    claim_text: str
    source_url: str
    source_locator: str  # e.g. "DeepSeek-V2 Paper, Section 2.1, Eq. (9)-(11)"
    experiment_setup: str = ""
    evidence_label: str = "verified_fact"


@dataclass
class StudyDocSeed:
    topic_slug: str
    level: int
    title: str
    body_markdown: str
    spoken_script_ko: str
    evidences: list[EvidenceSeed] = field(default_factory=list)


@dataclass
class QuestionSeed:
    topic_slug: str
    level: int
    question_type: str  # mcq | ox | short_answer | calculation | essay | oral | code
    prompt_ko: str
    correct_answer: str
    explanation_ko: str
    options: list[str] = field(default_factory=list)
    rubric_checkpoints: list[dict[str, Any]] = field(default_factory=list)
    source_locator: str = ""
    prerequisite_topic_slug: str = ""
    commute_compatible: bool = True


def validate_study_gates(
    level: int,
    body_markdown: str,
    spoken_script_ko: str,
    evidences: list[EvidenceSeed | dict[str, Any]],
) -> dict[str, Any]:
    """Enforces the 5 Mandatory Substance Gates (G1-G5) defined in study-curriculum-blueprint.md."""
    code_blocks = PYTHON_BLOCK_RE.findall(body_markdown or "")
    total_code_lines = sum(
        len([ln for ln in blk.splitlines() if ln.strip() and not ln.strip().startswith("#")])
        for blk in code_blocks
    )

    has_locator = any(
        bool((e.source_locator if isinstance(e, EvidenceSeed) else e.get("source_locator", "")).strip())
        for e in evidences
    )
    clean_speech = len((spoken_script_ko or "").strip()) >= 100 and not RAW_LATEX_IN_SPEECH_RE.search(
        spoken_script_ko or ""
    )

    g1 = bool(QUANT_RE.search(body_markdown or ""))
    g2 = bool(MATH_OR_SCHEMA_RE.search(body_markdown or "")) and bool(
        SHAPE_OR_FAILURE_RE.search(body_markdown or "")
    )
    g3 = (total_code_lines >= 25) and bool(PROD_FRAMEWORK_RE.search(body_markdown or ""))
    g4 = bool(MARKDOWN_TABLE_RE.search(body_markdown or "")) and bool(
        ANTIPATTERN_RE.search(body_markdown or "")
    )
    g5 = has_locator and clean_speech

    if level < 3:
        # Lv.1-2 require intuitive G1 motivation and clean G5 spoken script/evidence
        passed = g1 and g5 and len((body_markdown or "").strip()) >= 400
    else:
        passed = all([g1, g2, g3, g4, g5])

    return {
        "level": level,
        "required_full_gates": level >= 3,
        "passed": passed,
        "G1_quantitative_why": g1,
        "G2_exact_mechanics_shape_or_schema": g2,
        "G3_from_scratch_code_and_prod_mapping": g3,
        "G3_non_comment_code_lines": total_code_lines,
        "G4_comparison_table_and_antipatterns": g4,
        "G5_anchor_locator_and_clean_spoken_script": g5,
    }


def upsert_study_document_seed(conn: sqlite3.Connection, seed: StudyDocSeed) -> int:
    gates = validate_study_gates(seed.level, seed.body_markdown, seed.spoken_script_ko, seed.evidences)
    if not gates["passed"]:
        raise ValueError(
            f"Study Gate Validation Failed for {seed.topic_slug} Lv.{seed.level}: {json.dumps(gates, ensure_ascii=False)}"
        )

    t_row = conn.execute("SELECT id FROM tech_topics WHERE slug = ?", (seed.topic_slug,)).fetchone()
    if not t_row:
        raise ValueError(f"Unknown topic_slug: {seed.topic_slug}")
    topic_id = int(t_row["id"])
    now = utc_now_iso()

    settings = get_settings()
    draft_dir = settings.drafts_dir / seed.topic_slug
    draft_dir.mkdir(parents=True, exist_ok=True)
    md_path = draft_dir / f"lv{seed.level}.md"
    md_path.write_text(seed.body_markdown, encoding="utf-8")

    existing_doc = conn.execute(
        "SELECT id, current_version_id FROM study_documents WHERE topic_id = ? AND level = ?",
        (topic_id, seed.level),
    ).fetchone()

    if existing_doc:
        doc_id = int(existing_doc["id"])
        ver_id = int(existing_doc["current_version_id"] or 0)
        if ver_id:
            conn.execute(
                """
                UPDATE document_versions
                SET body_markdown = ?, spoken_script_ko = ?, gate_checks_json = ?, gates_passed = 1
                WHERE id = ?
                """,
                (
                    seed.body_markdown,
                    seed.spoken_script_ko,
                    json.dumps(gates, ensure_ascii=False),
                    ver_id,
                ),
            )
        conn.execute(
            "UPDATE study_documents SET title = ?, markdown_file_path = ?, updated_at = ? WHERE id = ?",
            (seed.title, str(md_path), now, doc_id),
        )
    else:
        cur_doc = conn.execute(
            """
            INSERT INTO study_documents (
                topic_id, level, title, governance_class, human_verified,
                reproduced, visibility, markdown_file_path, updated_at
            ) VALUES (?, ?, ?, 'B', 0, 0, 'personal', ?, ?)
            """,
            (topic_id, seed.level, seed.title, str(md_path), now),
        )
        doc_id = int(cur_doc.lastrowid)
        cur_ver = conn.execute(
            """
            INSERT INTO document_versions (
                document_id, version_num, body_markdown, spoken_script_ko,
                change_type, change_reason, gate_checks_json, gates_passed,
                generated_by, approval_status, created_at, approved_at
            ) VALUES (?, 1, ?, ?, 'initial', 'Wave 1 high-density LLM curriculum seed', ?, 1, 'ai_seed_draft', 'approved', ?, ?)
            """,
            (
                doc_id,
                seed.body_markdown,
                seed.spoken_script_ko,
                json.dumps(gates, ensure_ascii=False),
                now,
                now,
            ),
        )
        ver_id = int(cur_ver.lastrowid)
        conn.execute("UPDATE study_documents SET current_version_id = ? WHERE id = ?", (ver_id, doc_id))

        for ev in seed.evidences:
            conn.execute(
                """
                INSERT INTO evidences (
                    target_type, target_id, evidence_label, claim_text,
                    source_url, source_locator, experiment_setup, verification_status, created_at
                ) VALUES ('document_version', ?, ?, ?, ?, ?, ?, 'verified', ?)
                """,
                (
                    ver_id,
                    ev.evidence_label,
                    ev.claim_text,
                    ev.source_url,
                    ev.source_locator,
                    ev.experiment_setup,
                    now,
                ),
            )

    return doc_id


def upsert_question_seed(conn: sqlite3.Connection, q: QuestionSeed) -> int:
    t_row = conn.execute("SELECT id FROM tech_topics WHERE slug = ?", (q.topic_slug,)).fetchone()
    if not t_row:
        raise ValueError(f"Unknown topic_slug: {q.topic_slug}")
    topic_id = int(t_row["id"])

    doc_row = conn.execute(
        "SELECT current_version_id FROM study_documents WHERE topic_id = ? AND level = ?",
        (topic_id, q.level),
    ).fetchone()
    doc_ver_id = int(doc_row["current_version_id"]) if doc_row and doc_row["current_version_id"] else None

    existing = conn.execute(
        "SELECT id FROM questions WHERE topic_id = ? AND level = ? AND prompt_ko = ?",
        (topic_id, q.level, q.prompt_ko),
    ).fetchone()
    if existing:
        return int(existing["id"])

    cur = conn.execute(
        """
        INSERT INTO questions (
            topic_id, document_version_id, level, question_type, prompt_ko,
            options_json, correct_answer, rubric_checkpoints_json, explanation_ko,
            source_locator, prerequisite_topic_slug, commute_compatible, approval_status, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'approved', ?)
        """,
        (
            topic_id,
            doc_ver_id,
            q.level,
            q.question_type,
            q.prompt_ko,
            json.dumps(q.options, ensure_ascii=False),
            q.correct_answer,
            json.dumps(q.rubric_checkpoints, ensure_ascii=False),
            q.explanation_ko,
            q.source_locator,
            q.prerequisite_topic_slug,
            1 if q.commute_compatible else 0,
            utc_now_iso(),
        ),
    )
    return int(cur.lastrowid)


def propose_class_b_document_draft(
    conn: sqlite3.Connection,
    document_id: int,
    new_body_markdown: str,
    new_spoken_script_ko: str,
    change_type: str,
    change_reason: str,
    source_radar_item_id: int | None = None,
    generated_by: str = "knowledge_curator",
) -> dict[str, Any]:
    """ADR-0004 Class B Governance: Never overwrite approved body directly; create an isolated Diff draft."""
    doc = conn.execute(
        "SELECT id, level, current_version_id FROM study_documents WHERE id = ?",
        (document_id,),
    ).fetchone()
    if not doc:
        raise ValueError(f"StudyDocument {document_id} not found.")

    cur_ver = conn.execute(
        "SELECT version_num, body_markdown FROM document_versions WHERE id = ?",
        (doc["current_version_id"],),
    ).fetchone()
    old_body = cur_ver["body_markdown"] if cur_ver else ""
    max_ver_row = conn.execute(
        "SELECT COALESCE(MAX(version_num), 0) AS mv FROM document_versions WHERE document_id = ?",
        (document_id,),
    ).fetchone()
    next_ver = int(max_ver_row["mv"]) + 1

    diff_lines = list(
        difflib.unified_diff(
            old_body.splitlines(),
            new_body_markdown.splitlines(),
            fromfile=f"v{cur_ver['version_num'] if cur_ver else 0}",
            tofile=f"v{next_ver}-draft",
            lineterm="",
        )
    )
    diff_unified = "\n".join(diff_lines)

    ev_rows = (
        conn.execute(
            "SELECT source_locator FROM evidences WHERE target_type = 'document_version' AND target_id = ?",
            (doc["current_version_id"],),
        ).fetchall()
        if doc["current_version_id"]
        else []
    )
    gates = validate_study_gates(
        int(doc["level"]),
        new_body_markdown,
        new_spoken_script_ko,
        [{"source_locator": r["source_locator"]} for r in ev_rows] or [{"source_locator": "Radar Linked Evidence"}],
    )

    cur = conn.execute(
        """
        INSERT INTO document_versions (
            document_id, version_num, body_markdown, spoken_script_ko,
            change_type, change_reason, diff_unified, gate_checks_json, gates_passed,
            source_radar_item_id, generated_by, approval_status, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'draft', ?)
        """,
        (
            document_id,
            next_ver,
            new_body_markdown,
            new_spoken_script_ko,
            change_type,
            change_reason,
            diff_unified,
            json.dumps(gates, ensure_ascii=False),
            1 if gates["passed"] else 0,
            source_radar_item_id,
            generated_by,
            utc_now_iso(),
        ),
    )
    return {
        "draft_version_id": int(cur.lastrowid),
        "document_id": document_id,
        "version_num": next_ver,
        "gates_passed": gates["passed"],
        "diff_preview": diff_unified[:1200],
    }


def approve_class_b_draft(conn: sqlite3.Connection, draft_version_id: int) -> dict[str, Any]:
    draft = conn.execute(
        "SELECT id, document_id, version_num, body_markdown, gates_passed, approval_status FROM document_versions WHERE id = ?",
        (draft_version_id,),
    ).fetchone()
    if not draft:
        raise ValueError(f"Draft version {draft_version_id} not found.")
    if draft["approval_status"] != "draft":
        raise ValueError(f"Version {draft_version_id} is not in 'draft' state.")

    doc = conn.execute("SELECT level, markdown_file_path FROM study_documents WHERE id = ?", (draft["document_id"],)).fetchone()
    if int(doc["level"]) >= 3 and not int(draft["gates_passed"]):
        raise ValueError("Cannot approve Lv.3+ draft that failed G1-G5 substance gates.")

    now = utc_now_iso()
    conn.execute(
        "UPDATE document_versions SET approval_status = 'approved', approved_at = ? WHERE id = ?",
        (now, draft_version_id),
    )
    conn.execute(
        "UPDATE study_documents SET current_version_id = ?, updated_at = ? WHERE id = ?",
        (draft_version_id, now, draft["document_id"]),
    )
    if doc["markdown_file_path"]:
        Path(doc["markdown_file_path"]).write_text(draft["body_markdown"], encoding="utf-8")
    rebuild_fts_indexes(conn)
    return {"document_id": int(draft["document_id"]), "active_version_id": draft_version_id, "version_num": int(draft["version_num"])}


def revert_study_document(conn: sqlite3.Connection, document_id: int) -> dict[str, Any]:
    """One-click rollback to the immediately preceding approved DocumentVersion."""
    doc = conn.execute("SELECT id, current_version_id, markdown_file_path FROM study_documents WHERE id = ?", (document_id,)).fetchone()
    if not doc:
        raise ValueError(f"Document {document_id} not found.")

    prev = conn.execute(
        """
        SELECT id, version_num, body_markdown
        FROM document_versions
        WHERE document_id = ? AND approval_status = 'approved' AND id != ?
        ORDER BY version_num DESC LIMIT 1
        """,
        (document_id, doc["current_version_id"]),
    ).fetchone()
    if not prev:
        raise ValueError("No previous approved version available to revert to.")

    conn.execute(
        "UPDATE document_versions SET approval_status = 'reverted' WHERE id = ?",
        (doc["current_version_id"],),
    )
    conn.execute(
        "UPDATE study_documents SET current_version_id = ?, updated_at = ? WHERE id = ?",
        (prev["id"], utc_now_iso(), document_id),
    )
    if doc["markdown_file_path"]:
        Path(doc["markdown_file_path"]).write_text(prev["body_markdown"], encoding="utf-8")
    rebuild_fts_indexes(conn)
    return {"document_id": document_id, "reverted_to_version_id": int(prev["id"]), "version_num": int(prev["version_num"])}
