"""SQLite WAL + FTS5 Database Engine and Schema Migrations (concept-v0.2 Section 11)."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from apps.api.config import get_settings


def utc_now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


SCHEMA_DDL = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;
PRAGMA synchronous = NORMAL;

CREATE TABLE IF NOT EXISTS sources (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    slug TEXT NOT NULL UNIQUE,
    name TEXT NOT NULL,
    source_type TEXT NOT NULL, -- arxiv, huggingface, github, lab_rss, hn, reddit, enricher, manual
    tier INTEGER NOT NULL DEFAULT 1,
    endpoint_url TEXT NOT NULL,
    cadence_minutes INTEGER NOT NULL DEFAULT 120,
    policy_note TEXT NOT NULL DEFAULT '',
    enabled INTEGER NOT NULL DEFAULT 1,
    etag TEXT,
    last_modified_header TEXT,
    last_attempt_at TEXT,
    last_success_at TEXT,
    consecutive_failures INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS researchers_orgs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    identifier TEXT NOT NULL UNIQUE, -- orcid / openalex / github_org / slug
    name TEXT NOT NULL,
    entity_kind TEXT NOT NULL DEFAULT 'org', -- researcher | org
    affiliation TEXT NOT NULL DEFAULT '',
    focus_areas_json TEXT NOT NULL DEFAULT '[]',
    tracked INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS radar_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    canonical_key TEXT NOT NULL UNIQUE, -- e.g. arxiv:2501.12345 or github:vllm-project/vllm:v0.7.0
    item_type TEXT NOT NULL, -- paper, release, model, tech_report, community, hardware
    title TEXT NOT NULL,
    primary_url TEXT NOT NULL,
    authors_or_org TEXT NOT NULL DEFAULT '',
    published_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    collected_at TEXT NOT NULL,
    publication_status TEXT NOT NULL DEFAULT 'unverified', -- preprint, accepted, published, official_release, community, unverified
    verification_badge TEXT NOT NULL DEFAULT 'author_claim', -- verified_fact, author_claim, community_report, ai_interpretation, verification_failed
    rule_score REAL NOT NULL DEFAULT 0.0,
    importance_score REAL NOT NULL DEFAULT 0.0,
    reliability_score REAL NOT NULL DEFAULT 0.0,
    popularity_signal REAL NOT NULL DEFAULT 0.0,
    score_breakdown_json TEXT NOT NULL DEFAULT '{}',
    summary_ko TEXT NOT NULL DEFAULT '',
    problem_solved TEXT NOT NULL DEFAULT '',
    core_mechanism TEXT NOT NULL DEFAULT '',
    experiment_conditions TEXT NOT NULL DEFAULT '',
    limitations TEXT NOT NULL DEFAULT '',
    code_url TEXT NOT NULL DEFAULT '',
    model_url TEXT NOT NULL DEFAULT '',
    topic_tags_json TEXT NOT NULL DEFAULT '[]',
    user_status TEXT NOT NULL DEFAULT 'unread', -- unread, read, saved, dismissed
    user_rating INTEGER NOT NULL DEFAULT 0,
    analysis_state TEXT NOT NULL DEFAULT 'rule_only', -- rule_only, queued, analyzed, queued_workspace, failed
    visibility TEXT NOT NULL DEFAULT 'personal',
    license_note TEXT NOT NULL DEFAULT 'metadata_and_own_summary_only'
);

CREATE TABLE IF NOT EXISTS source_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    radar_item_id INTEGER REFERENCES radar_items(id) ON DELETE SET NULL,
    external_id TEXT NOT NULL,
    normalized_url TEXT NOT NULL,
    title TEXT NOT NULL,
    raw_summary TEXT NOT NULL DEFAULT '',
    content_hash TEXT NOT NULL,
    published_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    collected_at TEXT NOT NULL,
    version_tag TEXT NOT NULL DEFAULT 'v1',
    raw_metadata_json TEXT NOT NULL DEFAULT '{}',
    UNIQUE(source_id, external_id, version_tag)
);

CREATE TABLE IF NOT EXISTS papers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    radar_item_id INTEGER UNIQUE REFERENCES radar_items(id) ON DELETE CASCADE,
    arxiv_id TEXT,
    arxiv_version TEXT DEFAULT 'v1',
    doi TEXT,
    openreview_id TEXT,
    title TEXT NOT NULL,
    authors_json TEXT NOT NULL DEFAULT '[]',
    venue TEXT NOT NULL DEFAULT '',
    year INTEGER,
    publication_status TEXT NOT NULL DEFAULT 'preprint',
    abstract TEXT NOT NULL DEFAULT '',
    pdf_url TEXT NOT NULL DEFAULT '',
    code_url TEXT NOT NULL DEFAULT '',
    citation_count INTEGER NOT NULL DEFAULT 0,
    visibility TEXT NOT NULL DEFAULT 'personal',
    license_note TEXT NOT NULL DEFAULT 'arxiv_or_publisher_metadata'
);

CREATE TABLE IF NOT EXISTS tech_topics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    slug TEXT NOT NULL UNIQUE,
    name_en TEXT NOT NULL,
    name_ko TEXT NOT NULL,
    domain_code TEXT NOT NULL, -- Foundations, LLM_Core, LLM_Applications, AI_Systems, AI_Hardware
    domain_label TEXT NOT NULL,
    module_code TEXT NOT NULL, -- F1..F4, C1..C7, A1..A6, S1..S4, H1..H4
    module_name TEXT NOT NULL,
    seed_wave INTEGER NOT NULL DEFAULT 0, -- 1 (Wave 1 MVP), 2 (Wave 2), 0 (Dynamic)
    is_flagship INTEGER NOT NULL DEFAULT 0,
    aliases_json TEXT NOT NULL DEFAULT '[]',
    keywords_json TEXT NOT NULL DEFAULT '[]',
    summary_ko TEXT NOT NULL DEFAULT '',
    key_question_ko TEXT NOT NULL DEFAULT '',
    common_misconception_ko TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS topic_relations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_topic_id INTEGER NOT NULL REFERENCES tech_topics(id) ON DELETE CASCADE,
    target_topic_id INTEGER NOT NULL REFERENCES tech_topics(id) ON DELETE CASCADE,
    relation_type TEXT NOT NULL, -- prerequisite, evolves_to, alternative_to, bottleneck_solved_by, flywheel_to
    rationale_ko TEXT NOT NULL DEFAULT '',
    governance_status TEXT NOT NULL DEFAULT 'approved', -- approved | draft
    UNIQUE(source_topic_id, target_topic_id, relation_type)
);

CREATE TABLE IF NOT EXISTS radar_item_topics (
    radar_item_id INTEGER NOT NULL REFERENCES radar_items(id) ON DELETE CASCADE,
    topic_id INTEGER NOT NULL REFERENCES tech_topics(id) ON DELETE CASCADE,
    relevance_weight REAL NOT NULL DEFAULT 1.0,
    link_origin TEXT NOT NULL DEFAULT 'rule_auto', -- rule_auto (Class A) | llm_auto | human
    PRIMARY KEY (radar_item_id, topic_id)
);

CREATE TABLE IF NOT EXISTS study_documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    topic_id INTEGER NOT NULL REFERENCES tech_topics(id) ON DELETE CASCADE,
    level INTEGER NOT NULL CHECK (level BETWEEN 1 AND 5),
    title TEXT NOT NULL,
    current_version_id INTEGER,
    governance_class TEXT NOT NULL DEFAULT 'B',
    human_verified INTEGER NOT NULL DEFAULT 0,
    reproduced INTEGER NOT NULL DEFAULT 0,
    visibility TEXT NOT NULL DEFAULT 'personal', -- private_draft | personal | public_verified
    license_note TEXT NOT NULL DEFAULT 'original_study_material',
    markdown_file_path TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL,
    UNIQUE(topic_id, level)
);

CREATE TABLE IF NOT EXISTS document_versions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id INTEGER NOT NULL REFERENCES study_documents(id) ON DELETE CASCADE,
    version_num INTEGER NOT NULL,
    body_markdown TEXT NOT NULL,
    spoken_script_ko TEXT NOT NULL DEFAULT '',
    change_type TEXT NOT NULL DEFAULT 'initial', -- initial, supplement, conflicting_study, bugfix, link_append
    change_reason TEXT NOT NULL DEFAULT '',
    diff_unified TEXT NOT NULL DEFAULT '',
    gate_checks_json TEXT NOT NULL DEFAULT '{}', -- G1..G5 boolean & details
    gates_passed INTEGER NOT NULL DEFAULT 0,
    source_radar_item_id INTEGER REFERENCES radar_items(id) ON DELETE SET NULL,
    generated_by TEXT NOT NULL DEFAULT 'seed_author',
    approval_status TEXT NOT NULL DEFAULT 'approved', -- draft | approved | reverted | rejected
    created_at TEXT NOT NULL,
    approved_at TEXT,
    UNIQUE(document_id, version_num)
);

CREATE TABLE IF NOT EXISTS evidences (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    target_type TEXT NOT NULL, -- radar_item, document_version, insight_report
    target_id INTEGER NOT NULL,
    evidence_label TEXT NOT NULL, -- verified_fact, author_claim, community_report, ai_interpretation
    claim_text TEXT NOT NULL,
    source_url TEXT NOT NULL,
    source_locator TEXT NOT NULL DEFAULT '', -- e.g. Section 3.2, Eq. (4), Table 2
    experiment_setup TEXT NOT NULL DEFAULT '',
    verification_status TEXT NOT NULL DEFAULT 'verified',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS insight_reports (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    slug TEXT NOT NULL UNIQUE,
    report_type TEXT NOT NULL, -- daily_briefing, weekly_digest, deep_dive, lab_tracker, research_gap
    title TEXT NOT NULL,
    period_start TEXT NOT NULL,
    period_end TEXT NOT NULL,
    body_markdown TEXT NOT NULL,
    spoken_script_ko TEXT NOT NULL DEFAULT '',
    one_tap_voice_prompt TEXT NOT NULL DEFAULT '',
    audio_rel_path TEXT NOT NULL DEFAULT '',
    related_radar_ids_json TEXT NOT NULL DEFAULT '[]',
    visibility TEXT NOT NULL DEFAULT 'personal',
    license_note TEXT NOT NULL DEFAULT 'own_synthesis',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS questions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    topic_id INTEGER NOT NULL REFERENCES tech_topics(id) ON DELETE CASCADE,
    document_version_id INTEGER REFERENCES document_versions(id) ON DELETE SET NULL,
    level INTEGER NOT NULL CHECK (level BETWEEN 1 AND 5),
    question_type TEXT NOT NULL, -- mcq, ox, short_answer, calculation, essay, oral, code
    prompt_ko TEXT NOT NULL,
    options_json TEXT NOT NULL DEFAULT '[]',
    correct_answer TEXT NOT NULL,
    rubric_checkpoints_json TEXT NOT NULL DEFAULT '[]', -- list of {id, concept, keywords, weight}
    explanation_ko TEXT NOT NULL,
    source_locator TEXT NOT NULL DEFAULT '',
    prerequisite_topic_slug TEXT NOT NULL DEFAULT '',
    commute_compatible INTEGER NOT NULL DEFAULT 1, -- 0 for heavy coding / long derivation -> Saved for Desk
    approval_status TEXT NOT NULL DEFAULT 'approved', -- approved | draft
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS assessments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL DEFAULT 'owner',
    topic_id INTEGER NOT NULL REFERENCES tech_topics(id) ON DELETE CASCADE,
    target_level INTEGER NOT NULL,
    mode TEXT NOT NULL DEFAULT 'desk', -- desk | commute_pwa | oral | external_voice
    question_ids_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'in_progress', -- in_progress | completed
    total_score REAL,
    passed INTEGER,
    started_at TEXT NOT NULL,
    completed_at TEXT
);

CREATE TABLE IF NOT EXISTS attempts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    assessment_id INTEGER NOT NULL REFERENCES assessments(id) ON DELETE CASCADE,
    user_id TEXT NOT NULL DEFAULT 'owner',
    question_id INTEGER NOT NULL REFERENCES questions(id) ON DELETE CASCADE,
    document_version_snapshot_id INTEGER,
    user_answer TEXT NOT NULL,
    auto_score REAL NOT NULL, -- 0..100
    final_score REAL NOT NULL, -- 0..100 (after optional user override)
    rubric_Result_json TEXT NOT NULL DEFAULT '{}',
    misconceptions_json TEXT NOT NULL DEFAULT '[]',
    feedback_ko TEXT NOT NULL DEFAULT '',
    confidence REAL NOT NULL DEFAULT 1.0,
    overridden_by_user INTEGER NOT NULL DEFAULT 0,
    override_reason TEXT NOT NULL DEFAULT '',
    attempted_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS skill_states (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL DEFAULT 'owner',
    topic_id INTEGER NOT NULL REFERENCES tech_topics(id) ON DELETE CASCADE,
    current_state TEXT NOT NULL DEFAULT 'unstarted',
    -- unstarted, studying, concept_understood, principle_explainable, applicable, research_ready, review_needed
    peak_state TEXT NOT NULL DEFAULT 'unstarted',
    sample_assessments_count INTEGER NOT NULL DEFAULT 0,
    sample_questions_count INTEGER NOT NULL DEFAULT 0,
    last_score REAL,
    interval_step INTEGER NOT NULL DEFAULT 0, -- index into [1, 3, 7, 14, 30] days
    due_at TEXT,
    weak_Point_note TEXT NOT NULL DEFAULT '',
    last_studied_at TEXT,
    last_assessed_at TEXT,
    updated_at TEXT NOT NULL,
    UNIQUE(user_id, topic_id)
);

CREATE TABLE IF NOT EXISTS review_tasks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL DEFAULT 'owner',
    topic_id INTEGER NOT NULL REFERENCES tech_topics(id) ON DELETE CASCADE,
    trigger_reason TEXT NOT NULL, -- spaced_repetition | failed_attempt | weak_prerequisite | saved_for_desk
    source_question_id INTEGER REFERENCES questions(id) ON DELETE SET NULL,
    due_at TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending', -- pending | completed | skipped
    payload_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    completed_at TEXT
);

CREATE TABLE IF NOT EXISTS learning_sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL DEFAULT 'owner',
    topic_id INTEGER REFERENCES tech_topics(id) ON DELETE SET NULL,
    session_mode TEXT NOT NULL, -- desk | commute_pwa | external_voice
    duration_minutes INTEGER NOT NULL DEFAULT 10,
    summary_ko TEXT NOT NULL,
    user_confirmed INTEGER NOT NULL DEFAULT 1,
    client_event_id TEXT UNIQUE,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS user_preferences (
    user_id TEXT PRIMARY KEY DEFAULT 'owner',
    focus_domains_json TEXT NOT NULL DEFAULT '["LLM_Core","LLM_Applications","AI_Systems","AI_Hardware"]',
    preferred_briefing_minutes INTEGER NOT NULL DEFAULT 15,
    excluded_keywords_json TEXT NOT NULL DEFAULT '[]',
    theme TEXT NOT NULL DEFAULT 'dark',
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_type TEXT NOT NULL, -- collect, analyze_radar, verify_doc, generate_briefing, generate_tts
    provider_name TEXT NOT NULL DEFAULT 'deterministic',
    status TEXT NOT NULL DEFAULT 'pending', -- pending, running, succeeded, queued_workspace, throttled, failed
    payload_json TEXT NOT NULL DEFAULT '{}',
    result_json TEXT NOT NULL DEFAULT '{}',
    error_code TEXT NOT NULL DEFAULT '',
    error_message TEXT NOT NULL DEFAULT '',
    retry_count INTEGER NOT NULL DEFAULT 0,
    consumes_llm_budget INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT
);

CREATE TABLE IF NOT EXISTS publications (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_version_id INTEGER REFERENCES document_versions(id) ON DELETE SET NULL,
    insight_report_id INTEGER REFERENCES insight_reports(id) ON DELETE SET NULL,
    target_channel TEXT NOT NULL, -- github_public | notion_markdown | notion_api
    external_path_or_id TEXT NOT NULL,
    personal_commentary TEXT NOT NULL DEFAULT '',
    human_verified_confirmed INTEGER NOT NULL DEFAULT 1,
    published_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS audit_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    actor TEXT NOT NULL, -- owner_ui, mcp_read, mcp_write, scheduler
    action TEXT NOT NULL,
    target_ref TEXT NOT NULL DEFAULT '',
    detail_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS tracked_authors (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    affiliation TEXT NOT NULL DEFAULT '',
    openalex_author_id TEXT NOT NULL UNIQUE,
    orcid TEXT NOT NULL DEFAULT '',
    works_count INTEGER NOT NULL DEFAULT 0,
    cited_by_count INTEGER NOT NULL DEFAULT 0,
    focus_tags_json TEXT NOT NULL DEFAULT '[]',
    notes_ko TEXT NOT NULL DEFAULT '',
    last_synced_at TEXT,
    created_at TEXT NOT NULL
);

-- Full-Text Search (FTS5) Virtual Tables for Korean + English technical search
CREATE VIRTUAL TABLE IF NOT EXISTS fts_radar USING fts5(
    radar_item_id UNINDEXED,
    title,
    summary_ko,
    core_mechanism,
    authors_or_org,
    topic_tags
);

CREATE VIRTUAL TABLE IF NOT EXISTS fts_study USING fts5(
    document_id UNINDEXED,
    topic_slug UNINDEXED,
    level UNINDEXED,
    title,
    body_markdown
);
"""


def get_connection(db_path: Path | None = None) -> sqlite3.Connection:
    resolved_path = db_path or get_settings().sqlite_db_path
    resolved_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(resolved_path), timeout=30.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


@contextmanager
def db_session(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path | None = None) -> None:
    with db_session(db_path) as conn:
        conn.executescript(SCHEMA_DDL)
        rt_cols = {r["name"] for r in conn.execute("PRAGMA table_info(review_tasks)").fetchall()}
        if "payload_json" not in rt_cols:
            conn.execute("ALTER TABLE review_tasks ADD COLUMN payload_json TEXT NOT NULL DEFAULT '{}'")
        now = utc_now_iso()
        conn.execute(
            """
            INSERT OR IGNORE INTO user_preferences (user_id, updated_at)
            VALUES ('owner', ?)
            """,
            (now,),
        )


def rebuild_fts_indexes(conn: sqlite3.Connection) -> None:
    conn.execute("DELETE FROM fts_radar;")
    radar_rows = conn.execute(
        "SELECT id, title, summary_ko, core_mechanism, authors_or_org, topic_tags_json FROM radar_items"
    ).fetchall()
    for r in radar_rows:
        tags = " ".join(json.loads(r["topic_tags_json"] or "[]"))
        conn.execute(
            "INSERT INTO fts_radar (radar_item_id, title, summary_ko, core_mechanism, authors_or_org, topic_tags) VALUES (?, ?, ?, ?, ?, ?)",
            (r["id"], r["title"], r["summary_ko"], r["core_mechanism"], r["authors_or_org"], tags),
        )

    conn.execute("DELETE FROM fts_study;")
    study_rows = conn.execute(
        """
        SELECT sd.id AS document_id, tt.slug AS topic_slug, sd.level, sd.title, dv.body_markdown
        FROM study_documents sd
        JOIN tech_topics tt ON tt.id = sd.topic_id
        JOIN document_versions dv ON dv.id = sd.current_version_id
        """
    ).fetchall()
    for s in study_rows:
        conn.execute(
            "INSERT INTO fts_study (document_id, topic_slug, level, title, body_markdown) VALUES (?, ?, ?, ?, ?)",
            (s["document_id"], s["topic_slug"], s["level"], s["title"], s["body_markdown"]),
        )


def row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None
    return dict(row)
