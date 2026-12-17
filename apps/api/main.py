"""AI Tech Atlas FastAPI Backend (`/api/v1`) — Shared Service Layer for Web/PWA & MCP."""

from __future__ import annotations

import json
import re
import time
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from apps.api.config import get_settings
from apps.api.db import db_session, utc_now_iso
from apps.api.seed_taxonomy import init_and_seed
from apps.api.services.assessment_service import (
    STATE_LABELS_KO,
    override_attempt_score,
    record_study_activity,
    refresh_overdue_skill_states,
    start_assessment_session,
    submit_assessment_answers,
)
from apps.api.services.author_tracker import (
    add_tracked_author,
    list_tracked_authors,
    remove_tracked_author,
    search_openalex_authors,
    sync_tracked_author_papers,
)
from apps.api.services.code_runner import list_coding_challenges, run_coding_challenge
from apps.api.services.commute_and_portfolio import (
    build_offline_commute_pack,
    complete_desk_task,
    export_notion_markdown_bundle,
    list_desk_queue,
    promote_document_to_public_portfolio,
    publish_document_to_notion_api,
    save_for_desk,
    sync_offline_commute_events,
    synthesize_korean_audio,
    transcribe_local_audio_bytes,
)
from apps.api.services.frontier_tracker import get_frontier_model_tracker
from apps.api.services.insight_service import (
    create_living_knowledge_proposal_from_radar,
    generate_daily_briefing,
    generate_weekly_digest,
)
from apps.api.services.study_service import approve_class_b_draft, revert_study_document
from apps.api.services.tts_engine import DEFAULT_VOICE_ID, list_voice_presets, synthesize_natural_korean_audio
from apps.api.services.video_recommendations import get_recommended_videos
from scripts.export_static_mirror import build_static_mirror_snapshot
from workers.agents.analyst import analyze_radar_item_tier2, drain_queued_radar_tier2, import_workspace_queue_bundle
from workers.agents.providers import get_active_provider_status
from workers.collectors.models import CollectedRawItem, extract_arxiv_id, normalize_url
from workers.collectors.tier2 import enrich_papers_via_openalex_and_s2, run_tier2_collection_and_enrichment
from workers.pipeline.ranker_and_ingestor import ingest_collected_items, run_windowed_catchup_collection
from workers.seeds.loader import seed_wave1_curriculum


class RunCodingChallengeRequest(BaseModel):
    code: str = Field(min_length=5, max_length=8000)
    promote_mastery: bool = True


class SynthesizeAudioRequest(BaseModel):
    slug: str = Field(min_length=1, max_length=120)
    text: str = Field(min_length=2, max_length=12000)
    voice_id: str = DEFAULT_VOICE_ID
    speed: float = Field(default=1.0, ge=0.8, le=1.4)
    force: bool = False


class QuickClipRequest(BaseModel):
    url: str
    title: str
    notes: str = ""
    item_type: str = "paper"


class RadarFeedbackRequest(BaseModel):
    user_status: str = Field(default="saved", pattern="^(unread|read|saved|dismissed)$")
    user_rating: int = Field(default=0, ge=-1, le=5)


class ProposeFromRadarRequest(BaseModel):
    radar_item_id: int
    document_id: int | None = None


class OfflineSyncRequest(BaseModel):
    events: list[dict[str, Any]]


class LearningSessionRequest(BaseModel):
    topic_slug: str
    mode: str = "desk"
    duration_minutes: int = 15
    summary_ko: str = "Study 문서 정독"
    user_confirmed: bool = True
    client_event_id: str | None = None


class StartAssessmentRequest(BaseModel):
    topic_slug: str
    target_level: int = 2
    mode: str = "desk"
    max_questions: int = 6


class SubmitAnswersRequest(BaseModel):
    answers: list[dict[str, Any]]
    user_confirmed: bool = True


class OverrideAttemptRequest(BaseModel):
    new_score: float = Field(ge=0.0, le=100.0)
    reason: str = Field(min_length=3)


class PortfolioExportRequest(BaseModel):
    document_id: int
    personal_commentary: str = ""


class PromotePublicRequest(BaseModel):
    document_id: int
    personal_commentary: str
    human_verified_confirmed: bool = False
    reproduced_experiment: bool = False


class ImportBundleRequest(BaseModel):
    bundle_filename: str


class TrackAuthorRequest(BaseModel):
    name: str = Field(min_length=2, max_length=120)
    openalex_author_id: str = Field(min_length=2, max_length=80)
    affiliation: str = ""
    orcid: str = ""
    works_count: int = 0
    cited_by_count: int = 0
    focus_tags: list[str] = Field(default_factory=list)
    notes_ko: str = ""


class SaveForDeskRequest(BaseModel):
    topic_slug: str = Field(min_length=1, max_length=120)
    level: int = Field(default=3, ge=1, le=5)
    note_ko: str = ""


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    init_and_seed()
    seed_wave1_curriculum()

    scheduler: AsyncIOScheduler | None = None
    if settings.scheduler_enabled:
        scheduler = AsyncIOScheduler()
        scheduler.add_job(run_windowed_catchup_collection, "interval", minutes=60, id="hourly_catchup")
        scheduler.start()
    try:
        yield
    finally:
        if scheduler:
            scheduler.shutdown(wait=False)


def create_app(db_path: Path | None = None, enable_lifespan: bool = True) -> FastAPI:
    app = FastAPI(
        title="AI Tech Atlas API",
        version="0.2.0",
        description="Personal AI/LLM Research Radar, Living Encyclopedia & Dual-Mode Voice Tutor API",
        lifespan=lifespan if enable_lifespan else None,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _db():
        return db_session(db_path)

    # ------------------------- Health & Home Dashboard -------------------------
    @app.get("/api/v1/health")
    def health() -> dict[str, Any]:
        cfg = get_settings()
        return {
            "status": "ok",
            "app_name": cfg.app_name,
            "version": "0.2.0",
            "hard_cost_cap_usd": cfg.hard_cost_cap_usd,
            "provider_status": get_active_provider_status(cfg),
            "timestamp": utc_now_iso(),
        }

    @app.get("/api/v1/dashboard")
    def get_dashboard() -> dict[str, Any]:
        cfg = get_settings()
        with _db() as conn:
            refresh_overdue_skill_states(conn)
            radar_total = conn.execute("SELECT COUNT(*) AS c FROM radar_items").fetchone()["c"]
            study_docs_total = conn.execute("SELECT COUNT(*) AS c FROM study_documents").fetchone()["c"]
            questions_total = conn.execute("SELECT COUNT(*) AS c FROM questions WHERE approval_status = 'approved'").fetchone()["c"]
            pending_drafts = conn.execute(
                "SELECT COUNT(*) AS c FROM document_versions WHERE approval_status = 'draft'"
            ).fetchone()["c"]

            state_counts_rows = conn.execute(
                "SELECT current_state, COUNT(*) AS c FROM skill_states WHERE user_id = 'owner' GROUP BY current_state"
            ).fetchall()
            state_counts = {r["current_state"]: int(r["c"]) for r in state_counts_rows}

            top_radar = [
                {**dict(r), "topic_tags": json.loads(r["topic_tags_json"] or "[]")}
                for r in conn.execute(
                    "SELECT * FROM radar_items ORDER BY importance_score DESC, published_at DESC LIMIT 6"
                ).fetchall()
            ]
            due_reviews = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT rt.id, rt.trigger_reason, rt.due_at, tt.slug AS topic_slug, tt.name_ko AS topic_name_ko
                    FROM review_tasks rt
                    JOIN tech_topics tt ON tt.id = rt.topic_id
                    WHERE rt.user_id = 'owner' AND rt.status = 'pending'
                    ORDER BY rt.due_at ASC LIMIT 6
                    """
                ).fetchall()
            ]

            now_dt = datetime.now(UTC)
            t_5h = (now_dt - timedelta(hours=5)).replace(microsecond=0).isoformat()
            t_24h = (now_dt - timedelta(hours=24)).replace(microsecond=0).isoformat()
            used_5h = conn.execute(
                "SELECT COUNT(*) AS c FROM jobs WHERE consumes_llm_budget = 1 AND status = 'succeeded' AND created_at >= ?",
                (t_5h,),
            ).fetchone()["c"]
            used_24h = conn.execute(
                "SELECT COUNT(*) AS c FROM jobs WHERE consumes_llm_budget = 1 AND status = 'succeeded' AND created_at >= ?",
                (t_24h,),
            ).fetchone()["c"]
            queued_ws = conn.execute(
                "SELECT COUNT(*) AS c FROM jobs WHERE status = 'queued_workspace'"
            ).fetchone()["c"]

            sources = [
                dict(s)
                for s in conn.execute("SELECT slug, name, source_type, last_success_at, consecutive_failures FROM sources").fetchall()
            ]

            briefing = generate_daily_briefing(conn, minutes=15)

        return {
            "counts": {
                "radar_items": radar_total,
                "study_documents": study_docs_total,
                "questions": questions_total,
                "pending_class_b_drafts": pending_drafts,
            },
            "mastery_distribution": state_counts,
            "llm_budget": {
                "hard_cost_cap_usd": cfg.hard_cost_cap_usd,
                "used_5h": used_5h,
                "limit_5h": cfg.max_auto_jobs_per_5h_window,
                "used_24h": used_24h,
                "limit_24h": cfg.max_auto_jobs_per_day,
                "workspace_queue_pending": queued_ws,
                "provider_status": get_active_provider_status(cfg),
            },
            "latest_briefing": {
                "id": briefing["id"],
                "slug": briefing["slug"],
                "title": briefing["title"],
                "audio_url": briefing.get("audio_rel_path") or "",
                "spoken_preview": briefing["spoken_script_ko"][:260],
            },
            "top_radar": top_radar,
            "due_reviews": due_reviews,
            "sources": sources,
        }

    # ------------------------- GitHub AI Trending Top 5 (Cached $0) -------------------------
    _gh_trending_cache: dict[str, Any] = {"fetched_at": 0.0, "items": [], "source": "cache"}

    @app.get("/api/v1/github/trending")
    def get_github_trending(limit: int = Query(default=5, ge=1, le=10), force: bool = False) -> dict[str, Any]:
        now_ts = time.time()
        if not force and _gh_trending_cache["items"] and (now_ts - float(_gh_trending_cache["fetched_at"])) < 1800:
            return {
                "source": _gh_trending_cache["source"],
                "updated_at": _gh_trending_cache.get("updated_at") or utc_now_iso(),
                "items": _gh_trending_cache["items"][:limit],
            }

        cfg = get_settings()
        since_date = (datetime.now(UTC) - timedelta(days=30)).strftime("%Y-%m-%d")
        headers = {
            "User-Agent": "ai-tech-atlas/0.2",
            "Accept": "application/vnd.github+json",
        }
        if cfg.github_public_token:
            headers["Authorization"] = f"Bearer {cfg.github_public_token}"

        try:
            with httpx.Client(timeout=8.0, headers=headers) as client:
                resp = client.get(
                    "https://api.github.com/search/repositories",
                    params={
                        "q": f"(llm OR agent OR transformer OR ai) created:>{since_date}",
                        "sort": "stars",
                        "order": "desc",
                        "per_page": 10,
                    },
                )
            if resp.status_code == 200:
                raw_repos = resp.json().get("items") or []
                items = []
                for idx, repo in enumerate(raw_repos[:10], start=1):
                    desc = (repo.get("description") or "").strip()
                    items.append(
                        {
                            "rank": idx,
                            "full_name": repo.get("full_name") or "",
                            "html_url": repo.get("html_url") or "",
                            "stars": int(repo.get("stargazers_count") or 0),
                            "language": repo.get("language") or "AI",
                            "description": desc[:140] if desc else "최근 30일 급상승 AI/LLM 오픈소스 프로젝트",
                        }
                    )
                if items:
                    updated_iso = utc_now_iso()
                    _gh_trending_cache.update({"fetched_at": now_ts, "items": items, "source": "github_search_30d", "updated_at": updated_iso})
                    return {"source": "github_search_30d", "updated_at": updated_iso, "items": items[:limit]}
        except Exception:
            pass

        # Fallback: top distinct OSS repos from local SQLite radar_items
        with _db() as conn:
            rows = conn.execute(
                """
                SELECT title, primary_url, authors_or_org, importance_score, summary_ko
                FROM radar_items
                WHERE item_type = 'release'
                ORDER BY importance_score DESC, published_at DESC
                LIMIT 40
                """
            ).fetchall()
        seen_repos: set[str] = set()
        fallback_items = []
        for r in rows:
            m = re.match(r"^\[([^\]]+)\]", r["title"] or "")
            repo_name = m.group(1) if m else (r["authors_or_org"] or r["title"])
            if repo_name in seen_repos:
                continue
            seen_repos.add(repo_name)
            clean_desc = re.sub(r"^\[[^\]]+\]\s*", "", r["summary_ko"] or "")
            clean_desc = re.sub(r"[#*`]+", "", clean_desc).strip()
            fallback_items.append(
                {
                    "rank": len(fallback_items) + 1,
                    "full_name": repo_name,
                    "html_url": r["primary_url"],
                    "stars": 0,
                    "language": "OSS",
                    "description": clean_desc[:120],
                }
            )
            if len(fallback_items) >= limit:
                break
        return {"source": "local_fallback", "updated_at": utc_now_iso(), "items": fallback_items}

    # ------------------------- Radar & Papers -------------------------
    @app.get("/api/v1/radar")
    def list_radar(
        q: str = "",
        item_type: str = "",
        topic_slug: str = "",
        verification_badge: str = "",
        publication_status: str = "",
        min_score: float = 0.0,
        limit: int = Query(default=60, le=120),
    ) -> dict[str, Any]:
        with _db() as conn:
            clauses = ["ri.importance_score >= ?"]
            params: list[Any] = [min_score]

            if item_type:
                clauses.append("ri.item_type = ?")
                params.append(item_type)
            if verification_badge:
                clauses.append("ri.verification_badge = ?")
                params.append(verification_badge)
            if publication_status:
                clauses.append("ri.publication_status = ?")
                params.append(publication_status)
            if topic_slug:
                clauses.append(
                    "EXISTS (SELECT 1 FROM radar_item_topics rit JOIN tech_topics tt ON tt.id = rit.topic_id WHERE rit.radar_item_id = ri.id AND tt.slug = ?)"
                )
                params.append(topic_slug)
            if q.strip():
                like = f"%{q.strip()}%"
                clauses.append("(ri.title LIKE ? OR ri.summary_ko LIKE ? OR ri.core_mechanism LIKE ? OR ri.authors_or_org LIKE ? OR COALESCE(p.venue, '') LIKE ?)")
                params.extend([like, like, like, like, like])

            where_sql = " AND ".join(clauses)
            params.append(limit)
            rows = conn.execute(
                f"""
                SELECT ri.*,
                       COALESCE(p.venue, '') AS venue,
                       COALESCE(p.citation_count, 0) AS citation_count,
                       (SELECT COUNT(*) FROM source_items si WHERE si.radar_item_id = ri.id) AS linked_sources_count
                FROM radar_items ri
                LEFT JOIN papers p ON p.radar_item_id = ri.id
                WHERE {where_sql}
                ORDER BY ri.importance_score DESC, ri.published_at DESC
                LIMIT ?
                """,
                params,
            ).fetchall()

            items = [
                {
                    **dict(r),
                    "topic_tags": json.loads(r["topic_tags_json"] or "[]"),
                    "score_breakdown": json.loads(r["score_breakdown_json"] or "{}"),
                }
                for r in rows
            ]
        return {"total": len(items), "items": items}

    @app.post("/api/v1/radar/clip")
    def quick_clip_url(req: QuickClipRequest) -> dict[str, Any]:
        norm = normalize_url(req.url)
        if not norm:
            raise HTTPException(status_code=400, detail="Valid URL is required.")
        now = utc_now_iso()
        arxiv_id, ver = extract_arxiv_id(norm)
        canonical = f"arxiv:{arxiv_id}" if arxiv_id else f"clip:{norm}"
        raw = CollectedRawItem(
            source_slug="frontier-labs-rss",
            external_id=norm,
            canonical_key=canonical,
            item_type=req.item_type,
            title=req.title.strip(),
            url=norm,
            authors_or_org="User Quick Clip",
            published_at=now,
            updated_at=now,
            raw_summary=req.notes.strip() or req.title.strip(),
            version_tag=ver,
            arxiv_id=arxiv_id,
            publication_status="unverified",
            verification_badge="author_claim",
        )
        with _db() as conn:
            res = ingest_collected_items(conn, "frontier-labs-rss", [raw])
        return {"status": "clipped", **res}

    @app.patch("/api/v1/radar/{radar_id}/feedback")
    def update_radar_feedback(radar_id: int, req: RadarFeedbackRequest) -> dict[str, Any]:
        with _db() as conn:
            conn.execute(
                "UPDATE radar_items SET user_status = ?, user_rating = ? WHERE id = ?",
                (req.user_status, req.user_rating, radar_id),
            )
        return {"radar_id": radar_id, "user_status": req.user_status, "user_rating": req.user_rating}

    @app.get("/api/v1/papers/{radar_id}")
    def get_radar_or_paper_detail(radar_id: int) -> dict[str, Any]:
        with _db() as conn:
            r = conn.execute("SELECT * FROM radar_items WHERE id = ?", (radar_id,)).fetchone()
            if not r:
                raise HTTPException(status_code=404, detail="Radar item not found.")
            paper = conn.execute("SELECT * FROM papers WHERE radar_item_id = ?", (radar_id,)).fetchone()
            sources = [
                dict(s)
                for s in conn.execute(
                    """
                    SELECT si.*, src.name AS source_name, src.source_type
                    FROM source_items si
                    JOIN sources src ON src.id = si.source_id
                    WHERE si.radar_item_id = ?
                    """,
                    (radar_id,),
                ).fetchall()
            ]
            evidences = [
                dict(e)
                for e in conn.execute(
                    "SELECT * FROM evidences WHERE target_type = 'radar_item' AND target_id = ?",
                    (radar_id,),
                ).fetchall()
            ]
            topics = [
                dict(t)
                for t in conn.execute(
                    """
                    SELECT tt.slug, tt.name_ko, tt.domain_label, rit.relevance_weight
                    FROM radar_item_topics rit
                    JOIN tech_topics tt ON tt.id = rit.topic_id
                    WHERE rit.radar_item_id = ?
                    ORDER BY rit.relevance_weight DESC
                    """,
                    (radar_id,),
                ).fetchall()
            ]
        return {
            "item": {
                **dict(r),
                "topic_tags": json.loads(r["topic_tags_json"] or "[]"),
                "score_breakdown": json.loads(r["score_breakdown_json"] or "{}"),
            },
            "paper": dict(paper) if paper else None,
            "linked_sources": sources,
            "evidences": evidences,
            "related_study_topics": topics,
        }

    # ------------------------- Study Taxonomy & Curriculum -------------------------
    @app.get("/api/v1/topics")
    def list_topics(domain_code: str = "") -> dict[str, Any]:
        with _db() as conn:
            params: list[Any] = []
            where_sql = ""
            if domain_code:
                where_sql = "WHERE tt.domain_code = ?"
                params.append(domain_code)

            rows = conn.execute(
                f"""
                SELECT tt.*,
                       COALESCE(ss.current_state, 'unstarted') AS mastery_state,
                       COALESCE(ss.peak_state, 'unstarted') AS peak_state,
                       COALESCE(ss.sample_questions_count, 0) AS sample_questions_count,
                       ss.due_at,
                       (SELECT GROUP_CONCAT(sd.level) FROM study_documents sd WHERE sd.topic_id = tt.id) AS available_levels_csv,
                       (SELECT COUNT(*) FROM questions q WHERE q.topic_id = tt.id AND q.approval_status = 'approved') AS questions_count,
                       (SELECT COUNT(*) FROM radar_item_topics rit WHERE rit.topic_id = tt.id) AS linked_radar_count
                FROM tech_topics tt
                LEFT JOIN skill_states ss ON ss.topic_id = tt.id AND ss.user_id = 'owner'
                {where_sql}
                ORDER BY tt.seed_wave ASC, tt.is_flagship DESC, tt.id ASC
                """,
                params,
            ).fetchall()

            relations = [
                dict(rel)
                for rel in conn.execute(
                    """
                    SELECT tr.relation_type, tr.rationale_ko,
                           s.slug AS source_slug, s.name_ko AS source_name_ko,
                           t.slug AS target_slug, t.name_ko AS target_name_ko
                    FROM topic_relations tr
                    JOIN tech_topics s ON s.id = tr.source_topic_id
                    JOIN tech_topics t ON t.id = tr.target_topic_id
                    WHERE tr.governance_status = 'approved'
                    """
                ).fetchall()
            ]

            topics = []
            for r in rows:
                lv_csv = r["available_levels_csv"] or ""
                levels = sorted(int(x) for x in lv_csv.split(",") if x.strip().isdigit())
                topics.append(
                    {
                        **dict(r),
                        "aliases": json.loads(r["aliases_json"] or "[]"),
                        "mastery_state_ko": STATE_LABELS_KO.get(r["mastery_state"], r["mastery_state"]),
                        "available_levels": levels,
                    }
                )
        return {"topics": topics, "relations": relations}

    @app.get("/api/v1/study/{topic_slug}")
    def get_study_document(topic_slug: str, level: int = 3) -> dict[str, Any]:
        with _db() as conn:
            topic = conn.execute("SELECT * FROM tech_topics WHERE slug = ?", (topic_slug,)).fetchone()
            if not topic:
                raise HTTPException(status_code=404, detail=f"Topic '{topic_slug}' not found.")
            topic_id = int(topic["id"])

            avail_rows = conn.execute(
                "SELECT id, level, title, human_verified, visibility FROM study_documents WHERE topic_id = ? ORDER BY level ASC",
                (topic_id,),
            ).fetchall()
            available_levels = [int(r["level"]) for r in avail_rows]

            target_lv = level if level in available_levels else (available_levels[0] if available_levels else level)
            doc = conn.execute(
                """
                SELECT sd.*, dv.id AS version_id, dv.version_num, dv.body_markdown,
                       dv.spoken_script_ko, dv.gate_checks_json, dv.gates_passed, dv.generated_by, dv.created_at AS version_created_at
                FROM study_documents sd
                JOIN document_versions dv ON dv.id = sd.current_version_id
                WHERE sd.topic_id = ? AND sd.level = ?
                """,
                (topic_id, target_lv),
            ).fetchone()

            prereqs = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT tt.slug, tt.name_ko, tr.relation_type, tr.rationale_ko
                    FROM topic_relations tr
                    JOIN tech_topics tt ON tt.id = tr.source_topic_id
                    WHERE tr.target_topic_id = ?
                    """,
                    (topic_id,),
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
                    (topic_id,),
                ).fetchall()
            ]
            linked_radar = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT ri.id, ri.title, ri.primary_url, ri.item_type, ri.published_at,
                           ri.verification_badge, ri.importance_score
                    FROM radar_item_topics rit
                    JOIN radar_items ri ON ri.id = rit.radar_item_id
                    WHERE rit.topic_id = ?
                    ORDER BY ri.importance_score DESC LIMIT 8
                    """,
                    (topic_id,),
                ).fetchall()
            ]
            skill = conn.execute(
                "SELECT * FROM skill_states WHERE user_id = 'owner' AND topic_id = ?",
                (topic_id,),
            ).fetchone()

            if not doc:
                return {
                    "topic": dict(topic),
                    "available_levels": available_levels,
                    "document": None,
                    "evidences": [],
                    "versions": [],
                    "prerequisites": prereqs,
                    "downstream": downstream,
                    "linked_radar": linked_radar,
                    "skill_state": dict(skill) if skill else None,
                    "recommended_videos": get_recommended_videos(topic_slug, str(topic["name_ko"])),
                }

            evidences = [
                dict(e)
                for e in conn.execute(
                    "SELECT * FROM evidences WHERE target_type = 'document_version' AND target_id = ?",
                    (doc["version_id"],),
                ).fetchall()
            ]
            versions = [
                dict(v)
                for v in conn.execute(
                    """
                    SELECT id, version_num, change_type, change_reason, approval_status, gates_passed, created_at, approved_at
                    FROM document_versions
                    WHERE document_id = ?
                    ORDER BY version_num DESC
                    """,
                    (doc["id"],),
                ).fetchall()
            ]

        return {
            "topic": dict(topic),
            "available_levels": available_levels,
            "document": {
                **dict(doc),
                "gate_checks": json.loads(doc["gate_checks_json"] or "{}"),
            },
            "evidences": evidences,
            "versions": versions,
            "prerequisites": prereqs,
            "downstream": downstream,
            "linked_radar": linked_radar,
            "skill_state": (
                {**dict(skill), "current_state_ko": STATE_LABELS_KO.get(skill["current_state"], skill["current_state"])}
                if skill
                else None
            ),
            "recommended_videos": get_recommended_videos(topic_slug, str(topic["name_ko"])),
        }

    # ------------------------- Class B Diff Governance -------------------------
    @app.get("/api/v1/study/drafts/pending")
    def list_pending_drafts() -> dict[str, Any]:
        with _db() as conn:
            rows = conn.execute(
                """
                SELECT dv.id AS draft_version_id, dv.document_id, dv.version_num, dv.change_type,
                       dv.change_reason, dv.diff_unified, dv.gates_passed, dv.gate_checks_json, dv.created_at,
                       sd.level, sd.title, tt.slug AS topic_slug, tt.name_ko AS topic_name_ko
                FROM document_versions dv
                JOIN study_documents sd ON sd.id = dv.document_id
                JOIN tech_topics tt ON tt.id = sd.topic_id
                WHERE dv.approval_status = 'draft'
                ORDER BY dv.created_at DESC
                """
            ).fetchall()
            drafts = [{**dict(r), "gate_checks": json.loads(r["gate_checks_json"] or "{}")} for r in rows]
        return {"drafts": drafts}

    @app.post("/api/v1/study/drafts/propose-from-radar")
    def propose_from_radar(req: ProposeFromRadarRequest) -> dict[str, Any]:
        with _db() as conn:
            try:
                return create_living_knowledge_proposal_from_radar(conn, req.radar_item_id, req.document_id)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/v1/study/drafts/{draft_version_id}/approve")
    def approve_draft(draft_version_id: int) -> dict[str, Any]:
        with _db() as conn:
            try:
                return approve_class_b_draft(conn, draft_version_id)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/v1/study/documents/{document_id}/revert")
    def revert_doc(document_id: int) -> dict[str, Any]:
        with _db() as conn:
            try:
                return revert_study_document(conn, document_id)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

    # ------------------------- Insight, Briefing & Audio -------------------------
    @app.get("/api/v1/insights")
    def list_insights() -> dict[str, Any]:
        with _db() as conn:
            daily = generate_daily_briefing(conn, minutes=15)
            weekly = generate_weekly_digest(conn)
            rows = [
                dict(r)
                for r in conn.execute("SELECT * FROM insight_reports ORDER BY created_at DESC LIMIT 12").fetchall()
            ]
        return {"latest_daily": daily, "latest_weekly": weekly, "reports": rows}

    # ------------------------- A-2: Frontier Model Tracker -------------------------
    @app.get("/api/v1/frontier-models")
    def list_frontier_models() -> dict[str, Any]:
        with _db() as conn:
            return get_frontier_model_tracker(conn)

    # ------------------------- A-4: Tracked Researchers (ORCID / OpenAlex) -------------------------
    @app.get("/api/v1/authors")
    def get_tracked_authors_api() -> dict[str, Any]:
        with _db() as conn:
            authors = list_tracked_authors(conn)
        return {"total": len(authors), "authors": authors}

    @app.get("/api/v1/authors/search")
    def search_authors_api(q: str = Query(min_length=2, max_length=100)) -> dict[str, Any]:
        candidates = search_openalex_authors(q, limit=6)
        return {"query": q, "candidates": candidates}

    @app.post("/api/v1/authors")
    def add_author_api(req: TrackAuthorRequest) -> dict[str, Any]:
        with _db() as conn:
            try:
                author = add_tracked_author(
                    conn,
                    name=req.name,
                    openalex_author_id=req.openalex_author_id,
                    affiliation=req.affiliation,
                    orcid=req.orcid,
                    works_count=req.works_count,
                    cited_by_count=req.cited_by_count,
                    focus_tags=req.focus_tags,
                    notes_ko=req.notes_ko,
                )
                return {"status": "tracked", "author": author}
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/v1/authors/{author_id}")
    def delete_author_api(author_id: int) -> dict[str, Any]:
        with _db() as conn:
            removed = remove_tracked_author(conn, author_id)
        if not removed:
            raise HTTPException(status_code=404, detail="Tracked author not found.")
        return {"status": "removed", "author_id": author_id}

    @app.post("/api/v1/authors/{author_id}/sync")
    def sync_author_api(author_id: int) -> dict[str, Any]:
        try:
            return sync_tracked_author_papers(author_id=author_id, db_path=db_path)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    # ------------------------- A-5: Saved for Desk & Local $0 Audio Transcribe -------------------------
    @app.get("/api/v1/learning/desk-queue")
    def get_desk_queue_api() -> dict[str, Any]:
        with _db() as conn:
            items = list_desk_queue(conn)
        return {"total": len(items), "items": items}

    @app.post("/api/v1/learning/desk-queue")
    def post_desk_queue_api(req: SaveForDeskRequest) -> dict[str, Any]:
        with _db() as conn:
            try:
                item = save_for_desk(conn, topic_slug=req.topic_slug, level=req.level, note_ko=req.note_ko)
                return {"status": "saved", "item": item}
            except ValueError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/v1/learning/desk-queue/{task_id}/done")
    def complete_desk_queue_api(task_id: int) -> dict[str, Any]:
        with _db() as conn:
            ok = complete_desk_task(conn, task_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Desk task not found.")
        return {"status": "completed", "task_id": task_id}

    @app.post("/api/v1/audio/transcribe")
    async def transcribe_audio_api(file: UploadFile = File(...), language: str = "ko") -> dict[str, Any]:
        raw_bytes = await file.read()
        try:
            return transcribe_local_audio_bytes(raw_bytes, filename=file.filename or "recording.webm", language=language)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/v1/briefing")
    async def get_briefing(minutes: int = 15, tts: bool = False) -> dict[str, Any]:
        with _db() as conn:
            report = generate_daily_briefing(conn, minutes=minutes)
        if tts and report.get("spoken_script_ko"):
            audio = await synthesize_korean_audio(report["slug"], report["spoken_script_ko"])
            if audio.get("audio_url"):
                with _db() as conn:
                    conn.execute(
                        "UPDATE insight_reports SET audio_rel_path = ? WHERE id = ?",
                        (audio["audio_url"], report["id"]),
                    )
                report["audio_rel_path"] = audio["audio_url"]
            report["tts_meta"] = audio
        return report

    @app.get("/api/v1/audio/voices")
    def get_audio_voices() -> dict[str, Any]:
        return {"default_voice_id": DEFAULT_VOICE_ID, "voices": list_voice_presets()}

    @app.post("/api/v1/audio/synthesize")
    async def synthesize_custom_audio(req: SynthesizeAudioRequest) -> dict[str, Any]:
        return await synthesize_natural_korean_audio(
            audio_slug=req.slug,
            spoken_script_ko=req.text,
            voice_id=req.voice_id,
            speed=req.speed,
            force=req.force,
        )

    @app.post("/api/v1/audio/study/{topic_slug}")
    async def synthesize_study_audio(
        topic_slug: str,
        level: int = 1,
        voice_id: str = DEFAULT_VOICE_ID,
        speed: float = 1.0,
    ) -> dict[str, Any]:
        with _db() as conn:
            row = conn.execute(
                """
                SELECT sd.title, sd.level, dv.spoken_script_ko
                FROM study_documents sd
                JOIN tech_topics tt ON tt.id = sd.topic_id
                JOIN document_versions dv ON dv.id = sd.current_version_id
                WHERE tt.slug = ? AND sd.level = ?
                """,
                (topic_slug, level),
            ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail=f"Study audio script not found for {topic_slug} Lv.{level}")
        script = str(row["spoken_script_ko"] or "")
        result = await synthesize_natural_korean_audio(
            audio_slug=f"study-{topic_slug}-lv{level}",
            spoken_script_ko=script,
            voice_id=voice_id,
            speed=speed,
        )
        return {**result, "title": row["title"], "level": row["level"]}

    @app.get("/api/v1/audio/{filename}")
    def serve_audio_file(filename: str):
        safe_name = Path(filename).name
        file_path = get_settings().audio_cache_dir / safe_name
        if not file_path.is_file():
            raise HTTPException(status_code=404, detail="Audio file not found.")
        media_type = "audio/wav" if safe_name.lower().endswith(".wav") else "audio/mpeg"
        return FileResponse(path=str(file_path), media_type=media_type, filename=safe_name)

    # ------------------------- Commute Pack & Offline Sync -------------------------
    @app.get("/api/v1/commute/pack")
    async def get_commute_pack(minutes: int = 15, synthesize_audio: bool = True) -> dict[str, Any]:
        return await build_offline_commute_pack(
            db_path=db_path,
            minutes=minutes,
            synthesize_audio=synthesize_audio,
        )

    @app.post("/api/v1/learning/sync")
    def post_offline_sync(req: OfflineSyncRequest) -> dict[str, Any]:
        with _db() as conn:
            return sync_offline_commute_events(conn, req.events)

    # ------------------------- Assessment & Mastery -------------------------
    @app.get("/api/v1/learning/status")
    def get_learning_status_api() -> dict[str, Any]:
        with _db() as conn:
            refresh_overdue_skill_states(conn)
            rows = conn.execute(
                """
                SELECT tt.slug, tt.name_ko, tt.name_en, tt.domain_code, tt.domain_label,
                       tt.module_code, tt.seed_wave, tt.is_flagship,
                       ss.current_state, ss.peak_state, ss.sample_assessments_count,
                       ss.sample_questions_count, ss.last_score, ss.interval_step,
                       ss.due_at, ss.weak_Point_note, ss.last_studied_at, ss.last_assessed_at
                FROM tech_topics tt
                LEFT JOIN skill_states ss ON ss.topic_id = tt.id AND ss.user_id = 'owner'
                ORDER BY tt.seed_wave ASC, tt.is_flagship DESC, tt.id ASC
                """
            ).fetchall()
            reviews = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT rt.*, tt.slug AS topic_slug, tt.name_ko AS topic_name_ko
                    FROM review_tasks rt
                    JOIN tech_topics tt ON tt.id = rt.topic_id
                    WHERE rt.user_id = 'owner' AND rt.status = 'pending'
                    ORDER BY rt.due_at ASC
                    """
                ).fetchall()
            ]
            recent_assessments = [
                dict(a)
                for a in conn.execute(
                    """
                    SELECT a.*, tt.slug AS topic_slug, tt.name_ko AS topic_name_ko
                    FROM assessments a
                    JOIN tech_topics tt ON tt.id = a.topic_id
                    WHERE a.user_id = 'owner' AND a.status = 'completed'
                    ORDER BY a.completed_at DESC LIMIT 12
                    """
                ).fetchall()
            ]
        items = [
            {
                **dict(r),
                "current_state": r["current_state"] or "unstarted",
                "current_state_ko": STATE_LABELS_KO.get(r["current_state"] or "unstarted", "미학습"),
            }
            for r in rows
        ]
        return {"topics": items, "pending_reviews": reviews, "recent_assessments": recent_assessments}

    @app.post("/api/v1/learning/sessions")
    def create_learning_session_api(req: LearningSessionRequest) -> dict[str, Any]:
        with _db() as conn:
            try:
                return record_study_activity(
                    conn,
                    topic_slug=req.topic_slug,
                    mode=req.mode,
                    duration_minutes=req.duration_minutes,
                    summary_ko=req.summary_ko,
                    user_confirmed=req.user_confirmed,
                    client_event_id=req.client_event_id,
                )
            except (ValueError, PermissionError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/v1/assessments")
    def create_assessment_api(req: StartAssessmentRequest) -> dict[str, Any]:
        with _db() as conn:
            try:
                return start_assessment_session(
                    conn,
                    topic_slug=req.topic_slug,
                    target_level=req.target_level,
                    mode=req.mode,
                    max_questions=req.max_questions,
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/v1/assessments/{assessment_id}/answers")
    def submit_answers_api(assessment_id: int, req: SubmitAnswersRequest) -> dict[str, Any]:
        with _db() as conn:
            try:
                return submit_assessment_answers(
                    conn,
                    assessment_id=assessment_id,
                    answers=req.answers,
                    user_confirmed=req.user_confirmed,
                )
            except (ValueError, PermissionError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/v1/attempts/{attempt_id}/override")
    def override_attempt_api(attempt_id: int, req: OverrideAttemptRequest) -> dict[str, Any]:
        with _db() as conn:
            try:
                return override_attempt_score(conn, attempt_id, req.new_score, req.reason)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

    # ------------------------- Portfolio (Class C) -------------------------
    @app.post("/api/v1/portfolio/export-notion")
    def export_notion_api(req: PortfolioExportRequest) -> dict[str, Any]:
        with _db() as conn:
            try:
                return export_notion_markdown_bundle(conn, req.document_id, req.personal_commentary)
            except ValueError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/v1/portfolio/promote-public")
    def promote_public_api(req: PromotePublicRequest) -> dict[str, Any]:
        with _db() as conn:
            try:
                return promote_document_to_public_portfolio(
                    conn,
                    document_id=req.document_id,
                    personal_commentary=req.personal_commentary,
                    human_verified_confirmed=req.human_verified_confirmed,
                    reproduced_experiment=req.reproduced_experiment,
                )
            except PermissionError as exc:
                raise HTTPException(status_code=403, detail=str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/v1/portfolio/publish-notion")
    def publish_notion_api(req: PromotePublicRequest) -> dict[str, Any]:
        with _db() as conn:
            try:
                return publish_document_to_notion_api(
                    conn,
                    document_id=req.document_id,
                    personal_commentary=req.personal_commentary,
                    human_verified_confirmed=req.human_verified_confirmed,
                    reproduced_experiment=req.reproduced_experiment,
                )
            except PermissionError as exc:
                raise HTTPException(status_code=403, detail=str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/v1/portfolio/build-static-mirror")
    def build_static_mirror_api() -> dict[str, Any]:
        with _db() as conn:
            return build_static_mirror_snapshot(conn)

    # ------------------------- Coding Challenges (Sandboxed Lv.4) -------------------------
    @app.get("/api/v1/coding-challenges")
    def get_coding_challenges() -> dict[str, Any]:
        return {"challenges": list_coding_challenges()}

    @app.post("/api/v1/coding-challenges/{challenge_slug}/run")
    def run_coding_challenge_api(challenge_slug: str, req: RunCodingChallengeRequest) -> dict[str, Any]:
        with _db() as conn:
            try:
                return run_coding_challenge(
                    conn=conn,
                    challenge_slug=challenge_slug,
                    user_code=req.code,
                    promote_mastery=req.promote_mastery,
                )
            except ValueError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc

    # ------------------------- 24-Topic Prerequisite Graph (DAG) -------------------------
    @app.get("/api/v1/topics/graph")
    def get_topics_prerequisite_graph() -> dict[str, Any]:
        with _db() as conn:
            topics = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT tt.id, tt.slug, tt.name_ko, tt.domain_code, tt.domain_label,
                           tt.module_code, tt.seed_wave, tt.is_flagship,
                           COALESCE(ss.current_state, 'unstarted') AS mastery_state,
                           (SELECT COUNT(*) FROM study_documents sd WHERE sd.topic_id = tt.id) AS docs_count,
                           (SELECT COUNT(*) FROM questions q WHERE q.topic_id = tt.id AND q.approval_status = 'approved') AS questions_count
                    FROM tech_topics tt
                    LEFT JOIN skill_states ss ON ss.topic_id = tt.id AND ss.user_id = 'owner'
                    ORDER BY tt.seed_wave ASC, tt.id ASC
                    """
                ).fetchall()
            ]
            edges = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT s.slug AS source_slug, t.slug AS target_slug,
                           tr.relation_type, tr.rationale_ko
                    FROM topic_relations tr
                    JOIN tech_topics s ON s.id = tr.source_topic_id
                    JOIN tech_topics t ON t.id = tr.target_topic_id
                    WHERE tr.governance_status = 'approved'
                    ORDER BY tr.id ASC
                    """
                ).fetchall()
            ]

        lines = [
            "flowchart LR",
            "  classDef mastered fill:#065f46,stroke:#34d399,color:#ecfdf5,stroke-width:2px;",
            "  classDef progress fill:#1e3a8a,stroke:#60a5fa,color:#eff6ff,stroke-width:1.5px;",
            "  classDef review fill:#7c2d12,stroke:#fb923c,color:#fff7ed,stroke-width:2px;",
            "  classDef unstarted fill:#1e293b,stroke:#64748b,color:#e2e8f0,stroke-width:1px;",
        ]
        node_ids: dict[str, str] = {}
        for idx, t in enumerate(topics, start=1):
            nid = f"T{idx}"
            node_ids[t["slug"]] = nid
            short_title = t["name_ko"].split("(")[0].strip()[:22]
            safe_label = short_title.replace('"', "'")
            lines.append(f'  {nid}["{t["module_code"]}: {safe_label}"]')
            st = t["mastery_state"]
            if st in ("applicable", "research_ready"):
                lines.append(f"  class {nid} mastered")
            elif st == "review_needed":
                lines.append(f"  class {nid} review")
            elif st in ("studying", "concept_understood", "principle_explainable"):
                lines.append(f"  class {nid} progress")
            else:
                lines.append(f"  class {nid} unstarted")

        for e in edges:
            src = node_ids.get(e["source_slug"])
            dst = node_ids.get(e["target_slug"])
            if src and dst:
                arrow = "-->" if e["relation_type"] == "prerequisite" else "-.->"
                lines.append(f"  {src} {arrow} {dst}")

        return {
            "nodes": topics,
            "edges": edges,
            "mermaid": "\n".join(lines),
            "summary": {
                "total_topics": len(topics),
                "wave1_topics": sum(1 for t in topics if t["seed_wave"] == 1),
                "wave2_topics": sum(1 for t in topics if t["seed_wave"] == 2),
                "topics_with_docs": sum(1 for t in topics if t["docs_count"] > 0),
                "total_relations": len(edges),
            },
        }

    # ------------------------- Admin Jobs & Queue Import -------------------------
    @app.post("/api/v1/admin/jobs/catchup")
    async def trigger_catchup(force_all: bool = False) -> dict[str, Any]:
        return await run_windowed_catchup_collection(db_path=db_path, force_all=force_all)

    @app.post("/api/v1/admin/jobs/enrich")
    def trigger_tier2_enrich(include_collect: bool = True, enrich_limit: int = 12) -> dict[str, Any]:
        if include_collect:
            return run_tier2_collection_and_enrichment(
                db_path=db_path,
                limit_per_source=8,
                enrich_limit=enrich_limit,
            )
        return enrich_papers_via_openalex_and_s2(db_path=db_path, limit=enrich_limit)

    @app.post("/api/v1/admin/jobs/analyze-radar/{radar_id}")
    async def trigger_tier2_analysis(radar_id: int) -> dict[str, Any]:
        outcome = await analyze_radar_item_tier2(radar_id, db_path=db_path)
        return {
            "status": outcome.status,
            "provider_used": outcome.provider_used,
            "job_id": outcome.job_id,
            "queue_bundle_path": outcome.queue_bundle_path,
            "fallback_reason": outcome.fallback_reason,
        }

    @app.post("/api/v1/admin/jobs/drain-tier2")
    async def trigger_tier2_drain(max_items: int = 2) -> dict[str, Any]:
        return await drain_queued_radar_tier2(max_items=max_items, db_path=db_path)

    @app.post("/api/v1/admin/jobs/import")
    def import_bundle_api(req: ImportBundleRequest) -> dict[str, Any]:
        safe_name = Path(req.bundle_filename).name
        bundle_path = get_settings().task_queue_dir / safe_name
        if not bundle_path.is_file():
            raise HTTPException(status_code=404, detail=f"Bundle {safe_name} not found.")
        try:
            return import_workspace_queue_bundle(bundle_path, db_path=db_path)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/v1/admin/jobs")
    def list_jobs(limit: int = 30) -> dict[str, Any]:
        cfg = get_settings()
        with _db() as conn:
            rows = [dict(r) for r in conn.execute("SELECT * FROM jobs ORDER BY id DESC LIMIT ?", (limit,)).fetchall()]
        pending_files = [p.name for p in sorted(cfg.task_queue_dir.glob("*.json"))] if cfg.task_queue_dir.exists() else []
        return {"jobs": rows, "pending_workspace_bundles": pending_files}

    return app


app = create_app()
