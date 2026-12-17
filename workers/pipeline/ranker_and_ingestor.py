"""Tier 1 Deterministic RuleRanker, Entity-Linking Deduplicator & Windowed Catch-up Scheduler."""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx

from apps.api.config import Settings, get_settings
from apps.api.db import db_session, rebuild_fts_indexes, utc_now_iso
from workers.agents.analyst import drain_queued_radar_tier2
from workers.collectors.conferences import (
    collect_openalex_top_proceedings,
    collect_top_conferences_accepted,
)
from workers.collectors.models import CollectedRawItem, compute_content_hash, normalize_url
from workers.collectors.tier1 import (
    USER_AGENT,
    collect_arxiv,
    collect_frontier_lab_rss,
    collect_github_releases,
    collect_hackernews_ai,
    collect_huggingface_daily,
    collect_reddit_localllama,
)

NOVELTY_SIGNALS = (
    "latent attention",
    "mla",
    "gqa",
    "rope",
    "yarn",
    "grpo",
    "dapo",
    "rlvr",
    "verifiable reward",
    "dpo",
    "ppo",
    "lora",
    "dora",
    "distillation",
    "on-policy",
    "model merging",
    "mixture of experts",
    "moe",
    "mamba",
    "ssm",
    "speculative decoding",
    "multi-token prediction",
    "flashattention",
    "pagedattention",
    "radixattention",
    "prefix caching",
    "kv cache",
    "continuous batching",
    "disaggregated",
    "constrained decoding",
    "structured output",
    "graphrag",
    "colbert",
    "rerank",
    "agentic",
    "text-to-sql",
    "cypher",
    "model context protocol",
    "mcp",
    "codeact",
    "quantization",
    "fp8",
    "fp4",
    "spinquant",
    "awq",
    "triton",
    "cuda",
    "tensor core",
    "hbm",
    "roofline",
    "fsdp",
    "vllm",
    "sglang",
)

MARKETING_NOISE_PATTERNS = re.compile(
    r"\b(webinar|customer story|case study|partnership|hiring|announcing our series [a-d]|pricing update|gap between companies)\b",
    re.IGNORECASE,
)

QUANT_EVIDENCE_PATTERNS = re.compile(
    r"(\b\d+(\.\d+)?\s*(%|x|gb|tb|tflops|ms|tok/s|tokens/s)\b|\bablation\b|\bbenchmark\b|\bperplexity\b|\bthroughput\b|\blatency\b|\btheorem\b)",
    re.IGNORECASE,
)


@dataclass
class RankResult:
    rule_score: float
    reliability_score: float
    breakdown: dict[str, float]
    matched_topics: list[tuple[int, str, float]]  # (topic_id, slug, weight)
    summary_ko: str
    problem_solved: str
    core_mechanism: str
    experiment_conditions: str
    limitations: str


def split_sentences(text: str) -> list[str]:
    cleaned = re.sub(r"\s+", " ", text or "").strip()
    if not cleaned:
        return []
    parts = re.split(r"(?<=[.!?])\s+", cleaned)
    return [p.strip() for p in parts if len(p.strip()) >= 18]


class RuleRanker:
    """Zero-LLM weighted technical scorer aligned with concept-v0.2 Section 4.5."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        rows = conn.execute(
            "SELECT id, slug, name_ko, seed_wave, is_flagship, aliases_json, keywords_json FROM tech_topics"
        ).fetchall()
        self.topics: list[dict[str, Any]] = []
        for r in rows:
            terms = [
                t.lower()
                for t in (json.loads(r["aliases_json"] or "[]") + json.loads(r["keywords_json"] or "[]"))
                if len(t.strip()) >= 2
            ]
            self.topics.append(
                {
                    "id": int(r["id"]),
                    "slug": r["slug"],
                    "name_ko": r["name_ko"],
                    "seed_wave": int(r["seed_wave"]),
                    "is_flagship": int(r["is_flagship"]),
                    "terms": terms,
                }
            )

    def evaluate(self, item: CollectedRawItem) -> RankResult:
        title_l = item.title.lower()
        body_l = (item.raw_summary or "").lower()
        combined = f"{title_l} {body_l}"

        # 1. User Study Taxonomy Relevance (30%)
        matched: list[tuple[int, str, float]] = []
        for t in self.topics:
            hits = 0.0
            for term in t["terms"]:
                if term in title_l:
                    hits += 2.2
                elif term in body_l:
                    hits += 1.0
            if hits > 0:
                wave_boost = 1.25 if t["is_flagship"] else (1.15 if t["seed_wave"] == 1 else 1.0)
                matched.append((t["id"], t["slug"], round(min(hits * wave_boost, 10.0), 2)))

        matched.sort(key=lambda x: x[2], reverse=True)
        top_matches = matched[:4]
        relevance_raw = sum(w for _, _, w in top_matches[:3])
        relevance_pts = min(30.0, relevance_raw * 3.2)

        # 2. Technical Novelty & Mechanism Signal (25%)
        novelty_hits = sum(1 for sig in NOVELTY_SIGNALS if sig in combined)
        novelty_pts = min(25.0, novelty_hits * 4.2)
        if MARKETING_NOISE_PATTERNS.search(combined):
            novelty_pts = max(0.0, novelty_pts - 14.0)

        # 3. Evidence & Quantitative Rigor (20%)
        quant_matches = len(QUANT_EVIDENCE_PATTERNS.findall(combined))
        evidence_pts = min(14.0, quant_matches * 2.8)
        if item.verification_badge == "verified_fact":
            evidence_pts += 6.0
        elif item.publication_status in ("accepted", "published", "official_release"):
            evidence_pts += 5.0
        elif item.publication_status == "preprint":
            evidence_pts += 3.0
        evidence_pts = min(20.0, evidence_pts)

        # 4. Venue / Lab / Core OSS Authority (15%)
        if item.publication_status in ("accepted", "published"):
            authority_pts = 15.0
        elif item.item_type == "release":
            authority_pts = 13.5
        elif item.item_type == "tech_report":
            authority_pts = 12.0
        elif item.publication_status == "preprint":
            authority_pts = 9.0
        else:
            authority_pts = 5.0

        # 5. Reproducibility: Code & Weights/PDF Availability (10%)
        repro_pts = 0.0
        if item.code_url:
            repro_pts += 6.0
        if item.model_url or item.pdf_url:
            repro_pts += 4.0
        repro_pts = min(10.0, repro_pts)

        total_score = round(relevance_pts + novelty_pts + evidence_pts + authority_pts + repro_pts, 1)

        # Separate Evidence Reliability Score (0..100, decoupled from community popularity!)
        base_rel = {
            "verified_fact": 90.0,
            "author_claim": 68.0 if item.publication_status == "preprint" else 78.0,
            "community_report": 48.0,
            "ai_interpretation": 55.0,
        }.get(item.verification_badge, 55.0)
        if item.code_url:
            base_rel += 6.0
        if quant_matches >= 2:
            base_rel += 4.0
        reliability_score = round(min(98.0, base_rel), 1)

        # Deterministic structured digest (0 LLM fallback ready immediately)
        sents = split_sentences(item.raw_summary)
        problem = sents[0] if sents else item.title
        mechanism = sents[1] if len(sents) >= 2 else (sents[0] if sents else "원문 상세 참조")
        exp_sents = [s for s in sents if QUANT_EVIDENCE_PATTERNS.search(s)]
        experiments = exp_sents[0] if exp_sents else "세부 벤치마크·실험 설정은 원문 Section/Table 확인 필요"
        topic_label = ", ".join(slug for _, slug, _ in top_matches[:2]) or "일반 AI/LLM"
        badge_ko = (
            f"{item.venue} 공식 채택"
            if item.publication_status in ("accepted", "published") and item.venue and item.venue.lower() != "arxiv"
            else {
                "verified_fact": "공식 릴리스/검증 사실",
                "author_claim": "저자 주장(독립 재현 전)",
                "community_report": "커뮤니티 보고/토론",
            }.get(item.verification_badge, "미검증")
        )
        summary_ko = (
            f"[{badge_ko} · 관련 영역: {topic_label}] {problem[:220]}"
            + (f" 핵심 접근: {mechanism[:220]}" if len(sents) >= 2 else "")
        )
        limitations = (
            "Preprint 또는 저자 발표 기준이므로 베이스라인 실험 조건 및 독립 재현 여부를 교차 확인해야 함."
            if item.publication_status in ("preprint", "unverified", "community")
            else "공식 릴리스 노트의 API 호환성 및 하드웨어 의존성 확인 필요."
        )

        return RankResult(
            rule_score=total_score,
            reliability_score=reliability_score,
            breakdown={
                "topic_relevance": round(relevance_pts, 1),
                "technical_novelty": round(novelty_pts, 1),
                "evidence_reliability": round(evidence_pts, 1),
                "venue_authority": round(authority_pts, 1),
                "reproducibility": round(repro_pts, 1),
            },
            matched_topics=top_matches,
            summary_ko=summary_ko,
            problem_solved=problem[:500],
            core_mechanism=mechanism[:500],
            experiment_conditions=experiments[:500],
            limitations=limitations,
        )


def ingest_collected_items(
    conn: sqlite3.Connection,
    source_slug: str,
    items: list[CollectedRawItem],
    settings: Settings | None = None,
) -> dict[str, int]:
    cfg = settings or get_settings()
    src_row = conn.execute("SELECT id FROM sources WHERE slug = ?", (source_slug,)).fetchone()
    if not src_row:
        raise ValueError(f"Unknown source slug: {source_slug}")
    source_id = int(src_row["id"])
    ranker = RuleRanker(conn)
    collected_at = utc_now_iso()

    inserted_radar = 0
    merged_entities = 0
    queued_for_llm = 0

    for item in items:
        norm_url = normalize_url(item.url)
        c_hash = compute_content_hash(item.title, item.raw_summary)

        # Skip exact duplicate (source_id, external_id, version_tag)
        dup_src = conn.execute(
            "SELECT id FROM source_items WHERE source_id = ? AND external_id = ? AND version_tag = ?",
            (source_id, item.external_id, item.version_tag),
        ).fetchone()
        if dup_src:
            continue

        rank = ranker.evaluate(item)
        tag_slugs = [slug for _, slug, _ in rank.matched_topics]

        # Entity-linking deduplication by canonical_key or identical content_hash
        existing = conn.execute(
            "SELECT id, code_url, model_url, popularity_signal, rule_score, published_at FROM radar_items WHERE canonical_key = ?",
            (item.canonical_key,),
        ).fetchone()

        if existing:
            radar_id = int(existing["id"])
            merged_entities += 1
            best_code = existing["code_url"] or item.code_url
            best_model = existing["model_url"] or item.model_url
            best_pop = max(float(existing["popularity_signal"] or 0.0), float(item.popularity_signal or 0.0))
            earliest_pub = min(existing["published_at"], item.published_at)
            boosted_score = min(100.0, max(float(existing["rule_score"]), rank.rule_score) + 2.0)
            conn.execute(
                """
                UPDATE radar_items
                SET code_url = ?, model_url = ?, popularity_signal = ?,
                    rule_score = ?, importance_score = ?, published_at = ?, updated_at = ?
                WHERE id = ?
                """,
                (best_code, best_model, best_pop, boosted_score, boosted_score, earliest_pub, item.updated_at, radar_id),
            )
        else:
            analysis_state = "queued" if rank.rule_score >= cfg.rule_score_threshold else "rule_only"
            cur = conn.execute(
                """
                INSERT INTO radar_items (
                    canonical_key, item_type, title, primary_url, authors_or_org,
                    published_at, updated_at, collected_at, publication_status, verification_badge,
                    rule_score, importance_score, reliability_score, popularity_signal,
                    score_breakdown_json, summary_ko, problem_solved, core_mechanism,
                    experiment_conditions, limitations, code_url, model_url,
                    topic_tags_json, analysis_state
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    item.canonical_key,
                    item.item_type,
                    item.title,
                    norm_url,
                    item.authors_or_org,
                    item.published_at,
                    item.updated_at,
                    collected_at,
                    item.publication_status,
                    item.verification_badge,
                    rank.rule_score,
                    rank.rule_score,
                    rank.reliability_score,
                    item.popularity_signal,
                    json.dumps(rank.breakdown, ensure_ascii=False),
                    rank.summary_ko,
                    rank.problem_solved,
                    rank.core_mechanism,
                    rank.experiment_conditions,
                    rank.limitations,
                    item.code_url,
                    item.model_url,
                    json.dumps(tag_slugs, ensure_ascii=False),
                    analysis_state,
                ),
            )
            radar_id = int(cur.lastrowid)
            inserted_radar += 1
            if analysis_state == "queued":
                queued_for_llm += 1

            # Record primary Evidence row
            conn.execute(
                """
                INSERT INTO evidences (
                    target_type, target_id, evidence_label, claim_text,
                    source_url, source_locator, experiment_setup, verification_status, created_at
                ) VALUES ('radar_item', ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    radar_id,
                    item.verification_badge,
                    rank.problem_solved[:350],
                    norm_url,
                    "Abstract / Release Notes",
                    rank.experiment_conditions[:300],
                    "verified" if item.verification_badge == "verified_fact" else "unverified_claim",
                    collected_at,
                ),
            )

            if item.item_type == "paper" or item.arxiv_id:
                pub_year = int(item.published_at[:4]) if item.published_at[:4].isdigit() else 2026
                conn.execute(
                    """
                    INSERT OR IGNORE INTO papers (
                        radar_item_id, arxiv_id, arxiv_version, doi, title,
                        authors_json, venue, year, publication_status, abstract, pdf_url, code_url
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        radar_id,
                        item.arxiv_id or None,
                        item.version_tag,
                        item.doi or None,
                        item.title,
                        json.dumps(item.authors_list, ensure_ascii=False),
                        item.venue,
                        pub_year,
                        item.publication_status,
                        item.raw_summary,
                        item.pdf_url,
                        item.code_url,
                    ),
                )

        # Always record source_item provenance
        conn.execute(
            """
            INSERT INTO source_items (
                source_id, radar_item_id, external_id, normalized_url, title,
                raw_summary, content_hash, published_at, updated_at, collected_at,
                version_tag, raw_metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                source_id,
                radar_id,
                item.external_id,
                norm_url,
                item.title,
                item.raw_summary,
                c_hash,
                item.published_at,
                item.updated_at,
                collected_at,
                item.version_tag,
                json.dumps(item.metadata, ensure_ascii=False),
            ),
        )

        # Class A Governance: Auto-link to matched Study TechTopics
        for topic_id, _, weight in rank.matched_topics:
            conn.execute(
                """
                INSERT INTO radar_item_topics (radar_item_id, topic_id, relevance_weight, link_origin)
                VALUES (?, ?, ?, 'rule_auto')
                ON CONFLICT(radar_item_id, topic_id) DO UPDATE SET
                    relevance_weight = MAX(radar_item_topics.relevance_weight, excluded.relevance_weight)
                """,
                (radar_id, topic_id, weight),
            )

    conn.execute(
        """
        UPDATE sources
        SET last_attempt_at = ?, last_success_at = ?, consecutive_failures = 0
        WHERE id = ?
        """,
        (collected_at, collected_at, source_id),
    )
    rebuild_fts_indexes(conn)
    return {
        "inserted_radar": inserted_radar,
        "merged_entities": merged_entities,
        "queued_for_llm": queued_for_llm,
    }


async def run_windowed_catchup_collection(
    db_path: Path | None = None,
    force_all: bool = False,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """ADR-0001 Windowed Catch-up Collector: backfills missed downtime up to 7 days with 0 LLM cost."""
    cfg = settings or get_settings()
    now_dt = datetime.now(UTC)
    now_iso = now_dt.replace(microsecond=0).isoformat()
    max_lookback_iso = (now_dt - timedelta(days=cfg.catchup_max_lookback_days)).replace(microsecond=0).isoformat()

    with db_session(db_path) as conn:
        sources = [dict(r) for r in conn.execute("SELECT * FROM sources WHERE enabled = 1").fetchall()]

    summary: dict[str, Any] = {"ran_at": now_iso, "sources": {}}
    headers = {"User-Agent": USER_AGENT}

    async with httpx.AsyncClient(timeout=25.0, follow_redirects=True, headers=headers) as client:
        for src in sources:
            slug = src["slug"]
            last_ok = src["last_success_at"]
            if not force_all and last_ok:
                try:
                    last_dt = datetime.fromisoformat(last_ok)
                    elapsed_min = (now_dt - last_dt).total_seconds() / 60.0
                    if elapsed_min < float(src["cadence_minutes"]):
                        summary["sources"][slug] = {"status": "skipped_fresh", "last_success_at": last_ok}
                        continue
                except ValueError:
                    pass

            since_iso = max(last_ok, max_lookback_iso) if last_ok else max_lookback_iso
            try:
                if src["source_type"] == "arxiv":
                    raw_items = await collect_arxiv(client, since_iso=since_iso, settings=cfg)
                elif src["source_type"] == "huggingface":
                    raw_items = await collect_huggingface_daily(client, since_iso=since_iso)
                elif src["source_type"] == "github":
                    raw_items = await collect_github_releases(client, since_iso=since_iso, settings=cfg)
                elif src["source_type"] == "lab_rss":
                    raw_items = await collect_frontier_lab_rss(client, since_iso=since_iso)
                elif src["source_type"] == "hn":
                    raw_items = await collect_hackernews_ai(client, since_iso=since_iso)
                elif src["source_type"] == "reddit":
                    raw_items = await collect_reddit_localllama(client, since_iso=since_iso)
                elif src["source_type"] == "conference_accepted":
                    raw_items = await collect_top_conferences_accepted(client, max_per_conference=8)
                elif src["source_type"] == "openalex_conferences":
                    raw_items = await collect_openalex_top_proceedings(client, max_per_venue=6)
                else:
                    raw_items = []

                with db_session(db_path) as conn:
                    counts = ingest_collected_items(conn, slug, raw_items, settings=cfg)
                    conn.execute(
                        """
                        INSERT INTO jobs (job_type, provider_name, status, payload_json, result_json, consumes_llm_budget, created_at, started_at, finished_at)
                        VALUES ('collect', 'deterministic', 'succeeded', ?, ?, 0, ?, ?, ?)
                        """,
                        (
                            json.dumps({"source": slug, "since_iso": since_iso}, ensure_ascii=False),
                            json.dumps(counts, ensure_ascii=False),
                            now_iso,
                            now_iso,
                            utc_now_iso(),
                        ),
                    )
                summary["sources"][slug] = {"status": "succeeded", "fetched": len(raw_items), **counts}
            except Exception as exc:
                with db_session(db_path) as conn:
                    conn.execute(
                        """
                        UPDATE sources
                        SET last_attempt_at = ?, consecutive_failures = consecutive_failures + 1
                        WHERE slug = ?
                        """,
                        (utc_now_iso(), slug),
                    )
                    conn.execute(
                        """
                        INSERT INTO jobs (job_type, provider_name, status, payload_json, error_code, error_message, consumes_llm_budget, created_at, started_at, finished_at)
                        VALUES ('collect', 'deterministic', 'failed', ?, 'COLLECT_ERR', ?, 0, ?, ?, ?)
                        """,
                        (
                            json.dumps({"source": slug}, ensure_ascii=False),
                            str(exc)[:400],
                            now_iso,
                            now_iso,
                            utc_now_iso(),
                        ),
                    )
                summary["sources"][slug] = {"status": "failed", "error": str(exc)[:200]}

    summary["tier2_auto_analysis"] = await drain_queued_radar_tier2(
        max_items=2,
        db_path=db_path,
        settings=cfg,
    )
    return summary
