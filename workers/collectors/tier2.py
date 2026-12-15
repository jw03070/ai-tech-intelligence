"""Tier 2 Official Conference Collectors (OpenReview API v2, DBLP) & Citation/Venue Enricher (OpenAlex + Semantic Scholar).

Zero-cost ($0) deterministic enrichment aligned with AGENTS.md Hard Invariants & concept-v0.2.
"""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx

from apps.api.db import db_session, rebuild_fts_indexes, utc_now_iso
from workers.collectors.models import (
    CollectedRawItem,
    extract_arxiv_id,
    extract_github_url,
    normalize_url,
    parse_any_datetime,
)
from workers.collectors.tier1 import USER_AGENT
from workers.pipeline.ranker_and_ingestor import ingest_collected_items

OPENREVIEW_API_V2 = "https://api2.openreview.net/notes"
DBLP_SEARCH_API = "https://dblp.org/search/publ/api"
OPENALEX_WORKS_API = "https://api.openalex.org/works"
SEMANTIC_SCHOLAR_API = "https://api.semanticscholar.org/graph/v1/paper"

PEER_REVIEWED_VENUE_RE = re.compile(
    r"\b(ICLR|NeurIPS|ICML|ACL|EMNLP|NAACL|COLM|CVPR|ECCV|ICCV|AAAI|MLSys|OSDI|SOSP|ISCA|MICRO|HPCA|ASPLOS|Nature|Science|JMLR|TMLR)\b",
    re.IGNORECASE,
)

DEFAULT_OPENREVIEW_INVITATIONS = (
    "ICLR.cc/2025/Conference/-/Submission",
    "NeurIPS.cc/2024/Conference/-/Submission",
)


def _extract_or_field(content: dict[str, Any], key: str, default: Any = "") -> Any:
    val = content.get(key)
    if isinstance(val, dict) and "value" in val:
        return val["value"]
    return val if val is not None else default


def parse_openreview_notes(payload: dict[str, Any], default_venue: str = "OpenReview") -> list[CollectedRawItem]:
    """Deterministically parse OpenReview API v2 JSON response into normalized items."""
    notes = payload.get("notes") or []
    items: list[CollectedRawItem] = []
    for note in notes:
        note_id = str(note.get("id") or note.get("forum") or "").strip()
        content = note.get("content") or {}
        title = str(_extract_or_field(content, "title", "")).strip()
        abstract = str(_extract_or_field(content, "abstract", "")).strip()
        if not note_id or not title:
            continue

        authors_raw = _extract_or_field(content, "authors", [])
        authors = [str(a).strip() for a in authors_raw] if isinstance(authors_raw, list) else []
        venue = str(_extract_or_field(content, "venue", "") or default_venue).strip()
        pdf_rel = str(_extract_or_field(content, "pdf", "")).strip()
        pdf_url = f"https://openreview.net{pdf_rel}" if pdf_rel.startswith("/") else pdf_rel
        forum_url = f"https://openreview.net/forum?id={note_id}"

        cdate = note.get("pdate") or note.get("cdate") or note.get("tcdate")
        mdate = note.get("tmdate") or note.get("mdate") or cdate
        published_at = parse_any_datetime((cdate / 1000.0) if isinstance(cdate, (int, float)) and cdate > 1e11 else cdate)
        updated_at = parse_any_datetime((mdate / 1000.0) if isinstance(mdate, (int, float)) and mdate > 1e11 else mdate)

        venue_lower = venue.lower()
        is_accepted = any(tok in venue_lower for tok in ("oral", "spotlight", "poster", "accepted", "published")) or (
            bool(PEER_REVIEWED_VENUE_RE.search(venue)) and "submitted" not in venue_lower and "rejected" not in venue_lower and "withdrawn" not in venue_lower
        )
        pub_status = "accepted" if is_accepted else "preprint"
        badge = "verified_fact" if is_accepted else "author_claim"

        code_url = extract_github_url(abstract)
        arxiv_id, ver = extract_arxiv_id(abstract)
        canonical_key = f"arxiv:{arxiv_id}" if arxiv_id else f"openreview:{note_id}"

        items.append(
            CollectedRawItem(
                source_slug="openreview_official",
                external_id=note_id,
                canonical_key=canonical_key,
                item_type="paper",
                title=title,
                url=forum_url,
                authors_or_org=", ".join(authors[:4]) or venue,
                published_at=published_at,
                updated_at=updated_at,
                raw_summary=abstract[:2000],
                version_tag=ver if arxiv_id else "v1",
                arxiv_id=arxiv_id,
                venue=venue,
                pdf_url=pdf_url,
                code_url=code_url,
                publication_status=pub_status,
                verification_badge=badge,
                popularity_signal=45.0 if is_accepted else 15.0,
                authors_list=authors,
                metadata={"openreview_id": note_id, "venue": venue},
            )
        )
    return items


def collect_openreview_recent(
    client: httpx.Client,
    invitations: tuple[str, ...] = DEFAULT_OPENREVIEW_INVITATIONS,
    limit_per_venue: int = 10,
) -> list[CollectedRawItem]:
    """Fetch official OpenReview API v2 notes without scraping or auth."""
    collected: list[CollectedRawItem] = []
    for inv in invitations:
        venue_hint = inv.split("/")[0].replace(".cc", "")
        try:
            resp = client.get(
                OPENREVIEW_API_V2,
                params={"invitation": inv, "limit": limit_per_venue, "sort": "tmdate:desc"},
                headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
                timeout=15.0,
            )
            if resp.status_code != 200:
                continue
            collected.extend(parse_openreview_notes(resp.json(), default_venue=venue_hint))
        except Exception:
            continue
    return collected


def parse_dblp_hits(payload: dict[str, Any]) -> list[CollectedRawItem]:
    """Deterministically parse official DBLP Search API JSON response."""
    hits = ((payload.get("result") or {}).get("hits") or {}).get("hit") or []
    items: list[CollectedRawItem] = []
    for hit in hits:
        info = hit.get("info") or {}
        title = str(info.get("title") or "").strip().rstrip(".")
        key = str(info.get("key") or hit.get("@id") or "").strip()
        if not title or not key:
            continue
        venue = str(info.get("venue") or "").strip()
        year_str = str(info.get("year") or "2025").strip()
        doi = str(info.get("doi") or "").strip()
        ee = info.get("ee")
        url = str(ee[0] if isinstance(ee, list) and ee else (ee or info.get("url") or "")).strip()
        authors_block = (info.get("authors") or {}).get("author") or []
        if isinstance(authors_block, dict):
            authors_block = [authors_block]
        authors = [str(a.get("text") if isinstance(a, dict) else a).strip() for a in authors_block]

        is_peer_reviewed = bool(PEER_REVIEWED_VENUE_RE.search(venue)) and venue.upper() != "CORR"
        arxiv_id, ver = extract_arxiv_id(url)
        canonical_key = (
            f"arxiv:{arxiv_id}"
            if arxiv_id
            else (f"doi:{doi.lower()}" if doi else f"dblp:{key}")
        )
        pub_iso = f"{year_str}-01-01T00:00:00+00:00" if year_str.isdigit() else utc_now_iso()

        items.append(
            CollectedRawItem(
                source_slug="dblp_official",
                external_id=key,
                canonical_key=canonical_key,
                item_type="paper",
                title=title,
                url=normalize_url(url) or f"https://dblp.org/rec/{key}.html",
                authors_or_org=", ".join(authors[:4]) or venue,
                published_at=pub_iso,
                updated_at=pub_iso,
                raw_summary=f"DBLP indexed publication in {venue} ({year_str}).",
                version_tag=ver if arxiv_id else "v1",
                arxiv_id=arxiv_id,
                doi=doi,
                venue=venue,
                publication_status="published" if is_peer_reviewed else "preprint",
                verification_badge="verified_fact" if is_peer_reviewed else "author_claim",
                popularity_signal=40.0 if is_peer_reviewed else 12.0,
                authors_list=authors,
                metadata={"dblp_key": key, "venue": venue, "year": year_str},
            )
        )
    return items


def collect_dblp_venue_papers(
    client: httpx.Client,
    query: str = "large language model attention quantization",
    limit: int = 12,
) -> list[CollectedRawItem]:
    """Query DBLP official publication API (no API key required)."""
    try:
        resp = client.get(
            DBLP_SEARCH_API,
            params={"q": query, "format": "json", "h": limit},
            headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
            timeout=15.0,
        )
        if resp.status_code != 200:
            return []
        return parse_dblp_hits(resp.json())
    except Exception:
        return []


def parse_openalex_work(work: dict[str, Any]) -> dict[str, Any]:
    """Extract citation count, DOI, and peer-reviewed venue from an OpenAlex Work payload."""
    citations = int(work.get("cited_by_count") or 0)
    doi_raw = str(work.get("doi") or "").strip()
    doi = doi_raw.replace("https://doi.org/", "").replace("http://doi.org/", "").strip()

    venue = ""
    primary_loc = work.get("primary_location") or {}
    source = primary_loc.get("source") or {}
    venue_candidate = str(source.get("display_name") or "").strip()
    if venue_candidate and "arxiv" not in venue_candidate.lower():
        venue = venue_candidate
    if not venue:
        for loc in work.get("locations") or []:
            src = (loc or {}).get("source") or {}
            cand = str(src.get("display_name") or "").strip()
            if cand and "arxiv" not in cand.lower():
                venue = cand
                break

    is_peer_reviewed = bool(venue and (PEER_REVIEWED_VENUE_RE.search(venue) or (source.get("type") in ("journal", "conference"))))
    return {
        "citation_count": citations,
        "doi": doi,
        "venue": venue,
        "is_peer_reviewed": is_peer_reviewed,
        "year": work.get("publication_year"),
    }


def _lookup_openalex(client: httpx.Client, arxiv_id: str, title: str) -> dict[str, Any] | None:
    headers = {"User-Agent": f"{USER_AGENT} (mailto:local-atlas@example.invalid)", "Accept": "application/json"}
    if arxiv_id:
        clean_id = arxiv_id.split("v")[0]
        url = f"{OPENALEX_WORKS_API}/https://doi.org/10.48550/arXiv.{clean_id}"
        try:
            resp = client.get(url, headers=headers, timeout=10.0)
            if resp.status_code == 200:
                return parse_openalex_work(resp.json())
        except Exception:
            pass
    if title:
        try:
            resp = client.get(
                OPENALEX_WORKS_API,
                params={"search": title[:160], "per-page": 1},
                headers=headers,
                timeout=10.0,
            )
            if resp.status_code == 200:
                results = (resp.json() or {}).get("results") or []
                if results:
                    return parse_openalex_work(results[0])
        except Exception:
            pass
    return None


def _lookup_semantic_scholar(client: httpx.Client, arxiv_id: str) -> dict[str, Any] | None:
    if not arxiv_id:
        return None
    clean_id = arxiv_id.split("v")[0]
    url = f"{SEMANTIC_SCHOLAR_API}/ARXIV:{quote(clean_id)}"
    try:
        resp = client.get(
            url,
            params={"fields": "citationCount,venue,publicationVenue,externalIds,year"},
            headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
            timeout=10.0,
        )
        if resp.status_code != 200:
            return None
        data = resp.json()
        venue = str(data.get("venue") or (data.get("publicationVenue") or {}).get("name") or "").strip()
        if "arxiv" in venue.lower():
            venue = ""
        doi = str((data.get("externalIds") or {}).get("DOI") or "").strip()
        is_peer = bool(venue and PEER_REVIEWED_VENUE_RE.search(venue))
        return {
            "citation_count": int(data.get("citationCount") or 0),
            "doi": doi,
            "venue": venue,
            "is_peer_reviewed": is_peer,
            "year": data.get("year"),
        }
    except Exception:
        return None


def parse_openalex_works_list(payload: dict[str, Any]) -> list[CollectedRawItem]:
    """Deterministically parse OpenAlex Works search response into normalized items."""
    items: list[CollectedRawItem] = []
    for work in payload.get("results") or []:
        work_id = str(work.get("id") or "").strip().rsplit("/", 1)[-1]
        title = str(work.get("title") or work.get("display_name") or "").strip()
        if not work_id or not title:
            continue
        meta = parse_openalex_work(work)
        authors = [
            str(((a or {}).get("author") or {}).get("display_name") or "").strip()
            for a in (work.get("authorships") or [])[:5]
        ]
        authors = [a for a in authors if a]
        pub_date = str(work.get("publication_date") or f"{work.get('publication_year') or 2025}-01-01")
        pub_iso = f"{pub_date}T00:00:00+00:00" if len(pub_date) == 10 else utc_now_iso()
        landing = str(((work.get("primary_location") or {}).get("landing_page_url")) or work.get("id") or "")
        arxiv_id, ver = extract_arxiv_id(landing)
        if not arxiv_id and meta["doi"].lower().startswith("10.48550/arxiv."):
            arxiv_id = meta["doi"].split("arXiv.", 1)[-1] if "arXiv." in meta["doi"] else meta["doi"].split("arxiv.", 1)[-1]
        canonical_key = (
            f"arxiv:{arxiv_id}"
            if arxiv_id
            else (f"doi:{meta['doi'].lower()}" if meta["doi"] else f"openalex:{work_id}")
        )
        is_peer = bool(meta["is_peer_reviewed"])
        venue = meta["venue"] or ("arXiv" if arxiv_id else "OpenAlex")
        items.append(
            CollectedRawItem(
                source_slug="openalex_official",
                external_id=work_id,
                canonical_key=canonical_key,
                item_type="paper",
                title=title,
                url=normalize_url(landing) or f"https://openalex.org/{work_id}",
                authors_or_org=", ".join(authors[:4]) or venue,
                published_at=pub_iso,
                updated_at=pub_iso,
                raw_summary=(
                    f"OpenAlex indexed paper in {venue} ({work.get('publication_year') or 2025}), "
                    f"cited_by_count={meta['citation_count']}."
                ),
                version_tag=ver if arxiv_id else "v1",
                arxiv_id=arxiv_id,
                doi=meta["doi"],
                venue=venue,
                publication_status="published" if is_peer else "preprint",
                verification_badge="verified_fact" if is_peer else "author_claim",
                popularity_signal=min(100.0, float(meta["citation_count"]) / 20.0 + (35.0 if is_peer else 10.0)),
                authors_list=authors,
                metadata={"openalex_id": work_id, "citation_count": meta["citation_count"], "venue": venue},
            )
        )
    return items


def collect_openalex_conference_papers(
    client: httpx.Client,
    query: str = "large language model attention reasoning quantization",
    limit: int = 10,
) -> list[CollectedRawItem]:
    """Query official OpenAlex Works API (open, free, zero-challenge)."""
    try:
        resp = client.get(
            OPENALEX_WORKS_API,
            params={
                "search": query,
                "filter": "from_publication_date:2025-01-01,type:article|preprint",
                "sort": "cited_by_count:desc",
                "per-page": limit,
            },
            headers={"User-Agent": f"{USER_AGENT} (mailto:local-atlas@example.invalid)", "Accept": "application/json"},
            timeout=15.0,
        )
        if resp.status_code != 200:
            return []
        return parse_openalex_works_list(resp.json())
    except Exception:
        return []


def ensure_tier2_sources(conn: sqlite3.Connection) -> None:
    """Idempotently register official Tier 2 conference sources in `sources` table."""
    now = utc_now_iso()
    tier2_defs = (
        ("openalex_official", "OpenAlex Official Works & Citations API", "enricher", 2, "https://api.openalex.org/works", 720),
        ("openreview_official", "OpenReview Official API v2 (ICLR/NeurIPS)", "enricher", 2, "https://api2.openreview.net/notes", 720),
        ("dblp_official", "DBLP Official Publication API", "enricher", 2, "https://dblp.org/search/publ/api", 1440),
    )
    for slug, name, src_type, tier, url, cadence_min in tier2_defs:
        conn.execute(
            """
            INSERT INTO sources (slug, name, source_type, tier, endpoint_url, cadence_minutes, enabled, created_at)
            VALUES (?, ?, ?, ?, ?, ?, 1, ?)
            ON CONFLICT(slug) DO NOTHING
            """,
            (slug, name, src_type, tier, url, cadence_min, now),
        )


def enrich_papers_via_openalex_and_s2(
    db_path: Path | None = None,
    limit: int = 15,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Enrich existing papers in SQLite with OpenAlex / Semantic Scholar citation counts and venue acceptance."""
    owns_client = client is None
    http = client or httpx.Client(follow_redirects=True)
    started_at = utc_now_iso()
    checked = 0
    enriched = 0
    upgraded_to_peer_reviewed = 0
    total_citations_added = 0

    try:
        with db_session(db_path) as conn:
            rows = conn.execute(
                """
                SELECT id, radar_item_id, arxiv_id, title, citation_count, venue, doi, publication_status
                FROM papers
                ORDER BY citation_count ASC, id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

            for row in rows:
                checked += 1
                arxiv_id = str(row["arxiv_id"] or "").strip()
                title = str(row["title"] or "").strip()
                meta = _lookup_openalex(http, arxiv_id, title)
                if meta is None or (meta["citation_count"] == 0 and not meta["venue"]):
                    s2_meta = _lookup_semantic_scholar(http, arxiv_id)
                    if s2_meta and (
                        meta is None
                        or s2_meta["citation_count"] > meta["citation_count"]
                        or (s2_meta["venue"] and not meta["venue"])
                    ):
                        meta = s2_meta

                if not meta:
                    continue

                new_citations = max(int(row["citation_count"] or 0), int(meta["citation_count"] or 0))
                new_venue = meta["venue"] or str(row["venue"] or "")
                new_doi = meta["doi"] or str(row["doi"] or "")
                new_status = str(row["publication_status"] or "preprint")
                upgraded = False
                if meta.get("is_peer_reviewed") and new_status == "preprint":
                    new_status = "accepted"
                    upgraded = True
                    upgraded_to_peer_reviewed += 1

                if (
                    new_citations != int(row["citation_count"] or 0)
                    or new_venue != str(row["venue"] or "")
                    or new_doi != str(row["doi"] or "")
                    or upgraded
                ):
                    total_citations_added += max(0, new_citations - int(row["citation_count"] or 0))
                    conn.execute(
                        """
                        UPDATE papers
                        SET citation_count = ?, venue = ?, doi = ?, publication_status = ?
                        WHERE id = ?
                        """,
                        (new_citations, new_venue, new_doi, new_status, row["id"]),
                    )
                    if row["radar_item_id"] and upgraded:
                        conn.execute(
                            """
                            UPDATE radar_items
                            SET publication_status = 'accepted',
                                verification_badge = 'verified_fact',
                                importance_score = MIN(100.0, importance_score + 6.0)
                            WHERE id = ?
                            """,
                            (row["radar_item_id"],),
                        )
                    enriched += 1

            summary = {
                "checked": checked,
                "enriched": enriched,
                "upgraded_to_peer_reviewed": upgraded_to_peer_reviewed,
                "total_citations_added": total_citations_added,
                "cost_usd": 0.0,
            }
            now_done = utc_now_iso()
            conn.execute(
                """
                INSERT INTO jobs (job_type, provider_name, status, payload_json, result_json, consumes_llm_budget, created_at, started_at, finished_at)
                VALUES ('tier2_enrich', 'deterministic', 'succeeded', '{}', ?, 0, ?, ?, ?)
                """,
                (json.dumps(summary, ensure_ascii=False), started_at, started_at, now_done),
            )
            return summary
    finally:
        if owns_client:
            http.close()


def run_tier2_collection_and_enrichment(
    db_path: Path | None = None,
    limit_per_source: int = 8,
    enrich_limit: int = 12,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Collect Tier 2 official conference papers (OpenAlex primary + OpenReview/DBLP when unblocked) and enrich citations."""
    owns_client = client is None
    http = client or httpx.Client(follow_redirects=True)
    started_at = utc_now_iso()
    try:
        oa_items = collect_openalex_conference_papers(http, limit=limit_per_source)
        or_items = collect_openreview_recent(http, limit_per_venue=limit_per_source)
        dblp_items = collect_dblp_venue_papers(http, limit=limit_per_source)
        with db_session(db_path) as conn:
            ensure_tier2_sources(conn)
            oa_stats = ingest_collected_items(conn, "openalex_official", oa_items)
            or_stats = ingest_collected_items(conn, "openreview_official", or_items)
            dblp_stats = ingest_collected_items(conn, "dblp_official", dblp_items)
            rebuild_fts_indexes(conn)
        enrich_stats = enrich_papers_via_openalex_and_s2(db_path=db_path, limit=enrich_limit, client=http)
        result = {
            "openalex": {"fetched": len(oa_items), **oa_stats},
            "openreview": {"fetched": len(or_items), "note": "challenge_gated_if_zero" if not or_items else "ok", **or_stats},
            "dblp": {"fetched": len(dblp_items), "note": "challenge_gated_if_zero" if not dblp_items else "ok", **dblp_stats},
            "enrichment": enrich_stats,
            "cost_usd": 0.0,
        }
        with db_session(db_path) as conn:
            now_done = utc_now_iso()
            conn.execute(
                """
                INSERT INTO jobs (job_type, provider_name, status, payload_json, result_json, consumes_llm_budget, created_at, started_at, finished_at)
                VALUES ('tier2_collect_and_enrich', 'deterministic', 'succeeded', '{}', ?, 0, ?, ?, ?)
                """,
                (json.dumps(result, ensure_ascii=False), started_at, started_at, now_done),
            )
        return result
    finally:
        if owns_client:
            http.close()
