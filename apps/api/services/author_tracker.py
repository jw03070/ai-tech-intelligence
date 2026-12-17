"""A-4: Researcher & Lab Group Tracker using OpenAlex Official Author ID & ORCID (concept-v0.2 §4.3).

Disambiguates homonyms strictly via OpenAlex Author ID / ORCID and pulls recent works into Radar with 0 LLM cost ($0).
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import httpx

from apps.api.db import db_session, rebuild_fts_indexes, utc_now_iso
from workers.collectors.models import CollectedRawItem, extract_arxiv_id, normalize_url
from workers.collectors.tier1 import USER_AGENT
from workers.pipeline.ranker_and_ingestor import ingest_collected_items

OPENALEX_AUTHORS_API = "https://api.openalex.org/authors"
OPENALEX_WORKS_API = "https://api.openalex.org/works"
AUTHOR_SOURCE_SLUG = "tracked-authors-openalex"


def _oa_headers() -> dict[str, str]:
    return {
        "User-Agent": f"{USER_AGENT} (mailto:local-atlas@example.invalid)",
        "Accept": "application/json",
    }


def _normalize_oa_author_id(raw_id: str) -> str:
    clean = (raw_id or "").strip().rstrip("/")
    if "/" in clean:
        clean = clean.rsplit("/", 1)[-1]
    return clean.upper()


def parse_openalex_author_candidates(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Deterministically parse OpenAlex author search results for homonym disambiguation."""
    out: list[dict[str, Any]] = []
    for a in payload.get("results") or []:
        oa_id = _normalize_oa_author_id(str(a.get("id") or ""))
        name = str(a.get("display_name") or "").strip()
        if not oa_id or not name:
            continue
        insts = a.get("last_known_institutions") or []
        affiliation = ""
        if isinstance(insts, list) and insts:
            affiliation = str((insts[0] or {}).get("display_name") or "").strip()
        elif isinstance(a.get("last_known_institution"), dict):
            affiliation = str(a["last_known_institution"].get("display_name") or "").strip()

        orcid_raw = str(a.get("orcid") or "").strip()
        orcid = orcid_raw.replace("https://orcid.org/", "").replace("http://orcid.org/", "").strip()
        topics = [
            str((t or {}).get("display_name") or "").strip()
            for t in (a.get("topics") or [])[:4]
            if (t or {}).get("display_name")
        ]
        out.append(
            {
                "openalex_author_id": oa_id,
                "name": name,
                "affiliation": affiliation or "Affiliation N/A",
                "orcid": orcid,
                "works_count": int(a.get("works_count") or 0),
                "cited_by_count": int(a.get("cited_by_count") or 0),
                "focus_tags": topics,
            }
        )
    return out


def search_openalex_authors(query: str, limit: int = 8, client: httpx.Client | None = None) -> list[dict[str, Any]]:
    """Search official OpenAlex Authors API to disambiguate researcher identities via ORCID/OpenAlex ID."""
    q = (query or "").strip()
    if not q:
        return []
    owns = client is None
    http = client or httpx.Client(follow_redirects=True, timeout=12.0)
    try:
        resp = http.get(
            OPENALEX_AUTHORS_API,
            params={"search": q, "per-page": limit, "sort": "cited_by_count:desc"},
            headers=_oa_headers(),
        )
        if resp.status_code != 200:
            return []
        return parse_openalex_author_candidates(resp.json())
    except Exception:
        return []
    finally:
        if owns:
            http.close()


def ensure_author_tracker_source(conn: sqlite3.Connection) -> None:
    now = utc_now_iso()
    conn.execute(
        """
        INSERT INTO sources (slug, name, source_type, tier, endpoint_url, cadence_minutes, policy_note, enabled, created_at)
        VALUES (?, 'Tracked Researchers (OpenAlex Author ID / ORCID)', 'author_tracker', 1, ?, 720,
                'Official OpenAlex Author Works API; disambiguated via ORCID/OpenAlex ID.', 1, ?)
        ON CONFLICT(slug) DO NOTHING
        """,
        (AUTHOR_SOURCE_SLUG, OPENALEX_WORKS_API, now),
    )


def list_tracked_authors(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    rows = conn.execute(
        "SELECT * FROM tracked_authors ORDER BY cited_by_count DESC, id DESC"
    ).fetchall()
    return [
        {
            **dict(r),
            "focus_tags": json.loads(r["focus_tags_json"] or "[]"),
        }
        for r in rows
    ]


def add_tracked_author(
    conn: sqlite3.Connection,
    name: str,
    openalex_author_id: str,
    affiliation: str = "",
    orcid: str = "",
    works_count: int = 0,
    cited_by_count: int = 0,
    focus_tags: list[str] | None = None,
    notes_ko: str = "",
) -> dict[str, Any]:
    oa_id = _normalize_oa_author_id(openalex_author_id)
    if not oa_id or not name.strip():
        raise ValueError("Researcher name and OpenAlex Author ID are required.")
    now = utc_now_iso()
    conn.execute(
        """
        INSERT INTO tracked_authors (
            name, affiliation, openalex_author_id, orcid, works_count,
            cited_by_count, focus_tags_json, notes_ko, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(openalex_author_id) DO UPDATE SET
            name = excluded.name,
            affiliation = excluded.affiliation,
            orcid = COALESCE(NULLIF(excluded.orcid, ''), tracked_authors.orcid),
            works_count = MAX(tracked_authors.works_count, excluded.works_count),
            cited_by_count = MAX(tracked_authors.cited_by_count, excluded.cited_by_count),
            focus_tags_json = excluded.focus_tags_json,
            notes_ko = excluded.notes_ko
        """,
        (
            name.strip(),
            affiliation.strip(),
            oa_id,
            orcid.strip(),
            int(works_count),
            int(cited_by_count),
            json.dumps(focus_tags or [], ensure_ascii=False),
            notes_ko.strip(),
            now,
        ),
    )
    row = conn.execute(
        "SELECT * FROM tracked_authors WHERE openalex_author_id = ?",
        (oa_id,),
    ).fetchone()
    return {**dict(row), "focus_tags": json.loads(row["focus_tags_json"] or "[]")}


def remove_tracked_author(conn: sqlite3.Connection, author_id: int) -> bool:
    cur = conn.execute("DELETE FROM tracked_authors WHERE id = ?", (author_id,))
    return cur.rowcount > 0


def parse_author_works_payload(payload: dict[str, Any], author_name: str) -> list[CollectedRawItem]:
    items: list[CollectedRawItem] = []
    for work in payload.get("results") or []:
        work_id = str(work.get("id") or "").strip().rsplit("/", 1)[-1]
        title = str(work.get("title") or work.get("display_name") or "").strip()
        if not work_id or not title:
            continue
        year = int(work.get("publication_year") or 2025)
        citations = int(work.get("cited_by_count") or 0)
        doi_raw = str(work.get("doi") or "").strip()
        doi = doi_raw.replace("https://doi.org/", "").replace("http://doi.org/", "").strip()
        primary_loc = work.get("primary_location") or {}
        src = primary_loc.get("source") or {}
        venue = str(src.get("display_name") or "").strip()
        landing = str(primary_loc.get("landing_page_url") or work.get("id") or "").strip()
        pdf_url = str(primary_loc.get("pdf_url") or "").strip()
        pub_date = str(work.get("publication_date") or f"{year}-01-01")
        pub_iso = f"{pub_date}T00:00:00+00:00" if len(pub_date) == 10 else utc_now_iso()

        arxiv_id, ver = extract_arxiv_id(f"{landing} {pdf_url} {doi}")
        canonical_key = (
            f"arxiv:{arxiv_id}"
            if arxiv_id
            else (f"doi:{doi.lower()}" if doi else f"openalex:{work_id}")
        )
        is_peer = bool(venue and "arxiv" not in venue.lower() and src.get("type") in ("conference", "journal"))
        pub_status = "accepted" if is_peer else "preprint"
        badge = "verified_fact" if is_peer else "author_claim"
        authors = [
            str(((a or {}).get("author") or {}).get("display_name") or "").strip()
            for a in (work.get("authorships") or [])[:5]
            if ((a or {}).get("author") or {}).get("display_name")
        ]

        items.append(
            CollectedRawItem(
                source_slug=AUTHOR_SOURCE_SLUG,
                external_id=work_id,
                canonical_key=canonical_key,
                item_type="paper",
                title=title,
                url=normalize_url(landing) or f"https://openalex.org/{work_id}",
                authors_or_org=", ".join(authors[:3]) or author_name,
                published_at=pub_iso,
                updated_at=pub_iso,
                raw_summary=(
                    f"추적 연구자 [{author_name}] 최신 논문 ({venue or 'arXiv/Preprint'}, {year}, 인용 {citations}회). "
                    f"제목: {title}"
                ),
                version_tag=ver if arxiv_id else "v1",
                arxiv_id=arxiv_id,
                doi=doi,
                venue=venue or ("arXiv" if arxiv_id else "OpenAlex"),
                pdf_url=normalize_url(pdf_url),
                publication_status=pub_status,
                verification_badge=badge,
                popularity_signal=min(100.0, 35.0 + float(citations) * 0.4),
                authors_list=authors or [author_name],
                metadata={"tracked_author": author_name, "openalex_id": work_id, "citation_count": citations},
            )
        )
    return items


def sync_tracked_author_papers(
    author_id: int,
    db_path: Path | None = None,
    limit: int = 8,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Fetch recent papers for a tracked author via OpenAlex Author ID and ingest into Radar."""
    with db_session(db_path) as conn:
        row = conn.execute("SELECT * FROM tracked_authors WHERE id = ?", (author_id,)).fetchone()
        if not row:
            raise ValueError(f"Tracked author {author_id} not found.")
        author = dict(row)

    owns = client is None
    http = client or httpx.Client(follow_redirects=True, timeout=15.0)
    try:
        resp = http.get(
            OPENALEX_WORKS_API,
            params={
                "filter": f"authorships.author.id:{author['openalex_author_id']},from_publication_date:2024-01-01",
                "sort": "publication_date:desc",
                "per-page": limit,
            },
            headers=_oa_headers(),
        )
        items = parse_author_works_payload(resp.json(), author["name"]) if resp.status_code == 200 else []
    finally:
        if owns:
            http.close()

    now = utc_now_iso()
    with db_session(db_path) as conn:
        ensure_author_tracker_source(conn)
        stats = ingest_collected_items(conn, AUTHOR_SOURCE_SLUG, items)
        conn.execute(
            "UPDATE tracked_authors SET last_synced_at = ? WHERE id = ?",
            (now, author_id),
        )
        rebuild_fts_indexes(conn)

    return {
        "author_id": author_id,
        "author_name": author["name"],
        "openalex_author_id": author["openalex_author_id"],
        "fetched": len(items),
        **stats,
    }
