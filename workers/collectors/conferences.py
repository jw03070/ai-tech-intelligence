"""Tier 1 Top-Tier AI Conference Accepted List Collectors (0 LLM Cost, Zero Auth, Zero Challenge).

Collects verified peer-reviewed accepted papers directly from:
1. Official Conference Accepted-List JSON feeds:
   - NeurIPS 2026 (Oral / Poster)
   - ICML 2026 (Oral / Poster)
   - ICLR 2026 (Oral / Poster)
   - CVPR 2026 (Oral / Poster)
2. Official OpenAlex Conference Venue Proceedings API:
   - ACL (Association for Computational Linguistics)
   - EMNLP (Empirical Methods in Natural Language Processing)
   - AAAI (AAAI Conference on Artificial Intelligence)
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import httpx

from apps.api.db import utc_now_iso
from workers.collectors.models import (
    CollectedRawItem,
    extract_arxiv_id,
    extract_github_url,
    normalize_url,
    parse_any_datetime,
)
from workers.collectors.tier1 import USER_AGENT

OPENALEX_WORKS_API = "https://api.openalex.org/works"


@dataclass(frozen=True)
class OfficialConferenceFeed:
    slug: str
    venue_label: str
    year: int
    base_host: str
    json_url: str
    default_date_iso: str


OFFICIAL_CONFERENCE_FEEDS: tuple[OfficialConferenceFeed, ...] = (
    OfficialConferenceFeed(
        slug="neurips-2026",
        venue_label="NeurIPS 2026",
        year=2026,
        base_host="https://neurips.cc",
        json_url="https://neurips.cc/static/virtual/data/neurips-2026-orals-posters.json",
        default_date_iso="2026-12-01T00:00:00+00:00",
    ),
    OfficialConferenceFeed(
        slug="icml-2026",
        venue_label="ICML 2026",
        year=2026,
        base_host="https://icml.cc",
        json_url="https://icml.cc/static/virtual/data/icml-2026-orals-posters.json",
        default_date_iso="2026-07-15T00:00:00+00:00",
    ),
    OfficialConferenceFeed(
        slug="iclr-2026",
        venue_label="ICLR 2026",
        year=2026,
        base_host="https://iclr.cc",
        json_url="https://iclr.cc/static/virtual/data/iclr-2026-orals-posters.json",
        default_date_iso="2026-04-25T00:00:00+00:00",
    ),
    OfficialConferenceFeed(
        slug="cvpr-2026",
        venue_label="CVPR 2026",
        year=2026,
        base_host="https://cvpr.thecvf.com",
        json_url="https://cvpr.thecvf.com/static/virtual/data/cvpr-2026-orals-posters.json",
        default_date_iso="2026-06-15T00:00:00+00:00",
    ),
)

OPENALEX_TOP_VENUES: tuple[tuple[str, str], ...] = (
    ("S4393915740", "ACL"),
    ("S4363608991", "EMNLP"),
    ("S4210191458", "AAAI"),
)

# Deterministic AI/LLM/Systems signal keywords for filtering multi-thousand accepted lists down to highest-value items
AI_LLM_CURATION_TERMS: tuple[tuple[str, float], ...] = (
    ("large language model", 6.0),
    ("language model", 5.0),
    ("llm", 5.5),
    ("transformer", 4.5),
    ("attention", 4.0),
    ("reasoning", 4.5),
    ("reinforcement learning", 4.0),
    ("grpo", 6.0),
    ("dpo", 5.0),
    ("ppo", 4.0),
    ("rlhf", 5.0),
    ("alignment", 4.0),
    ("kv cache", 6.0),
    ("flashattention", 6.0),
    ("speculative decoding", 6.0),
    ("quantization", 5.5),
    ("mixture of experts", 5.5),
    ("moe", 4.0),
    ("rag", 4.5),
    ("retrieval-augmented", 5.5),
    ("retrieval", 3.5),
    ("agent", 4.5),
    ("agentic", 5.0),
    ("tool use", 4.5),
    ("multimodal", 4.5),
    ("vision-language", 5.0),
    ("vlm", 4.5),
    ("diffusion", 3.5),
    ("scaling law", 5.5),
    ("scaling", 3.5),
    ("tokeniz", 4.5),
    ("lora", 5.0),
    ("distillation", 4.5),
    ("post-training", 5.5),
    ("pretraining", 5.0),
    ("long-context", 5.0),
    ("long context", 5.0),
    ("rope", 4.0),
    ("mamba", 5.0),
    ("state space", 4.5),
    ("serving", 4.5),
    ("inference", 4.0),
    ("gpu", 4.0),
    ("cuda", 4.5),
    ("triton", 4.5),
    ("memory", 3.0),
    ("interpretability", 4.0),
    ("hallucination", 4.5),
    ("prompt injection", 5.5),
    ("safety", 3.5),
    ("benchmark", 3.5),
    ("world model", 4.5),
)


def _extract_authors(authors_raw: Any) -> list[str]:
    if not isinstance(authors_raw, list):
        return []
    out: list[str] = []
    for a in authors_raw[:8]:
        if isinstance(a, dict):
            name = str(a.get("fullname") or a.get("name") or "").strip()
            inst = str(a.get("institution") or "").strip()
            if name:
                out.append(f"{name} ({inst})" if inst and len(out) < 2 else name)
        elif isinstance(a, str) and a.strip():
            out.append(a.strip())
    return out


def _score_conference_entry(entry: dict[str, Any]) -> tuple[float, str]:
    """Deterministic zero-LLM relevance + acceptance-tier scorer for official conference lists."""
    title = str(entry.get("name") or entry.get("title") or "").strip()
    abstract = str(entry.get("abstract") or "").strip()
    topic = str(entry.get("topic") or "").strip()
    kws = entry.get("keywords") or []
    kw_str = " ".join(str(k) for k in kws) if isinstance(kws, list) else str(kws)
    haystack = f"{title} {topic} {kw_str} {abstract[:900]}".lower()

    event_type = str(entry.get("eventtype") or entry.get("event_type") or "").strip()
    decision = str(entry.get("decision") or event_type or "Accepted").strip()
    dec_l = f"{event_type} {decision}".lower()

    if "oral" in dec_l:
        tier_label = "Oral"
        tier_bonus = 28.0
    elif "spotlight" in dec_l:
        tier_label = "Spotlight"
        tier_bonus = 18.0
    else:
        tier_label = "Poster"
        tier_bonus = 6.0

    kw_score = 0.0
    for term, weight in AI_LLM_CURATION_TERMS:
        if term in haystack:
            kw_score += weight * (1.35 if term in title.lower() else 1.0)

    # Require genuine AI/LLM/Systems signal so unrelated tracks don't crowd the feed
    if kw_score < 4.5:
        return 0.0, tier_label
    return round(tier_bonus + min(kw_score, 45.0), 2), tier_label


def parse_official_conference_accepted_json(
    payload: dict[str, Any] | list[dict[str, Any]],
    feed: OfficialConferenceFeed,
    max_items: int = 8,
) -> list[CollectedRawItem]:
    """Deterministically parse an official NeurIPS/ICML/ICLR/CVPR orals-posters JSON feed."""
    rows = payload.get("results", []) if isinstance(payload, dict) else payload
    if not isinstance(rows, list):
        return []

    scored: list[tuple[float, str, dict[str, Any]]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        title = str(row.get("name") or row.get("title") or "").strip()
        if not title:
            continue
        score, tier_label = _score_conference_entry(row)
        if score <= 0.0:
            continue
        scored.append((score, tier_label, row))

    scored.sort(key=lambda x: x[0], reverse=True)

    items: list[CollectedRawItem] = []
    seen_titles: set[str] = set()
    for score, tier_label, row in scored:
        if len(items) >= max_items:
            break
        title = re.sub(r"\s+", " ", str(row.get("name") or row.get("title") or "")).strip()
        norm_t = title.lower()
        if norm_t in seen_titles:
            continue
        seen_titles.add(norm_t)

        paper_id = str(row.get("id") or row.get("uid") or "").strip()
        paper_url = str(row.get("paper_url") or "").strip()
        pdf_url = str(row.get("paper_pdf_url") or "").strip()
        virt_rel = str(row.get("virtualsite_url") or "").strip()
        virt_url = f"{feed.base_host}{virt_rel}" if virt_rel.startswith("/") else virt_rel
        primary_url = normalize_url(paper_url or pdf_url or virt_url)
        if not primary_url:
            continue

        abstract = re.sub(r"\s+", " ", str(row.get("abstract") or "")).strip()
        topic = str(row.get("topic") or "").strip()
        authors = _extract_authors(row.get("authors"))
        venue_full = f"{feed.venue_label} ({tier_label})"

        code_url = extract_github_url(f"{abstract} {paper_url}")
        arxiv_id, ver = extract_arxiv_id(f"{paper_url} {pdf_url} {abstract}")
        canonical_key = f"arxiv:{arxiv_id}" if arxiv_id else f"conf:{feed.slug}:{paper_id or norm_t[:40]}"

        pub_raw = row.get("starttime") or feed.default_date_iso
        published_at = parse_any_datetime(pub_raw, fallback_iso=feed.default_date_iso)

        summary_body = abstract[:1800] if abstract else (
            f"{venue_full} 공식 채택 논문."
            + (f" 트랙/주제: {topic}." if topic else "")
            + f" 제목: {title}"
        )

        items.append(
            CollectedRawItem(
                source_slug="top-conferences-accepted",
                external_id=f"{feed.slug}:{paper_id}",
                canonical_key=canonical_key,
                item_type="paper",
                title=title,
                url=primary_url,
                authors_or_org=", ".join(authors[:3]) or venue_full,
                published_at=published_at,
                updated_at=published_at,
                raw_summary=summary_body,
                version_tag=ver if arxiv_id else tier_label.lower(),
                arxiv_id=arxiv_id,
                venue=venue_full,
                pdf_url=normalize_url(pdf_url),
                code_url=code_url,
                publication_status="accepted",
                verification_badge="verified_fact",
                popularity_signal=min(100.0, 55.0 + score * 0.6),
                authors_list=authors,
                metadata={
                    "conference": feed.venue_label,
                    "decision_tier": tier_label,
                    "topic": topic,
                    "virtualsite_url": virt_url,
                    "curation_score": score,
                },
            )
        )
    return items


async def collect_top_conferences_accepted(
    client: httpx.AsyncClient,
    feeds: tuple[OfficialConferenceFeed, ...] = OFFICIAL_CONFERENCE_FEEDS,
    max_per_conference: int = 8,
) -> list[CollectedRawItem]:
    """Fetch official NeurIPS / ICML / ICLR / CVPR accepted-list JSON feeds with 0 LLM cost."""
    collected: list[CollectedRawItem] = []
    for feed in feeds:
        try:
            resp = await client.get(
                feed.json_url,
                headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
                timeout=30.0,
            )
            if resp.status_code != 200:
                continue
            collected.extend(
                parse_official_conference_accepted_json(
                    resp.json(),
                    feed=feed,
                    max_items=max_per_conference,
                )
            )
        except Exception:
            continue
    return collected


def parse_openalex_proceedings_works(
    payload: dict[str, Any],
    venue_short: str,
) -> list[CollectedRawItem]:
    """Parse official OpenAlex works filtered to a specific top-tier venue (ACL/EMNLP/AAAI)."""
    items: list[CollectedRawItem] = []
    for work in payload.get("results") or []:
        work_id = str(work.get("id") or "").strip().rsplit("/", 1)[-1]
        title = re.sub(r"\s+", " ", str(work.get("title") or work.get("display_name") or "")).strip()
        if not work_id or not title:
            continue

        year = int(work.get("publication_year") or 2025)
        citations = int(work.get("cited_by_count") or 0)
        doi_raw = str(work.get("doi") or "").strip()
        doi = doi_raw.replace("https://doi.org/", "").replace("http://doi.org/", "").strip()
        primary_loc = work.get("primary_location") or {}
        landing = str(primary_loc.get("landing_page_url") or work.get("id") or "").strip()
        pdf_url = str(primary_loc.get("pdf_url") or "").strip()

        authors = [
            str(((a or {}).get("author") or {}).get("display_name") or "").strip()
            for a in (work.get("authorships") or [])[:5]
        ]
        authors = [a for a in authors if a]

        pub_date = str(work.get("publication_date") or f"{year}-01-01")
        pub_iso = f"{pub_date}T00:00:00+00:00" if len(pub_date) == 10 else utc_now_iso()
        arxiv_id, ver = extract_arxiv_id(f"{landing} {pdf_url} {doi}")
        canonical_key = (
            f"arxiv:{arxiv_id}"
            if arxiv_id
            else (f"doi:{doi.lower()}" if doi else f"openalex:{work_id}")
        )
        venue_full = f"{venue_short} {year}"

        # Reconstruct abstract snippet from OpenAlex abstract_inverted_index if available
        inv = work.get("abstract_inverted_index")
        abstract_text = ""
        if isinstance(inv, dict) and inv:
            pos_words: list[tuple[int, str]] = []
            for word, positions in inv.items():
                if isinstance(positions, list):
                    for p in positions:
                        if isinstance(p, int) and p < 220:
                            pos_words.append((p, str(word)))
            pos_words.sort(key=lambda x: x[0])
            abstract_text = " ".join(w for _, w in pos_words)

        summary = abstract_text[:1800] if abstract_text else (
            f"{venue_full} 공식 채택 논문 (OpenAlex 공식 서지, 인용 {citations}회). 제목: {title}"
        )

        items.append(
            CollectedRawItem(
                source_slug="acl-emnlp-aaai-accepted",
                external_id=work_id,
                canonical_key=canonical_key,
                item_type="paper",
                title=title,
                url=normalize_url(landing) or f"https://openalex.org/{work_id}",
                authors_or_org=", ".join(authors[:3]) or venue_full,
                published_at=pub_iso,
                updated_at=pub_iso,
                raw_summary=summary,
                version_tag=ver if arxiv_id else "accepted",
                arxiv_id=arxiv_id,
                doi=doi,
                venue=venue_full,
                pdf_url=normalize_url(pdf_url),
                publication_status="accepted",
                verification_badge="verified_fact",
                popularity_signal=min(100.0, 50.0 + float(citations) * 0.5),
                authors_list=authors,
                metadata={
                    "conference": venue_full,
                    "openalex_id": work_id,
                    "citation_count": citations,
                },
            )
        )
    return items


async def collect_openalex_top_proceedings(
    client: httpx.AsyncClient,
    venues: tuple[tuple[str, str], ...] = OPENALEX_TOP_VENUES,
    max_per_venue: int = 6,
) -> list[CollectedRawItem]:
    """Fetch top-tier ACL / EMNLP / AAAI accepted papers via OpenAlex Official Source IDs."""
    headers = {
        "User-Agent": f"{USER_AGENT} (mailto:local-atlas@example.invalid)",
        "Accept": "application/json",
    }
    collected: list[CollectedRawItem] = []
    for source_id, venue_short in venues:
        try:
            resp = await client.get(
                OPENALEX_WORKS_API,
                params={
                    "search": "large language model reasoning attention retrieval agent",
                    "filter": f"primary_location.source.id:{source_id},from_publication_date:2025-01-01",
                    "sort": "cited_by_count:desc",
                    "per-page": max_per_venue,
                },
                headers=headers,
                timeout=15.0,
            )
            if resp.status_code != 200:
                continue
            collected.extend(parse_openalex_proceedings_works(resp.json(), venue_short=venue_short))
        except Exception:
            continue
    return collected
