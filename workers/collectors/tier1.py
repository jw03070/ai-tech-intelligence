"""Tier 1 Official API/RSS Collectors (0 LLM Cost, Window-Aware, Polite Rate-Limited)."""

from __future__ import annotations

import html
import re
from datetime import datetime
from typing import Any

import feedparser
import httpx

from apps.api.config import Settings, get_settings
from apps.api.db import utc_now_iso
from workers.collectors.models import (
    CollectedRawItem,
    extract_arxiv_id,
    extract_github_url,
    normalize_url,
    parse_any_datetime,
)

USER_AGENT = "AI-Tech-Atlas-Personal-Research/0.2 (+https://github.com/ai-tech-intelligence)"

ACCEPTED_VENUE_PATTERNS = re.compile(
    r"\b(NeurIPS|ICML|ICLR|ACL|EMNLP|NAACL|COLM|MLSys|OSDI|SOSP|ASPLOS|ISCA|MICRO|HPCA|SIGIR|KDD|VLDB|SIGMOD|AAAI|JMLR|TMLR)\b",
    re.IGNORECASE,
)

MONITORED_GITHUB_REPOS = (
    "vllm-project/vllm",
    "sgl-project/sglang",
    "huggingface/transformers",
    "huggingface/trl",
    "huggingface/peft",
    "Dao-AILab/flash-attention",
    "triton-lang/triton",
    "ggerganov/llama.cpp",
)

FRONTIER_LAB_FEEDS = (
    ("OpenAI Research", "https://openai.com/news/rss.xml"),
    ("Hugging Face Blog", "https://huggingface.co/blog/feed.xml"),
    ("Google Research", "https://research.google/blog/rss/"),
    ("PyTorch Blog", "https://pytorch.org/feed.xml"),
)


def strip_html(raw: str) -> str:
    text = re.sub(r"<[^>]+>", " ", raw or "")
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


async def collect_arxiv(
    client: httpx.AsyncClient,
    since_iso: str,
    max_results: int = 25,
    settings: Settings | None = None,
) -> list[CollectedRawItem]:
    cfg = settings or get_settings()
    cats = [c.strip() for c in cfg.arxiv_categories.split(",") if c.strip()]
    cat_query = "+OR+".join(f"cat:{c}" for c in cats)
    url = (
        f"https://export.arxiv.org/api/query?search_query=({cat_query})"
        f"&sortBy=submittedDate&sortOrder=descending&max_results={max_results}"
    )
    resp = await client.get(url)
    resp.raise_for_status()
    feed = feedparser.parse(resp.text)

    items: list[CollectedRawItem] = []
    for entry in feed.entries:
        entry_id = entry.get("id", "")
        arxiv_id, ver = extract_arxiv_id(entry_id)
        if not arxiv_id:
            continue
        pub_iso = parse_any_datetime(entry.get("published"))
        upd_iso = parse_any_datetime(entry.get("updated"), fallback_iso=pub_iso)
        if upd_iso < since_iso and pub_iso < since_iso:
            continue

        title = re.sub(r"\s+", " ", entry.get("title", "")).strip()
        abstract = re.sub(r"\s+", " ", entry.get("summary", "")).strip()
        authors = [a.get("name", "").strip() for a in entry.get("authors", []) if a.get("name")]
        comment = entry.get("arxiv_comment", "") or ""
        journal_ref = entry.get("arxiv_journal_ref", "") or ""
        venue_match = ACCEPTED_VENUE_PATTERNS.search(f"{comment} {journal_ref}")
        venue = venue_match.group(1) if venue_match else "arXiv"
        pub_status = "accepted" if venue_match else "preprint"
        code_url = extract_github_url(f"{abstract} {comment}")

        items.append(
            CollectedRawItem(
                source_slug="arxiv-llm-core",
                external_id=arxiv_id,
                canonical_key=f"arxiv:{arxiv_id}",
                item_type="paper",
                title=title,
                url=f"https://arxiv.org/abs/{arxiv_id}",
                authors_or_org=", ".join(authors[:5]) + (" et al." if len(authors) > 5 else ""),
                published_at=pub_iso,
                updated_at=upd_iso,
                raw_summary=abstract,
                version_tag=ver,
                arxiv_id=arxiv_id,
                doi=entry.get("arxiv_doi", "") or "",
                venue=venue,
                pdf_url=f"https://arxiv.org/pdf/{arxiv_id}",
                code_url=code_url,
                publication_status=pub_status,
                verification_badge="author_claim",
                authors_list=authors,
                metadata={
                    "categories": [t.get("term", "") for t in entry.get("tags", [])],
                    "comment": comment,
                },
            )
        )
    return items


async def collect_huggingface_daily(
    client: httpx.AsyncClient,
    since_iso: str,
    limit: int = 20,
) -> list[CollectedRawItem]:
    resp = await client.get(f"https://huggingface.co/api/daily_papers?limit={limit}")
    resp.raise_for_status()
    payload = resp.json()
    items: list[CollectedRawItem] = []

    for row in payload if isinstance(payload, list) else []:
        paper = row.get("paper") or {}
        arxiv_id = str(paper.get("id") or "").strip()
        if not arxiv_id:
            continue
        pub_iso = parse_any_datetime(paper.get("publishedAt") or row.get("publishedAt"))
        title = re.sub(r"\s+", " ", (paper.get("title") or row.get("title") or "")).strip()
        summary = re.sub(r"\s+", " ", (paper.get("summary") or row.get("summary") or "")).strip()
        authors = [
            (a.get("name") or (a.get("user") or {}).get("fullname") or "").strip()
            for a in (paper.get("authors") or [])
        ]
        authors = [a for a in authors if a]
        upvotes = float(paper.get("upvotes") or row.get("numComments") or 0)
        gh_repo = paper.get("githubRepo") or extract_github_url(summary) or ""

        items.append(
            CollectedRawItem(
                source_slug="huggingface-daily-papers",
                external_id=arxiv_id,
                canonical_key=f"arxiv:{arxiv_id}",
                item_type="paper",
                title=title,
                url=f"https://arxiv.org/abs/{arxiv_id}",
                authors_or_org=", ".join(authors[:5]) + (" et al." if len(authors) > 5 else ""),
                published_at=pub_iso,
                updated_at=pub_iso,
                raw_summary=summary,
                version_tag="v1",
                arxiv_id=arxiv_id,
                venue="arXiv / HF Papers",
                pdf_url=f"https://arxiv.org/pdf/{arxiv_id}",
                code_url=gh_repo,
                model_url=f"https://huggingface.co/papers/{arxiv_id}",
                publication_status="preprint",
                verification_badge="author_claim",
                popularity_signal=upvotes,
                authors_list=authors,
                metadata={"hf_upvotes": upvotes, "github_stars": paper.get("githubStars")},
            )
        )
    return items


async def collect_github_releases(
    client: httpx.AsyncClient,
    since_iso: str,
    settings: Settings | None = None,
) -> list[CollectedRawItem]:
    cfg = settings or get_settings()
    headers: dict[str, str] = {"Accept": "application/vnd.github+json"}
    if cfg.github_public_token:
        headers["Authorization"] = f"Bearer {cfg.github_public_token}"

    items: list[CollectedRawItem] = []
    for repo in MONITORED_GITHUB_REPOS:
        resp = await client.get(
            f"https://api.github.com/repos/{repo}/releases?per_page=3",
            headers=headers,
        )
        if resp.status_code != 200:
            continue
        for rel in resp.json():
            if rel.get("draft"):
                continue
            tag = str(rel.get("tag_name") or "").strip()
            if not tag:
                continue
            pub_iso = parse_any_datetime(rel.get("published_at") or rel.get("created_at"))
            body = strip_html(rel.get("body") or "")[:3000]
            name = (rel.get("name") or f"{repo} {tag}").strip()
            title = name if repo.split("/")[1].lower() in name.lower() else f"[{repo}] {name}"

            items.append(
                CollectedRawItem(
                    source_slug="github-core-llm-releases",
                    external_id=f"{repo}:{tag}",
                    canonical_key=f"github:{repo}:{tag}",
                    item_type="release",
                    title=title,
                    url=normalize_url(rel.get("html_url") or f"https://github.com/{repo}/releases/tag/{tag}"),
                    authors_or_org=repo.split("/")[0],
                    published_at=pub_iso,
                    updated_at=pub_iso,
                    raw_summary=body,
                    version_tag=tag,
                    venue="GitHub Official Release",
                    code_url=f"https://github.com/{repo}",
                    publication_status="official_release",
                    verification_badge="verified_fact",
                    metadata={"repo": repo, "prerelease": bool(rel.get("prerelease"))},
                )
            )
    return items


async def collect_frontier_lab_rss(
    client: httpx.AsyncClient,
    since_iso: str,
) -> list[CollectedRawItem]:
    items: list[CollectedRawItem] = []
    for org_name, feed_url in FRONTIER_LAB_FEEDS:
        try:
            resp = await client.get(feed_url)
            if resp.status_code != 200:
                continue
            feed = feedparser.parse(resp.text)
            for entry in feed.entries[:6]:
                link = normalize_url(entry.get("link") or "")
                title = re.sub(r"\s+", " ", entry.get("title") or "").strip()
                if not link or not title:
                    continue
                pub_iso = parse_any_datetime(
                    entry.get("published") or entry.get("updated"),
                    fallback_iso=utc_now_iso(),
                )
                summary = strip_html(entry.get("summary") or entry.get("description") or "")[:2500]
                arxiv_id, ver = extract_arxiv_id(f"{link} {summary}")
                canonical = f"arxiv:{arxiv_id}" if arxiv_id else f"url:{link}"

                items.append(
                    CollectedRawItem(
                        source_slug="frontier-labs-rss",
                        external_id=link,
                        canonical_key=canonical,
                        item_type="tech_report",
                        title=f"[{org_name}] {title}" if org_name.lower() not in title.lower() else title,
                        url=link,
                        authors_or_org=org_name,
                        published_at=pub_iso,
                        updated_at=pub_iso,
                        raw_summary=summary,
                        version_tag=ver,
                        arxiv_id=arxiv_id,
                        venue=org_name,
                        code_url=extract_github_url(summary),
                        publication_status="official_release",
                        verification_badge="author_claim",
                        metadata={"feed_org": org_name},
                    )
                )
        except Exception:
            continue
    return items


async def collect_hackernews_ai(
    client: httpx.AsyncClient,
    since_iso: str,
    limit: int = 12,
) -> list[CollectedRawItem]:
    try:
        since_epoch = int(datetime.fromisoformat(since_iso).timestamp())
    except Exception:
        since_epoch = 0

    url = (
        "https://hn.algolia.com/api/v1/search_by_date"
        f"?tags=story&query=LLM&numericFilters=points>60,created_at_i>{since_epoch}&hitsPerPage={limit}"
    )
    resp = await client.get(url)
    if resp.status_code != 200:
        return []
    hits = resp.json().get("hits") or []
    items: list[CollectedRawItem] = []

    for h in hits:
        obj_id = str(h.get("objectID") or "")
        title = (h.get("title") or "").strip()
        if not obj_id or not title:
            continue
        ext_url = normalize_url(h.get("url") or f"https://news.ycombinator.com/item?id={obj_id}")
        pub_iso = parse_any_datetime(h.get("created_at"))
        arxiv_id, ver = extract_arxiv_id(ext_url)
        canonical = f"arxiv:{arxiv_id}" if arxiv_id else f"url:{ext_url}"
        points = float(h.get("points") or 0)
        comments = int(h.get("num_comments") or 0)

        items.append(
            CollectedRawItem(
                source_slug="hackernews-ai-algolia",
                external_id=obj_id,
                canonical_key=canonical,
                item_type="paper" if arxiv_id else "community",
                title=title,
                url=ext_url,
                authors_or_org=f"HN ({h.get('author', 'community')})",
                published_at=pub_iso,
                updated_at=pub_iso,
                raw_summary=f"Hacker News technical discussion ({int(points)} points, {comments} comments). Link: https://news.ycombinator.com/item?id={obj_id}",
                version_tag=ver,
                arxiv_id=arxiv_id,
                venue="Hacker News",
                code_url=ext_url if "github.com/" in ext_url else "",
                publication_status="preprint" if arxiv_id else "community",
                verification_badge="community_report",
                popularity_signal=points,
                metadata={"hn_id": obj_id, "points": points, "num_comments": comments},
            )
        )
    return items


async def collect_reddit_localllama(
    client: httpx.AsyncClient,
    since_iso: str,
    limit: int = 10,
) -> list[CollectedRawItem]:
    resp = await client.get(f"https://www.reddit.com/r/LocalLLaMA/top.rss?t=day&limit={limit}")
    if resp.status_code != 200:
        return []
    feed = feedparser.parse(resp.text)
    items: list[CollectedRawItem] = []

    for entry in feed.entries[:limit]:
        entry_id = str(entry.get("id") or entry.get("link") or "")
        title = re.sub(r"\s+", " ", entry.get("title") or "").strip()
        link = normalize_url(entry.get("link") or "")
        if not entry_id or not title:
            continue
        pub_iso = parse_any_datetime(entry.get("published") or entry.get("updated"))
        summary = strip_html(entry.get("summary") or "")[:2000]
        arxiv_id, ver = extract_arxiv_id(f"{link} {summary}")
        canonical = f"arxiv:{arxiv_id}" if arxiv_id else f"reddit:{entry_id}"

        items.append(
            CollectedRawItem(
                source_slug="reddit-localllama-rss",
                external_id=entry_id,
                canonical_key=canonical,
                item_type="community",
                title=title,
                url=link,
                authors_or_org="r/LocalLLaMA",
                published_at=pub_iso,
                updated_at=pub_iso,
                raw_summary=summary,
                version_tag=ver,
                arxiv_id=arxiv_id,
                venue="Reddit r/LocalLLaMA",
                code_url=extract_github_url(summary),
                publication_status="community",
                verification_badge="community_report",
                metadata={"subreddit": "LocalLLaMA"},
            )
        )
    return items


async def enrich_semantic_scholar(client: httpx.AsyncClient, arxiv_id: str) -> dict[str, Any]:
    """Optional Tier 1 async metadata enricher for top-ranked papers only."""
    if not arxiv_id:
        return {}
    url = f"https://api.semanticscholar.org/graph/v1/paper/ARXIV:{arxiv_id}?fields=citationCount,venue,year,publicationTypes,externalIds"
    try:
        resp = await client.get(url)
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        pass
    return {}
