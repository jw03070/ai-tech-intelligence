"""Normalized collector data models and identifier/timestamp utilities."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

ARXIV_ID_RE = re.compile(r"(?:arxiv\.org/(?:abs|pdf)/|arxiv:)(\d{4}\.\d{4,5})(v\d+)?", re.IGNORECASE)
GITHUB_REPO_RE = re.compile(r"https?://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")

TRACKING_QUERY_KEYS = {
    "utm_source",
    "utm_medium",
    "utm_campaign",
    "utm_term",
    "utm_content",
    "ref",
    "fbclid",
    "gclid",
}


def normalize_url(raw_url: str) -> str:
    if not raw_url:
        return ""
    parsed = urlparse(raw_url.strip())
    scheme = (parsed.scheme or "https").lower()
    netloc = parsed.netloc.lower()
    path = parsed.path.rstrip("/") or "/"
    clean_query = urlencode(
        [(k, v) for k, v in parse_qsl(parsed.query) if k.lower() not in TRACKING_QUERY_KEYS]
    )
    return urlunparse((scheme, netloc, path, "", clean_query, ""))


def extract_arxiv_id(text_or_url: str) -> tuple[str, str]:
    """Return (base_arxiv_id, version_tag) if found, else ('', 'v1')."""
    if not text_or_url:
        return "", "v1"
    match = ARXIV_ID_RE.search(text_or_url)
    if not match:
        return "", "v1"
    return match.group(1), (match.group(2) or "v1").lower()


def extract_github_url(text: str) -> str:
    if not text:
        return ""
    match = GITHUB_REPO_RE.search(text)
    if not match:
        return ""
    return match.group(0).rstrip(".,)")


def parse_any_datetime(raw_value: str | int | float | None, fallback_iso: str | None = None) -> str:
    """Parse ISO-8601, RFC-2822, or UNIX epoch into UTC ISO-8601 without conflating with collected_at."""
    if raw_value is None or raw_value == "":
        return fallback_iso or datetime.now(UTC).replace(microsecond=0).isoformat()
    if isinstance(raw_value, (int, float)):
        return datetime.fromtimestamp(float(raw_value), tz=UTC).replace(microsecond=0).isoformat()

    val = str(raw_value).strip()
    try:
        if val.endswith("Z"):
            val = val[:-1] + "+00:00"
        dt = datetime.fromisoformat(val)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        return dt.astimezone(UTC).replace(microsecond=0).isoformat()
    except ValueError:
        pass

    try:
        dt = parsedate_to_datetime(val)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        return dt.astimezone(UTC).replace(microsecond=0).isoformat()
    except Exception:
        return fallback_iso or datetime.now(UTC).replace(microsecond=0).isoformat()


def compute_content_hash(title: str, summary: str) -> str:
    normalized = re.sub(r"\s+", " ", f"{title.strip().lower()} || {summary.strip().lower()}")
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:24]


@dataclass
class CollectedRawItem:
    source_slug: str
    external_id: str
    canonical_key: str
    item_type: str  # paper | release | model | tech_report | community | hardware
    title: str
    url: str
    authors_or_org: str
    published_at: str
    updated_at: str
    raw_summary: str
    version_tag: str = "v1"
    arxiv_id: str = ""
    doi: str = ""
    venue: str = ""
    pdf_url: str = ""
    code_url: str = ""
    model_url: str = ""
    publication_status: str = "unverified"
    verification_badge: str = "author_claim"
    popularity_signal: float = 0.0
    authors_list: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
