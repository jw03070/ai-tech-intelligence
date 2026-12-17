"""Unit tests for Tier 1 Top-Tier AI Conference Accepted List Collectors (0 LLM Cost)."""

from __future__ import annotations

from workers.collectors.conferences import (
    OFFICIAL_CONFERENCE_FEEDS,
    parse_official_conference_accepted_json,
    parse_openalex_proceedings_works,
)


def test_parse_official_conference_accepted_json_prioritizes_llm_orals() -> None:
    feed = OFFICIAL_CONFERENCE_FEEDS[0]  # NeurIPS 2026
    payload = {
        "results": [
            {
                "id": 101,
                "name": "Soil Moisture Modeling in Semi-Arid Regions",
                "eventtype": "Poster",
                "decision": "Accept (poster)",
                "paper_url": "https://openreview.net/forum?id=soil1",
                "authors": [{"fullname": "Alice", "institution": "Agro Lab"}],
                "abstract": "Hydrology simulation over desert soil.",
            },
            {
                "id": 202,
                "name": "KV Cache Compression via Multi-Head Latent Attention for Long-Context LLMs",
                "eventtype": "Oral",
                "decision": "Accept (oral)",
                "paper_url": "https://openreview.net/forum?id=mla2026",
                "virtualsite_url": "/virtual/2026/oral/202",
                "authors": [
                    {"fullname": "Jane Researcher", "institution": "MIT"},
                    {"fullname": "Bob Systems", "institution": "Stanford"},
                ],
                "abstract": "We reduce KV cache memory by 88% in Transformer inference using latent projections.",
                "starttime": "2026-12-03T10:00:00-08:00",
            },
        ]
    }
    items = parse_official_conference_accepted_json(payload, feed=feed, max_items=5)
    assert len(items) == 1
    item = items[0]
    assert item.venue == "NeurIPS 2026 (Oral)"
    assert item.publication_status == "accepted"
    assert item.verification_badge == "verified_fact"
    assert item.url == "https://openreview.net/forum?id=mla2026"
    assert "Jane Researcher (MIT)" in item.authors_or_org


def test_parse_openalex_proceedings_works_sets_verified_venue() -> None:
    payload = {
        "results": [
            {
                "id": "https://openalex.org/W999999",
                "title": "Agentic Retrieval-Augmented Reasoning for Long Documents",
                "publication_year": 2025,
                "publication_date": "2025-07-28",
                "cited_by_count": 42,
                "doi": "https://doi.org/10.18653/v1/2025.acl-long.123",
                "primary_location": {
                    "landing_page_url": "https://aclanthology.org/2025.acl-long.123/",
                    "pdf_url": "https://aclanthology.org/2025.acl-long.123.pdf",
                },
                "authorships": [{"author": {"display_name": "Kim Researcher"}}],
                "abstract_inverted_index": {"Retrieval": [0], "augmented": [1], "reasoning": [2]},
            }
        ]
    }
    items = parse_openalex_proceedings_works(payload, venue_short="ACL")
    assert len(items) == 1
    item = items[0]
    assert item.venue == "ACL 2025"
    assert item.publication_status == "accepted"
    assert item.verification_badge == "verified_fact"
    assert item.canonical_key == "doi:10.18653/v1/2025.acl-long.123"
    assert "Retrieval augmented reasoning" in item.raw_summary
