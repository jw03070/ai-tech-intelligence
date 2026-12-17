"""Unit & API tests for Group A Features: Frontier Tracker, Notion API Publish, Author Tracker, Desk Queue & Local STT."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from apps.api.config import Settings
from apps.api.db import db_session
from apps.api.main import create_app
from apps.api.seed_taxonomy import init_and_seed
from apps.api.services.author_tracker import parse_author_works_payload, parse_openalex_author_candidates
from apps.api.services.commute_and_portfolio import publish_document_to_notion_api, transcribe_local_audio_bytes
from workers.seeds.loader import seed_all_curriculum


@pytest.fixture()
def seeded_app(tmp_path: Path) -> tuple[Path, TestClient]:
    db_file = tmp_path / "group_a_test.db"
    init_and_seed(db_file)
    seed_all_curriculum(db_file)
    app = create_app(db_path=db_file, enable_lifespan=False)
    return db_file, TestClient(app)


def test_a2_frontier_model_tracker_links_to_study_topics(seeded_app: tuple[Path, TestClient]) -> None:
    _, client = seeded_app
    resp = client.get("/api/v1/frontier-models")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total"] >= 5
    slugs = {m["slug"] for m in data["models"]}
    assert "deepseek-v3-r1" in slugs
    assert "qwen3-series" in slugs
    ds = next(m for m in data["models"] if m["slug"] == "deepseek-v3-r1")
    assert any(t["topic_slug"] == "attention-gqa-mla-rope" and t["module_code"] == "C2" for t in ds["techniques"])


def test_a3_notion_api_publish_enforces_class_c_and_publishes_blocks(seeded_app: tuple[Path, TestClient], tmp_path: Path) -> None:
    db_file, client = seeded_app
    with db_session(db_file) as conn:
        doc_id = int(conn.execute("SELECT id FROM study_documents LIMIT 1").fetchone()["id"])

    # 1. Missing human verification -> 403
    r_denied = client.post(
        "/api/v1/portfolio/publish-notion",
        json={
            "document_id": doc_id,
            "personal_commentary": "직접 수식과 코드를 로컬에서 검증했습니다.",
            "human_verified_confirmed": False,
        },
    )
    assert r_denied.status_code == 403

    # 2. Missing NOTION_TOKEN -> transparent 400
    r_no_token = client.post(
        "/api/v1/portfolio/publish-notion",
        json={
            "document_id": doc_id,
            "personal_commentary": "직접 수식과 코드를 로컬에서 검증했습니다.",
            "human_verified_confirmed": True,
        },
    )
    assert r_no_token.status_code == 400
    assert "NOTION_TOKEN" in r_no_token.json()["detail"]

    # 3. With valid token + mocked Notion HTTP 200 -> succeeds and records publication
    captured_payload: dict = {}

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        assert request.url == httpx.URL("https://api.notion.com/v1/pages")
        assert request.headers["Authorization"] == "Bearer secret_test_token"
        assert request.headers["Notion-Version"] == "2022-06-28"
        captured_payload["body"] = request.read().decode("utf-8")
        return httpx.Response(
            200,
            json={"id": "notion-page-1234", "url": "https://www.notion.so/notion-page-1234"},
        )

    mock_client = httpx.Client(transport=httpx.MockTransport(_mock_handler))
    cfg = Settings(
        data_dir=tmp_path / "data",
        sqlite_db_path=db_file,
        notion_token="secret_test_token",
        notion_portfolio_parent_page_id="parent-page-999",
    )
    with db_session(db_file) as conn:
        pub = publish_document_to_notion_api(
            conn,
            document_id=doc_id,
            personal_commentary="직접 수식과 코드를 로컬에서 재현 검증 완료했습니다.",
            human_verified_confirmed=True,
            reproduced_experiment=True,
            settings=cfg,
            client=mock_client,
        )
    assert pub["status"] == "published_to_notion"
    assert pub["notion_page_id"] == "notion-page-1234"
    assert pub["blocks_published"] > 0
    assert "parent-page-999" in captured_payload["body"]


def test_a4_author_tracker_disambiguation_and_crud(seeded_app: tuple[Path, TestClient]) -> None:
    _, client = seeded_app
    cands = parse_openalex_author_candidates(
        {
            "results": [
                {
                    "id": "https://openalex.org/A5023888391",
                    "display_name": "Tri Dao",
                    "orcid": "https://orcid.org/0000-0001-2345-6789",
                    "works_count": 65,
                    "cited_by_count": 19500,
                    "last_known_institutions": [{"display_name": "Princeton University"}],
                    "topics": [{"display_name": "FlashAttention"}, {"display_name": "State Space Models"}],
                }
            ]
        }
    )
    assert len(cands) == 1
    assert cands[0]["openalex_author_id"] == "A5023888391"
    assert cands[0]["orcid"] == "0000-0001-2345-6789"

    r_add = client.post("/api/v1/authors", json=cands[0])
    assert r_add.status_code == 200
    author_id = r_add.json()["author"]["id"]

    r_list = client.get("/api/v1/authors")
    assert r_list.status_code == 200
    assert r_list.json()["total"] == 1
    assert r_list.json()["authors"][0]["openalex_author_id"] == "A5023888391"

    works = parse_author_works_payload(
        {
            "results": [
                {
                    "id": "https://openalex.org/W44001122",
                    "title": "FlashAttention-3: Fast and Accurate Attention with Asynchrony",
                    "publication_year": 2025,
                    "publication_date": "2025-02-01",
                    "cited_by_count": 310,
                    "primary_location": {
                        "landing_page_url": "https://arxiv.org/abs/2407.08608",
                        "source": {"display_name": "NeurIPS", "type": "conference"},
                    },
                    "authorships": [{"author": {"display_name": "Tri Dao"}}],
                }
            ]
        },
        author_name="Tri Dao",
    )
    assert len(works) == 1
    assert works[0].publication_status == "accepted"
    assert works[0].canonical_key == "arxiv:2407.08608"

    r_del = client.delete(f"/api/v1/authors/{author_id}")
    assert r_del.status_code == 200
    assert client.get("/api/v1/authors").json()["total"] == 0


def test_a5_saved_for_desk_queue_and_local_stt_status(seeded_app: tuple[Path, TestClient]) -> None:
    _, client = seeded_app
    r_save = client.post(
        "/api/v1/learning/desk-queue",
        json={"topic_slug": "attention-gqa-mla-rope", "level": 3, "note_ko": "MLA 행렬 흡수 수식 복습"},
    )
    assert r_save.status_code == 200
    task_id = r_save.json()["item"]["id"]

    r_list = client.get("/api/v1/learning/desk-queue")
    assert r_list.status_code == 200
    assert r_list.json()["total"] == 1
    assert r_list.json()["items"][0]["topic_slug"] == "attention-gqa-mla-rope"

    r_done = client.post(f"/api/v1/learning/desk-queue/{task_id}/done")
    assert r_done.status_code == 200
    assert client.get("/api/v1/learning/desk-queue").json()["total"] == 0

    stt_res = transcribe_local_audio_bytes(b"RIFF....", filename="sample.wav")
    assert stt_res["status"] in ("ok", "engine_not_installed")


def test_c1_c3_36_topics_quality_gates_and_static_cloud_mirror(seeded_app: tuple[Path, TestClient], tmp_path: Path) -> None:
    import json

    from scripts.export_static_mirror import build_static_mirror_snapshot

    db_file, client = seeded_app
    with db_session(db_file) as conn:
        topics_cnt = int(conn.execute("SELECT COUNT(*) AS c FROM tech_topics").fetchone()["c"])
        docs_cnt = int(conn.execute("SELECT COUNT(*) AS c FROM study_documents").fetchone()["c"])
        failed_gates = int(conn.execute("SELECT COUNT(*) AS c FROM document_versions WHERE gates_passed = 0").fetchone()["c"])
        foundations_cnt = int(conn.execute("SELECT COUNT(*) AS c FROM tech_topics WHERE domain_code = 'Foundations'").fetchone()["c"])
        hw_cnt = int(conn.execute("SELECT COUNT(*) AS c FROM tech_topics WHERE domain_code = 'AI_Hardware'").fetchone()["c"])
        assert topics_cnt == 36
        assert foundations_cnt == 4
        assert hw_cnt == 4
        assert docs_cnt >= 108
        assert failed_gates == 0

        mirror_dir = tmp_path / "mirror"
        res = build_static_mirror_snapshot(conn, output_dir=mirror_dir)
        assert res["status"] == "exported"
        assert res["topics_count"] == 36
        assert res["personal_data_included"] is False
        assert (mirror_dir / "index.html").is_file()
        snap = json.loads((mirror_dir / "atlas-snapshot.json").read_text(encoding="utf-8"))
        assert snap["adr_0005_personal_data_stripped"] is True
        assert "assessments" not in snap
        assert "skill_states" not in snap

    r_api = client.post("/api/v1/portfolio/build-static-mirror")
    assert r_api.status_code == 200
    assert r_api.json()["topics_count"] == 36


def test_b1_provider_status_and_tier2_drainer(seeded_app: tuple[Path, TestClient]) -> None:
    import asyncio

    from apps.api.config import Settings
    from workers.agents.analyst import drain_queued_radar_tier2
    from workers.agents.providers import LLMRouter, MockLLMProvider, get_active_provider_status

    db_file, client = seeded_app

    # 1. Health & Dashboard expose non-secret boolean provider status
    r_health = client.get("/api/v1/health")
    assert r_health.status_code == 200
    p_status = r_health.json()["provider_status"]
    assert "gemini_free_api_configured" in p_status
    assert "primary_active_provider" in p_status
    assert p_status["hard_cost_cap_usd"] == 0.0

    # 2. When no live provider is configured, drainer skips cleanly with zero queue spam
    empty_cfg = Settings(
        _env_file=None,
        gemini_cli_bin="nonexistent-gemini-cli-xyz",
        codex_cli_bin="nonexistent-codex-cli-xyz",
        gemini_free_api_key="",
    )
    assert get_active_provider_status(empty_cfg)["has_live_provider"] is False
    skip_res = asyncio.run(drain_queued_radar_tier2(max_items=2, db_path=db_file, settings=empty_cfg))
    assert skip_res["skipped"] is True
    assert skip_res["reason"] == "no_live_provider_configured"

    # 3. With an active provider, drainer analyzes queued high-importance radar item into SQLite
    with db_session(db_file) as conn:
        conn.execute(
            """
            INSERT INTO radar_items (
                canonical_key, item_type, title, primary_url, authors_or_org,
                published_at, updated_at, collected_at, publication_status, verification_badge,
                rule_score, importance_score, reliability_score, summary_ko, analysis_state
            ) VALUES (
                'arxiv:2601.99999', 'paper', 'Test Quantized MLA Serving', 'https://arxiv.org/abs/2601.99999', 'Test Lab',
                '2026-12-17T00:00:00+00:00', '2026-12-17T00:00:00+00:00', '2026-12-17T00:00:00+00:00',
                'preprint', 'author_claim', 88.0, 88.0, 75.0, '초기 요약', 'queued'
            )
            """
        )

    mock_provider = MockLLMProvider(
        canned_responses={
            "analyze_radar": {
                "summary_ko": "FP8 양자화 기반 MLA 서빙을 통해 KV 캐시 메모리 대역폭을 크게 절감한 연구입니다.",
                "problem_solved": "장문맥 디코딩 시 HBM 대역폭 포화 병목을 완화합니다.",
                "core_mechanism": "잠재 KV 투영 행렬을 FP8 블록 단위로 양자화하여 캐시 크기를 압축합니다.",
                "experiment_conditions": "H100 8-GPU 환경, 64K 컨텍스트 길이 기준 벤치마크.",
                "limitations": "저자 프리프린트 기준이며 독립 재현이 필요합니다.",
                "evidence_label": "author_claim",
                "source_locator": "Abstract & Section 3",
                "matched_topic_slugs": ["attention-gqa-mla-rope"],
            }
        }
    )
    router = LLMRouter(providers=[mock_provider], settings=empty_cfg, db_path=db_file)
    drain_res = asyncio.run(drain_queued_radar_tier2(max_items=1, router=router, db_path=db_file, settings=empty_cfg))
    assert drain_res["skipped"] is False
    assert drain_res["analyzed"] == 1
    assert drain_res["items"][0]["status"] == "succeeded"

    with db_session(db_file) as conn:
        row = conn.execute(
            "SELECT analysis_state, summary_ko FROM radar_items WHERE canonical_key = 'arxiv:2601.99999'"
        ).fetchone()
        assert row["analysis_state"] == "analyzed"
        assert "FP8" in row["summary_ko"]
