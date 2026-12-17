"""Idempotent loader for Wave 1 & Wave 2 Study Curriculum (24 Topics) & Question Banks."""

from __future__ import annotations

import importlib
from pathlib import Path

from apps.api.db import db_session, rebuild_fts_indexes
from apps.api.services.study_service import upsert_question_seed, upsert_study_document_seed

TRACK_MODULES = (
    "workers.seeds.track_basic",
    "workers.seeds.track_core",
    "workers.seeds.track_apps",
    "workers.seeds.track_systems",
    "workers.seeds.wave2_core",
    "workers.seeds.wave2_apps",
    "workers.seeds.track_foundations_hw",
    "workers.seeds.lv1_visual_guides",
)


def seed_all_curriculum(db_path: Path | None = None) -> dict[str, int]:
    docs_loaded = 0
    questions_loaded = 0
    tracks_loaded = 0

    with db_session(db_path) as conn:
        for mod_name in TRACK_MODULES:
            try:
                mod = importlib.import_module(mod_name)
            except ModuleNotFoundError:
                continue
            tracks_loaded += 1
            for doc in getattr(mod, "DOCS", []):
                upsert_study_document_seed(conn, doc)
                docs_loaded += 1
            for q in getattr(mod, "QUESTIONS", []):
                upsert_question_seed(conn, q)
                questions_loaded += 1
        rebuild_fts_indexes(conn)

    return {
        "tracks_loaded": tracks_loaded,
        "documents_loaded": docs_loaded,
        "questions_loaded": questions_loaded,
    }


def seed_wave1_curriculum(db_path: Path | None = None) -> dict[str, int]:
    """Backward-compatible alias loading the full 24-topic Wave 1 + Wave 2 curriculum."""
    return seed_all_curriculum(db_path)
