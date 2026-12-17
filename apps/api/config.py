"""Application configuration and $0 cost invariant enforcement (ADR-0002, ADR-0005)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "AI Tech Atlas"
    app_env: str = "development"
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    web_port: int = 3000

    data_dir: Path = Field(default=REPO_ROOT / "data")
    sqlite_db_path: Path = Field(default=REPO_ROOT / "data" / "platform.db")
    drafts_dir: Path = Field(default=REPO_ROOT / "knowledge" / "drafts")
    public_knowledge_dir: Path = Field(default=REPO_ROOT / "knowledge" / "public")
    audio_cache_dir: Path = Field(default=REPO_ROOT / "data" / "audio")
    task_queue_dir: Path = Field(default=REPO_ROOT / "data" / "queues" / "pending_tasks")

    # ADR-0002 Hard $0 Cost Guardrail
    hard_cost_cap_usd: float = 0.0
    rule_score_threshold: int = 65
    max_auto_jobs_per_hour: int = 3
    max_auto_jobs_per_5h_window: int = 5
    max_auto_jobs_per_day: int = 11

    llm_provider_chain: str = "gemini_cli,codex_cli,gemini_free_api,workspace_queue"
    gemini_cli_bin: str = "gemini"
    codex_cli_bin: str = "codex"
    gemini_free_api_key: str = ""

    # Tier 1 Collectors
    github_public_token: str = ""
    arxiv_categories: str = "cs.CL,cs.LG,cs.AI,cs.AR,cs.DC,cs.DB,cs.IR"
    catchup_max_lookback_days: int = 7
    scheduler_enabled: bool = True

    # Commute Audio (ADR-0003)
    edge_tts_voice_ko: str = "ko-KR-HyunsuMultilingualNeural"
    edge_tts_voice_en: str = "en-US-AndrewMultilingualNeural"
    edge_tts_rate: str = "+0%"

    # External Assistant / MCP Auth Tokens (ADR-0003)
    atlas_read_token: str = "local-dev-read-token"
    atlas_write_token: str = "local-dev-write-token"
    atlas_admin_token: str = "local-dev-admin-token"

    # Phase 6 Portfolio
    notion_token: str = ""
    notion_portfolio_parent_page_id: str = ""

    @field_validator("hard_cost_cap_usd")
    @classmethod
    def enforce_zero_cost_cap(cls, v: float) -> float:
        if v != 0.0:
            raise ValueError(
                "ADR-0002 Violation: HARD_COST_CAP_USD must be strictly 0.0 unless an ADR update is approved."
            )
        return v

    def ensure_local_dirs(self) -> None:
        for path in (
            self.data_dir,
            self.sqlite_db_path.parent,
            self.drafts_dir,
            self.public_knowledge_dir,
            self.audio_cache_dir,
            self.task_queue_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_local_dirs()
    return settings
