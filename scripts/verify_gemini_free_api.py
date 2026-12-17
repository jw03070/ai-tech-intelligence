"""B-1 Verification Helper: Live $0 smoke test for GeminiFreeAPIProvider (ADR-0002)."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from apps.api.config import Settings  # noqa: E402
from workers.agents.analyst import drain_queued_radar_tier2  # noqa: E402
from workers.agents.providers import (  # noqa: E402
    GeminiFreeAPIProvider,
    ProviderError,
    ProviderUnavailableError,
    QuotaExhaustedError,
    get_active_provider_status,
)


class SmokeTestResponse(BaseModel):
    ok: bool
    summary_ko: str = Field(min_length=5)


async def run_verification(drain_one: bool = False) -> int:
    settings = Settings()
    status = get_active_provider_status(settings)
    print(f"[B-1 Status] hard_cost_cap_usd={status['hard_cost_cap_usd']} (strict $0 guard)")
    print(f"[B-1 Status] primary_active_provider={status['primary_active_provider']}")
    print(f"[B-1 Status] gemini_free_api_configured={status['gemini_free_api_configured']}")

    if not status["gemini_free_api_configured"]:
        print("[FAIL] GEMINI_FREE_API_KEY is empty in .env. Paste your Google AI Studio key into .env first.")
        return 1

    provider = GeminiFreeAPIProvider(settings=settings)
    try:
        res = await provider.generate_structured(
            task_type="b1_smoke_test",
            system_prompt="Return a short Korean confirmation that the $0 Gemini Free API connection works.",
            user_payload={"topic": "AI Tech Atlas B-1 connection test"},
            response_schema=SmokeTestResponse,
        )
        print(f"[OK] Gemini Free API (gemini-2.5-flash) responded cleanly: ok={res.ok}, summary_ko={res.summary_ko}")
    except QuotaExhaustedError as exc:
        print(f"[WARN] Free-tier rate limit reached (429): {exc}")
        return 2
    except (ProviderUnavailableError, ProviderError) as exc:
        print(f"[FAIL] Gemini Free API call failed: {exc}")
        return 1

    if drain_one:
        print("[B-1 Live] Running Tier-2 analysis on 1 top queued radar item...")
        drain_result = await drain_queued_radar_tier2(max_items=1, settings=settings)
        print(f"[B-1 Live] analyzed={drain_result.get('analyzed')} items={drain_result.get('items')}")

    return 0


def main() -> int:
    drain_one = "--drain-one" in sys.argv
    return asyncio.run(run_verification(drain_one=drain_one))


if __name__ == "__main__":
    raise SystemExit(main())
