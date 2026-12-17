"""B-3 Verification Helper: Verify official Notion API token & parent page connection."""

from __future__ import annotations

import sys
from pathlib import Path

import httpx

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from apps.api.config import Settings  # noqa: E402
from apps.api.services.commute_and_portfolio import normalize_notion_page_id  # noqa: E402


def main() -> int:
    cfg = Settings()
    token = (cfg.notion_token or "").strip()
    page_id = normalize_notion_page_id(cfg.notion_portfolio_parent_page_id or "")

    print(f"[B-3 Status] notion_token_configured={bool(token)}")
    print(f"[B-3 Status] normalized_parent_page_id={page_id or '(empty)'}")

    if not token or not page_id:
        print("[FAIL] .env에 NOTION_TOKEN과 NOTION_PORTFOLIO_PARENT_PAGE_ID를 먼저 설정하세요.")
        return 1

    headers = {
        "Authorization": f"Bearer {token}",
        "Notion-Version": "2022-06-28",
    }
    with httpx.Client(timeout=15.0) as client:
        me = client.get("https://api.notion.com/v1/users/me", headers=headers)
        if me.status_code != 200:
            print(f"[FAIL] Notion 토큰 인증 실패 (HTTP {me.status_code}): {me.text[:220]}")
            return 1
        bot_name = me.json().get("name") or "Notion Integration"
        print(f"[OK] Notion Integration 인증 성공: {bot_name}")

        page = client.get(f"https://api.notion.com/v1/pages/{page_id}", headers=headers)
        if page.status_code == 404:
            print(
                "[FAIL] 상위 페이지에 접근할 수 없습니다 (HTTP 404).\n"
                "  -> Notion에서 해당 페이지를 열고 우측 상단 `...` -> `연결 (Connections)` -> "
                f"`{bot_name}`을 추가해 주세요!"
            )
            return 2
        if page.status_code != 200:
            print(f"[FAIL] 상위 페이지 조회 실패 (HTTP {page.status_code}): {page.text[:220]}")
            return 1

        page_url = page.json().get("url") or ""
        print(f"[OK] 상위 페이지 연결 확인 완료: {page_url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
