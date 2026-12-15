"""ADR-0005 Public Monorepo Security Boundary Checker.

Run standalone or via Git pre-commit hook to guarantee that:
1. Local private data (`data/`), unreviewed AI drafts (`knowledge/drafts/`),
   environment files (`.env*` except `.env.example`), SQLite DBs, audio caches,
   and auth files are NEVER staged for Git commits.
2. No common API key / token patterns appear in staged text files.
3. Every Markdown document inside `knowledge/public/` (except `README.md`)
   contains explicit Class-C human verification metadata:
   `visibility: public_verified` and `human_verified: true`.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

FORBIDDEN_PATH_PREFIXES = (
    "data/",
    "knowledge/drafts/",
    "knowledge/private/",
    ".codex/",
    ".gemini/",
)

FORBIDDEN_FILENAME_PATTERNS = (
    re.compile(r"(^|/)\.env(\..+)?$"),
    re.compile(r"\.(db|db-wal|db-shm|sqlite|sqlite3)$", re.IGNORECASE),
    re.compile(r"\.(pem|key)$", re.IGNORECASE),
    re.compile(r"(secret|credentials|auth).*\.json$", re.IGNORECASE),
)

ALLOWED_EXACT_PATHS = {
    ".env.example",
}

SECRET_CONTENT_PATTERNS = (
    ("OpenAI Key", re.compile(r"\bsk-[A-Za-z0-9_-]{24,}\b")),
    ("GitHub PAT", re.compile(r"\b(ghp|github_pat)_[A-Za-z0-9_]{20,}\b")),
    ("Google API Key", re.compile(r"\bAIza[0-9A-Za-z_-]{33}\b")),
    ("Notion Secret", re.compile(r"\b(secret|ntn)_[A-Za-z0-9]{24,}\b")),
    ("Private Key Block", re.compile(r"-----BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY-----")),
)


def normalize_rel(path_str: str) -> str:
    return path_str.replace("\\", "/").lstrip("./")


def get_staged_files(repo_root: Path) -> list[str]:
    result = subprocess.run(
        ["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        return []
    return [normalize_rel(line.strip()) for line in result.stdout.splitlines() if line.strip()]


def validate_public_note(file_path: Path) -> list[str]:
    errors: list[str] = []
    if file_path.name.lower() == "readme.md":
        return errors
    content = file_path.read_text(encoding="utf-8", errors="replace")
    if not content.startswith("---"):
        errors.append(f"[Class C Violation] {file_path}: Missing YAML frontmatter.")
        return errors
    parts = content.split("---", 2)
    if len(parts) < 3:
        errors.append(f"[Class C Violation] {file_path}: Malformed YAML frontmatter.")
        return errors
    frontmatter = parts[1]
    if not re.search(r"^\s*visibility\s*:\s*['\"]?public_verified['\"]?\s*$", frontmatter, re.MULTILINE):
        errors.append(
            f"[Class C Violation] {file_path}: Must declare `visibility: public_verified` after human review."
        )
    if not re.search(r"^\s*human_verified\s*:\s*true\s*$", frontmatter, re.MULTILINE):
        errors.append(
            f"[Class C Violation] {file_path}: Must declare `human_verified: true` after human review."
        )
    return errors


def check_paths(repo_root: Path, rel_paths: list[str]) -> list[str]:
    errors: list[str] = []
    for rel in rel_paths:
        norm = normalize_rel(rel)
        if norm in ALLOWED_EXACT_PATHS:
            continue
        for prefix in FORBIDDEN_PATH_PREFIXES:
            if norm.startswith(prefix):
                errors.append(f"[Forbidden Private Path] '{norm}' must never be committed (ADR-0005).")
        for pat in FORBIDDEN_FILENAME_PATTERNS:
            if pat.search(norm):
                errors.append(f"[Forbidden Sensitive File] '{norm}' matches blocked filename pattern.")

        full_path = repo_root / norm
        if not full_path.is_file():
            continue

        if norm.startswith("knowledge/public/") and norm.endswith(".md"):
            errors.extend(validate_public_note(full_path))

        # Scan text files up to 2MB for accidental secret literals
        if full_path.stat().st_size <= 2 * 1024 * 1024:
            try:
                text = full_path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            for label, secret_re in SECRET_CONTENT_PATTERNS:
                if secret_re.search(text):
                    errors.append(f"[Secret Detected: {label}] Found in '{norm}'.")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate ADR-0005 public/private repository boundaries.")
    parser.add_argument("--paths", nargs="*", help="Explicit relative paths to check (for testing).")
    parser.add_argument("--all-public", action="store_true", help="Also scan all files in knowledge/public/.")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    targets = [normalize_rel(p) for p in args.paths] if args.paths is not None else get_staged_files(repo_root)

    if args.all_public:
        pub_dir = repo_root / "knowledge" / "public"
        if pub_dir.exists():
            for md in pub_dir.rglob("*.md"):
                rel = normalize_rel(str(md.relative_to(repo_root)))
                if rel not in targets:
                    targets.append(rel)

    errors = check_paths(repo_root, targets)
    if errors:
        print("ADR-0005 PUBLIC BOUNDARY CHECK FAILED:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(f"ADR-0005 boundary check passed ({len(targets)} file(s) inspected).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
