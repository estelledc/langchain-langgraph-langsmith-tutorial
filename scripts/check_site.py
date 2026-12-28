#!/usr/bin/env python3
"""Validate V2 documentation structure, forbidden markers, and relative links."""

from __future__ import annotations

import re
from pathlib import Path

MARKDOWN_LINK = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
FORBIDDEN_MARKERS = ("/Users/", "/private/tmp/", "sk-你的key", "gho_")


def public_markdown(root: Path) -> list[Path]:
    direct = [root / name for name in ("README.md", "SETUP.md", "CONTRIBUTING.md")]
    nested = list((root / "docs").glob("**/*.md")) + list((root / "labs").glob("**/*.md"))
    return sorted(path for path in direct + nested if path.is_file())


def check_source(root: Path) -> list[str]:
    errors: list[str] = []
    readme = (root / "README.md").read_text(encoding="utf-8")
    required = (
        "# Agent Engineering Lab",
        "RunRequest",
        "PASS / FAIL / UNKNOWN / ERROR",
        "v1-legacy",
        "uv sync --frozen",
    )
    for marker in required:
        if marker not in readme:
            errors.append(f"README missing marker: {marker}")
    for stale in ("4 周、16 篇，从", "langchain-community==1.0.4        #"):
        if stale in readme:
            errors.append(f"README retained stale V1 claim: {stale}")

    lab_pages = sorted((root / "labs").glob("*/README.md"))
    if len(lab_pages) != 25:
        errors.append(f"expected 25 lab pages, found {len(lab_pages)}")

    for path in public_markdown(root):
        text = path.read_text(encoding="utf-8")
        if text.startswith("---\n"):
            errors.append(f"{path.relative_to(root)} must not contain Jekyll front matter")
        for marker in FORBIDDEN_MARKERS:
            if marker in text:
                errors.append(f"{path.relative_to(root)} exposes forbidden marker {marker}")
        for match in MARKDOWN_LINK.finditer(text):
            target = match.group(1).strip().split("#", maxsplit=1)[0]
            if not target or target.startswith(("http://", "https://", "mailto:", "/")):
                continue
            if "{{" in target or "}}" in target:
                continue
            resolved = (path.parent / target).resolve()
            if not resolved.exists():
                errors.append(f"{path.relative_to(root)} broken link: {target}")
    return errors


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    errors = check_source(root)
    if errors:
        for error in errors:
            print(f"docs: {error}")
        return 1
    print("docs: OK (25 lab pages, links and markers valid)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
