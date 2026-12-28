#!/usr/bin/env python3
"""Validate curriculum schema/sync, markdown links, and forbidden leakage markers."""

from __future__ import annotations

import json
import re
from pathlib import Path

import jsonschema
from generate_curriculum import expected_outputs, load_curriculum

MARKDOWN_LINK = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
FORBIDDEN_MARKERS = ("/Users/", "/private/tmp/", "sk-你的key", "gho_")


def public_markdown(root: Path) -> list[Path]:
    direct = [root / name for name in ("README.md", "SETUP.md", "CONTRIBUTING.md")]
    nested = list((root / "docs").glob("**/*.md")) + list((root / "labs").glob("**/*.md"))
    return sorted(path for path in direct + nested if path.is_file())


def check_curriculum(root: Path) -> tuple[list[str], int]:
    errors: list[str] = []
    curriculum = load_curriculum(root)
    schema = json.loads((root / "curriculum/lab.schema.json").read_text(encoding="utf-8"))
    try:
        jsonschema.validate(curriculum, schema)
    except jsonschema.ValidationError as exc:
        errors.append(f"schema: {exc.message}")
        return errors, 0

    labs = curriculum["labs"]
    ids = [lab["id"] for lab in labs]
    orders = [lab["order"] for lab in labs]
    if len(ids) != len(set(ids)):
        errors.append("duplicate lab id")
    if len(orders) != len(set(orders)):
        errors.append("duplicate lab order")

    by_id = {lab["id"]: lab for lab in labs}
    for lab in labs:
        for prerequisite in lab["prerequisites"]:
            target = by_id.get(prerequisite)
            if target is None:
                errors.append(f"{lab['id']}: unknown prerequisite {prerequisite}")
            elif target["order"] >= lab["order"]:
                errors.append(f"{lab['id']}: prerequisite {prerequisite} must come first")
        for field in ("references", "eval_targets"):
            for target_path in lab[field]:
                if not (root / target_path).exists():
                    errors.append(f"{lab['id']}: missing {field} path {target_path}")

    outputs = expected_outputs(root)
    for path, expected in outputs.items():
        if not path.is_file():
            errors.append(f"missing generated page {path.relative_to(root)}")
        elif path.read_text(encoding="utf-8") != expected:
            errors.append(f"stale generated page {path.relative_to(root)}")

    actual_lab_pages = set((root / "labs").glob("*/README.md"))
    expected_lab_pages = {p for p in outputs if p != root / "labs/README.md"}
    for orphan in sorted(actual_lab_pages - expected_lab_pages):
        errors.append(f"orphan lab page {orphan.relative_to(root)}")

    return errors, len(labs)


def check_markdown(root: Path) -> tuple[list[str], int]:
    errors: list[str] = []
    readme = (root / "README.md").read_text(encoding="utf-8")
    required = (
        "# Agent Engineering Lab",
        "RunRequest",
        "PASS / FAIL / UNKNOWN / ERROR",
        "uv sync --frozen",
    )
    for marker in required:
        if marker not in readme:
            errors.append(f"README missing marker: {marker}")

    docs = public_markdown(root)
    for path in docs:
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
    return errors, len(docs)


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    curriculum_errors, lab_count = check_curriculum(root)
    doc_errors, doc_count = check_markdown(root)
    errors = curriculum_errors + doc_errors
    if errors:
        for error in errors:
            print(f"docs-check: {error}")
        return 1
    print(f"docs-check: OK ({lab_count} labs in sync, {doc_count} markdown files & links valid)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
