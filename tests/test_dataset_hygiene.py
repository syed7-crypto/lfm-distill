from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest


def record_fingerprint(row: dict[str, object]) -> str:
    canonical = json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def deduplicate_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    seen: set[str] = set()
    unique: list[dict[str, object]] = []
    for row in rows:
        digest = record_fingerprint(row)
        if digest not in seen:
            seen.add(digest)
            unique.append(row)
    return unique


def test_deduplicate_rows_preserves_order_and_drops_duplicates() -> None:
    rows: list[dict[str, object]] = [
        {"tool": "read_file", "path": "src/app.py"},
        {"tool": "search_code", "query": "def main"},
        {"tool": "read_file", "path": "src/app.py"},
        {"tool": "run_tests", "command": "pytest -q"},
        {"tool": "edit_file", "path": "src/app.py"},
    ]
    result = deduplicate_rows(rows)
    assert len(result) == 4
    assert [r["tool"] for r in result] == ["read_file", "search_code", "run_tests", "edit_file"]


def test_fingerprint_is_key_order_independent() -> None:
    first = {"tool": "edit_file", "path": "README.md", "line": 10}
    second = {"line": 10, "path": "README.md", "tool": "edit_file"}
    assert record_fingerprint(first) == record_fingerprint(second)


def test_dataset_jsonl_if_present_is_valid_and_unique() -> None:
    dataset_path = Path(__file__).resolve().parent.parent / "dataset.jsonl"
    if not dataset_path.exists():
        pytest.skip("dataset.jsonl not present in working tree")

    lines = [line.strip() for line in dataset_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    parsed = [json.loads(line) for line in lines]
    assert all(isinstance(item, dict) for item in parsed)
    assert len(deduplicate_rows(parsed)) == len(parsed)
