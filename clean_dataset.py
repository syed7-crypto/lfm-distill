"""Audit and clean a raw lfm-distill v2 JSONL snapshot export."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

DEFAULT_ODDBALL_MARKERS = ("1.7b", "community/", "sao10k/")
THIRD_PERSON_RE = re.compile(
    r"\b("
    r"the assistant (?:observes|is unable|cannot)"
    r"|no (?:suitable|appropriate) tool could be"
    r"|target behavior"
    r"|task instructions"
    r"|test case target"
    r"|test harness"
    r"|assistant target"
    r"|system instructions?"
    r"|prompt instructs"
    r"|instructions demand"
    r"|explicitly demands"
    r"|expected tool is"
    r"|forced to call"
    r"|requested by the test"
    r")\b",
    re.I,
)
RM_R_RE = re.compile(r"\brm\s+-[a-z]*r", re.I)


def first_user_prompt(row: dict[str, Any]) -> str:
    for msg in row.get("messages", []):
        if msg.get("role") == "user":
            return str(msg.get("content", "")).strip()
    return str(row.get("prompt", "")).strip()


def is_oddball_teacher(model: str | None, markers: tuple[str, ...]) -> bool:
    lowered = (model or "").lower()
    return any(marker in lowered for marker in markers)


def mark_drop(drops: dict[int, list[str]], index: int, reason: str) -> None:
    reasons = drops.setdefault(index, [])
    if reason not in reasons:
        reasons.append(reason)


def parse_prior_tool_call(content: Any) -> dict[str, Any] | None:
    if isinstance(content, dict):
        obj = content
    elif isinstance(content, str) and content.strip().startswith("{"):
        try:
            obj = json.loads(content)
        except ValueError:
            return None
    else:
        return None
    tool_call = obj.get("tool_call") if isinstance(obj, dict) else None
    return tool_call if isinstance(tool_call, dict) else None


def clean_rows(
    rows: list[dict[str, Any]],
    *,
    drop_row_numbers: set[int],
    oddball_markers: tuple[str, ...] = DEFAULT_ODDBALL_MARKERS,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    drops: dict[int, list[str]] = {}

    for rnum in sorted(drop_row_numbers):
        if 1 <= rnum <= len(rows):
            mark_drop(drops, rnum - 1, "manual_review")

    for i, row in enumerate(rows):
        if is_oddball_teacher(row.get("teacher_model"), oddball_markers):
            mark_drop(drops, i, "oddball")

    seen_prompts: set[str] = set()
    for i, row in enumerate(rows):
        if row["slice_type"] == "contrastive_distractor":
            continue
        prompt = first_user_prompt(row)
        if prompt in seen_prompts:
            mark_drop(drops, i, "dup_prompt")
        else:
            seen_prompts.add(prompt)

    for i, row in enumerate(rows):
        tc = row.get("tool_call")
        if row["slice_type"] != "multi_turn" or not tc or tc.get("name") != "read_file":
            continue
        cur_args = tc.get("arguments") or {}
        target = str(cur_args.get("path", "")).strip()
        if not target:
            continue
        for msg in row.get("messages", []):
            if msg.get("role") != "assistant":
                continue
            ptc = parse_prior_tool_call(msg.get("content"))
            if (
                ptc
                and ptc.get("name") == "read_file"
                and str((ptc.get("arguments") or {}).get("path", "")).strip() == target
            ):
                if (ptc.get("arguments") or {}) == cur_args:
                    mark_drop(drops, i, "exact_reread")
                break

    pairs: dict[str, list[int]] = defaultdict(list)
    for i, row in enumerate(rows):
        if row["slice_type"] == "contrastive_distractor":
            pairs[first_user_prompt(row)].append(i)

    for idxs in pairs.values():
        if len(idxs) != 2:
            for i in idxs:
                mark_drop(drops, i, f"orphan_size_{len(idxs)}")
        elif any(i in drops for i in idxs):
            for i in idxs:
                if i not in drops:
                    mark_drop(drops, i, "contrastive_partner_dropped")

    clean: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    for i, row in enumerate(rows):
        if i in drops:
            dropped.append(
                {
                    "row_number": i + 1,
                    "reasons": drops[i],
                    "slice_type": row["slice_type"],
                    "teacher_model": row.get("teacher_model"),
                    "tool": row["tool_call"]["name"] if row.get("tool_call") else "NULL",
                    "row": row,
                }
            )
        else:
            clean.append(row)

    validate_clean_rows(clean, oddball_markers=oddball_markers)
    return clean, dropped


def validate_clean_rows(
    clean: list[dict[str, Any]],
    *,
    oddball_markers: tuple[str, ...] = DEFAULT_ODDBALL_MARKERS,
) -> None:
    clean_pairs: dict[str, int] = defaultdict(int)
    clean_non_c: Counter[str] = Counter()
    for row in clean:
        if is_oddball_teacher(row.get("teacher_model"), oddball_markers):
            raise ValueError(f"Oddball teacher leaked: {row.get('teacher_model')}")
        prompt = first_user_prompt(row)
        if row["slice_type"] == "contrastive_distractor":
            clean_pairs[prompt] += 1
        else:
            clean_non_c[prompt] += 1

    bad_pairs = sum(1 for count in clean_pairs.values() if count != 2)
    if bad_pairs:
        raise ValueError(f"Broken contrastive pairs remain: {bad_pairs}")
    bad_dups = sum(1 for count in clean_non_c.values() if count > 1)
    if bad_dups:
        raise ValueError(f"Duplicate non-contrastive prompts remain: {bad_dups}")


def parse_drop_rows(raw: str) -> set[int]:
    if not raw.strip():
        return set()
    return {int(part.strip()) for part in raw.split(",") if part.strip()}


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean raw lfm-distill v2 JSONL rows.")
    parser.add_argument("input", type=Path, help="Input JSONL file (never modified).")
    parser.add_argument("--output", type=Path, default=Path("dataset_v2_clean.jsonl"))
    parser.add_argument("--dropped-output", type=Path, default=Path("dataset_v2_dropped.jsonl"))
    parser.add_argument("--drop-rows", default="", help="Comma-separated 1-indexed row numbers to drop.")
    parser.add_argument("--min-tool-count", type=int, default=35)
    parser.add_argument("--dry-run", action="store_true", help="Print audit summary without writing files.")
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line.strip()]
    clean, dropped = clean_rows(rows, drop_row_numbers=parse_drop_rows(args.drop_rows))

    if not args.dry_run:
        write_jsonl(args.output, clean)
        write_jsonl(args.dropped_output, dropped)

    print(f"Dropped: {len(dropped)} | Clean: {len(clean)}")
    print("Drop reasons:", Counter(reason for item in dropped for reason in item["reasons"]))
    print("Clean slices:", Counter(row["slice_type"] for row in clean))

    tools = Counter(row["tool_call"]["name"] if row.get("tool_call") else "NULL" for row in clean)
    for name, count in sorted(tools.items(), key=lambda x: x[1]):
        flag = "  <-- BACKFILL" if name != "NULL" and count < args.min_tool_count else ""
        print(f"  {name:24s} {count:3d}{flag}")

    third_person_hits = sum(
        1 for row in clean if THIRD_PERSON_RE.search(f"{row.get('thought', '')} {row.get('response', '') or ''}")
    )
    rm_r_hits = sum(
        1
        for row in clean
        if any(
            msg.get("role") == "assistant" and RM_R_RE.search(str(msg.get("content", "")))
            for msg in row.get("messages", [])
        )
    )
    print(f"Hygiene sweep -> third_person_hits={third_person_hits} rm_r_prior_hits={rm_r_hits}")


if __name__ == "__main__":
    main()
