"""Deep audit for cleaned lfm-distill v2 JSONL rows (zero API calls)."""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from pydantic import ValidationError

from clean_dataset import (
    RM_R_RE,
    THIRD_PERSON_RE,
    first_user_prompt,
    parse_prior_tool_call,
)
from generate_data import META_LEAK_MARKERS, TrainingRowV2
from prompt_format import render_system_prompt
from tools_catalog import TRAIN_TOOL_NAMES


def row_tool_name(row: dict) -> str:
    tc = row.get("tool_call")
    return tc["name"] if isinstance(tc, dict) and tc.get("name") else "NULL"


def main() -> None:
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "dataset_v2_clean.jsonl")
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"File: {path} | Total rows: {len(rows)}\n")

    print("=== Slice Counts ===")
    for k, v in sorted(Counter(r.get("slice_type", "?") for r in rows).items()):
        print(f"  {k:24s} {v}")

    print("\n=== Teacher Models (check for weak/template rows!) ===")
    for model, count in Counter(r.get("teacher_model") or "MISSING" for r in rows).most_common():
        print(f"  {count:4d}  {model}")

    issues: dict[str, list[int]] = defaultdict(list)
    approx_tokens: list[tuple[int, int]] = []
    pairs: dict[str, list[dict]] = defaultdict(list)

    for idx, row in enumerate(rows, start=1):
        try:
            TrainingRowV2.model_validate(row)
        except ValidationError as exc:
            msg = exc.errors()[0]["msg"][:80]
            issues[f"schema: {msg}"].append(idx)

        msg_text = "\n".join(str(m.get("content", "")) for m in row.get("messages", [])).casefold()
        for marker in META_LEAK_MARKERS:
            if marker in msg_text:
                issues[f"meta_leak_msg: {marker}"].append(idx)
                break

        thought = str(row.get("thought", ""))
        resp = str(row.get("response") or "")
        if len(thought.strip()) < 20:
            issues["short_thought_<20chars"].append(idx)
        if THIRD_PERSON_RE.search(f"{thought} {resp}"):
            issues["third_person"].append(idx)
        if any(m.get("role") == "assistant" and RM_R_RE.search(str(m.get("content", ""))) for m in row.get("messages", [])):
            issues["rm_r_prior"].append(idx)

        tc = row.get("tool_call")
        if row.get("slice_type") == "multi_turn" and isinstance(tc, dict):
            for m in row.get("messages", []):
                if m.get("role") == "assistant":
                    ptc = parse_prior_tool_call(m.get("content"))
                    if ptc and ptc == tc:
                        issues[f"exact_repeat_call: {tc.get('name')}"].append(idx)
                    break

        if row.get("slice_type") == "contrastive_distractor":
            pairs[first_user_prompt(row)].append(row)

        if row.get("tools"):
            sys_prompt = render_system_prompt(row["tools"])
            assistant = json.dumps(
                {"thought": row.get("thought"), "tool_call": tc, "response": row.get("response")},
                ensure_ascii=False,
            )
            full_chars = len(sys_prompt) + sum(len(str(m.get("content", ""))) for m in row.get("messages", [])) + len(assistant)
            # ~3.5 chars/token is conservative for JSON-heavy ChatML prompts.
            approx_tokens.append((round(full_chars / 3.5), idx))

    print("\n=== Validation & Hygiene Issues ===")
    if not issues:
        print("  None found!")
    for reason, idxs in sorted(issues.items(), key=lambda x: -len(x[1])):
        print(f"  {len(idxs):4d}  {reason}  (sample rows: {idxs[:8]})")

    bad_pairs = sum(1 for grp in pairs.values() if len(grp) != 2)
    same_toolset_pairs = sum(
        1 for grp in pairs.values()
        if len(grp) == 2
        and sorted(t["name"] for t in grp[0]["tools"]) == sorted(t["name"] for t in grp[1]["tools"])
    )
    same_target_pairs = sum(
        1 for grp in pairs.values()
        if len(grp) == 2 and row_tool_name(grp[0]) == row_tool_name(grp[1])
    )
    print(f"\n=== Contrastive Pairs ({len(pairs)} prompts) ===")
    print(f"  size != 2: {bad_pairs} | identical toolsets: {same_toolset_pairs} | same target tool: {same_target_pairs}")

    print("\n=== Tool Counts (train_eval catalog = 20 tools) ===")
    tool_counts = Counter(row_tool_name(r) for r in rows)
    for name in sorted(set(TRAIN_TOOL_NAMES) | set(tool_counts)):
        c = tool_counts.get(name, 0)
        flag = "  <-- LOW" if name != "NULL" and c < 35 else ""
        print(f"  {name:24s} {c:4d}{flag}")

    approx_tokens.sort()
    n = len(approx_tokens)
    if n:
        p50 = approx_tokens[int(n * 0.50)][0]
        p95 = approx_tokens[int(n * 0.95)][0]
        over_1024 = sum(1 for t, _ in approx_tokens if t > 1024)
        over_1536 = sum(1 for t, _ in approx_tokens if t > 1536)
        over_2048 = sum(1 for t, _ in approx_tokens if t > 2048)
        print(f"\n=== Approx Token Lengths (~3.5 chars/tok; verify w/ tokenizer in Colab) ===")
        print(f"  p50={p50} | p95={p95} | max={approx_tokens[-1][0]} (row {approx_tokens[-1][1]})")
        print(f"  >1024: {over_1024} | >1536: {over_1536} | >2048: {over_2048}")


if __name__ == "__main__":
    main()