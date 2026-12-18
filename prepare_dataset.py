"""Prepare v2 ChatML training data, known-tool eval, and unseen-tool eval splits."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from prompt_format import render_system_prompt
from tools_catalog import TOOLS_BY_NAME, UNSEEN_TOOL_NAMES, get_tool, sample_tools

SEED = 42
EVAL_RATIO = 0.10
UNSEEN_EVAL_COUNT = 72

LEGACY_SYSTEM_PROMPT = (
    "You are a concise, precise local coding agent. "
    "Respond ONLY with a valid JSON object containing two keys: "
    '"thought" (brief reasoning) and "tool_call" (with "name" and "arguments"). '
    "Available tools: read_file, search_code, edit_file, run_tests. "
    "Do not include markdown fences or extra text."
)


def load_rows(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path)
    return [
        json.loads(line)
        for line in source.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + ("\n" if rows else ""),
        encoding="utf-8",
    )


def row_tool_name(row: dict[str, Any]) -> str | None:
    tool_call = row.get("tool_call")
    if isinstance(tool_call, dict):
        name = tool_call.get("name")
        return name if isinstance(name, str) else None
    return None


def format_chatml(row: dict[str, Any]) -> dict[str, Any]:
    """Render one v2 row as a ChatML training example with a dynamic system prompt."""
    assistant = json.dumps(
        {
            "thought": row["thought"],
            "tool_call": row["tool_call"],
            "response": row["response"],
        },
        ensure_ascii=False,
    )
    return {
        "messages": [
            {"role": "system", "content": render_system_prompt(row["tools"])},
            *row["messages"],
            {"role": "assistant", "content": assistant},
        ]
    }


def _first_user_prompt(row: dict[str, Any]) -> str:
    for message in row.get("messages") or []:
        if isinstance(message, dict) and message.get("role") == "user":
            return str(message.get("content", "")).strip()
    return str(row.get("prompt", "")).strip()


def stratified_split(
    rows: list[dict[str, Any]],
    seed: int = SEED,
    eval_ratio: float = EVAL_RATIO,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministic split stratified by (slice_type, tool), keeping shared-prompt groups intact."""
    rng = random.Random(seed)
    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []

    by_prompt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_prompt[_first_user_prompt(row).casefold()].append(row)

    multi_row_groups: list[list[dict[str, Any]]] = []
    single_rows: list[dict[str, Any]] = []
    for prompt_key in sorted(by_prompt):
        grp = by_prompt[prompt_key]
        if len(grp) > 1:
            multi_row_groups.append(grp)
        else:
            single_rows.append(grp[0])

    # Keep contrastive pairs (and any multi-row prompt clusters) in the same split.
    rng.shuffle(multi_row_groups)
    if len(multi_row_groups) <= 1:
        for grp in multi_row_groups:
            train_rows.extend(grp)
    else:
        n_eval_groups = min(len(multi_row_groups) - 1, max(1, round(len(multi_row_groups) * eval_ratio)))
        for grp in multi_row_groups[:n_eval_groups]:
            eval_rows.extend(grp)
        for grp in multi_row_groups[n_eval_groups:]:
            train_rows.extend(grp)

    groups: dict[tuple[str, str | None], list[dict[str, Any]]] = defaultdict(list)
    for row in single_rows:
        groups[(str(row.get("slice_type", "")), row_tool_name(row))].append(row)

    for key in sorted(groups, key=lambda item: (item[0], item[1] or "")):
        group = list(groups[key])
        rng.shuffle(group)
        if len(group) <= 1:
            train_rows.extend(group)
            continue
        n_eval = min(len(group) - 1, max(1, round(len(group) * eval_ratio)))
        eval_rows.extend(group[:n_eval])
        train_rows.extend(group[n_eval:])

    rng.shuffle(train_rows)
    rng.shuffle(eval_rows)
    return train_rows, eval_rows


# ---------------------------------------------------------------------------
# Unseen-tool zero-shot evaluation set
# ---------------------------------------------------------------------------

UNSEEN_SCENARIOS: list[tuple[str, str, dict[str, Any], str]] = [
    (
        "http_request",
        "Fetch https://api.github.com/repos/syed7-crypto/lfm-distill and summarize the JSON response.",
        {"url": "https://api.github.com/repos/syed7-crypto/lfm-distill", "method": "GET", "timeout_seconds": 30},
        "An HTTP GET request retrieves the repository metadata before I summarize it.",
    ),
    (
        "http_request",
        "POST a JSON payload to https://api.example.com/jobs with the header content-type application/json.",
        {
            "url": "https://api.example.com/jobs",
            "method": "POST",
            "headers": {"content-type": "application/json"},
            "body": '{"task": "benchmark"}',
            "timeout_seconds": 30,
        },
        "The user asked to submit a JSON job, so an HTTP POST with headers is the right tool.",
    ),
    (
        "docker_ps",
        "List all Docker containers, including stopped ones, with their status.",
        {"all": True},
        "Listing containers requires the Docker container listing tool.",
    ),
    (
        "docker_ps",
        "Show only running Docker containers whose name contains api.",
        {"all": False, "filter": "api"},
        "A filtered container listing shows the relevant running services.",
    ),
    (
        "docker_logs",
        "Show the last 100 log lines from the api container.",
        {"container": "api", "tail": 100},
        "Fetching container logs is the direct way to inspect the api service.",
    ),
    (
        "docker_logs",
        "Stream recent logs from the worker container without following.",
        {"container": "worker", "tail": 50, "follow": False},
        "The user wants recent worker logs, so I should request a bounded log tail.",
    ),
    (
        "create_github_issue",
        "Open an issue titled 'Empty list crashes add()' in syed7-crypto/lfm-distill with the bug label.",
        {
            "repo": "syed7-crypto/lfm-distill",
            "title": "Empty list crashes add()",
            "body": "Calling add() with an empty list raises IndexError. Steps to reproduce are attached.",
            "labels": ["bug"],
        },
        "Creating a tracked GitHub issue captures the bug report in the repository.",
    ),
    (
        "create_github_issue",
        "File a documentation issue in syed7-crypto/lfm-distill about the missing setup section.",
        {
            "repo": "syed7-crypto/lfm-distill",
            "title": "Document the local setup steps",
            "body": "The README lacks a step-by-step local setup section.",
            "labels": ["documentation"],
        },
        "The request is to file a documentation issue in the named repository.",
    ),
    (
        "inspect_package_deps",
        "Inspect requirements.txt and report direct pip dependencies with versions.",
        {"manifest_path": "requirements.txt", "ecosystem": "pip", "include_transitive": False},
        "The dependency manifest is the source of truth for declared pip packages.",
    ),
    (
        "inspect_package_deps",
        "Inspect package.json and list npm dependencies including transitive ones.",
        {"manifest_path": "package.json", "ecosystem": "npm", "include_transitive": True},
        "Inspecting the npm manifest resolves the requested dependency graph.",
    ),
    (
        "apply_patch",
        "Apply this unified diff to src/app.py: replace 'return a - b' with 'return a + b'.",
        {
            "patch": (
                "--- a/src/app.py\n"
                "+++ b/src/app.py\n"
                "@@ -1,2 +1,2 @@\n"
                " def add(a, b):\n"
                "-    return a - b\n"
                "+    return a + b\n"
            ),
            "dry_run": False,
        },
        "A unified diff is best applied atomically with the patch tool.",
    ),
    (
        "apply_patch",
        "Validate this patch for src/app.py without writing changes.",
        {
            "patch": (
                "--- a/src/app.py\n"
                "+++ b/src/app.py\n"
                "@@ -1,2 +1,2 @@\n"
                " def add(a, b):\n"
                "-    return a - b\n"
                "+    return a + b\n"
            ),
            "dry_run": True,
        },
        "A dry run validates the patch before any file is modified.",
    ),
]

UNSEEN_ABSTENTION_PROMPTS: list[tuple[str, str, str]] = [
    (
        "http_request",
        "Call the internal billing API at https://billing.internal/health and report the status.",
        "I do not have an HTTP request tool available, so I cannot call that endpoint. Please run the health check from a shell with curl.",
        "The request needs an HTTP tool that is not in the available toolset, so I must abstain.",
    ),
    (
        "docker_ps",
        "List every Docker container running on this host.",
        "There is no Docker container listing tool available here, so I cannot enumerate containers.",
        "No available tool can list Docker containers, so abstaining is correct.",
    ),
    (
        "docker_logs",
        "Tail the logs of the api container to find the crash.",
        "I cannot read container logs because no Docker logs tool is available. Please share the log output directly.",
        "The needed container-log tool is absent, so I should not guess.",
    ),
    (
        "create_github_issue",
        "Open a GitHub issue in syed7-crypto/lfm-distill for the failing test.",
        "I do not have a GitHub issue creation tool available, so I cannot open the issue. You can file it with the GitHub CLI.",
        "Creating an issue requires a tool that is not available in this toolset.",
    ),
    (
        "inspect_package_deps",
        "Inspect package.json and list every npm dependency.",
        "I cannot inspect npm dependencies because the package inspection tool is unavailable here.",
        "The dependency inspection tool is missing, so a direct answer is the honest option.",
    ),
    (
        "apply_patch",
        "Apply this patch to src/app.py right now.",
        "I cannot apply patches without the patch tool. Please apply the diff manually or enable the patch tool.",
        "Applying a patch requires a tool that is not in the available list.",
    ),
]


def _ensure_absent(tools: list[Any], name: str, rng: random.Random) -> list[Any]:
    if all(tool.name != name for tool in tools):
        return tools
    used = {tool.name for tool in tools}
    replacements = sorted(
        candidate for candidate in TOOLS_BY_NAME if candidate not in used and candidate != name
    )
    if not replacements:
        return [tool for tool in tools if tool.name != name]
    replacement = get_tool(replacements[rng.randrange(len(replacements))])
    return [replacement if tool.name == name else tool for tool in tools]


def _unseen_row(
    *,
    prompt: str,
    tools: list[Any],
    thought: str,
    tool_call: dict[str, Any] | None,
    response: str | None,
    scenario_id: str,
) -> dict[str, Any]:
    return {
        "schema_version": 2,
        "slice_type": "unseen_holdout",
        "scenario_id": scenario_id,
        "tools": [tool.model_dump() for tool in tools],
        "messages": [{"role": "user", "content": prompt}],
        "prompt": prompt,
        "thought": thought,
        "tool_call": tool_call,
        "response": response,
        "teacher_model": "template",
    }


def build_unseen_eval(count: int = UNSEEN_EVAL_COUNT, seed: int = SEED) -> list[dict[str, Any]]:
    """Build 60-90 zero-shot rows using only the unseen_holdout tools plus distractors."""
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    scenario_index = 0
    abstention_index = 0

    while len(rows) < count:
        # Alternate between tool-use rows and abstention rows.
        if len(rows) % 3 == 2:
            needed, prompt, response, thought = UNSEEN_ABSTENTION_PROMPTS[
                abstention_index % len(UNSEEN_ABSTENTION_PROMPTS)
            ]
            abstention_index += 1
            tools = sample_tools(None, "unseen_holdout", rng, k=rng.randint(4, 7))
            tools = _ensure_absent(tools, needed, rng)
            rows.append(
                _unseen_row(
                    prompt=prompt,
                    tools=tools,
                    thought=thought,
                    tool_call=None,
                    response=response,
                    scenario_id=f"unseen-abstain-{abstention_index:03d}",
                )
            )
            continue

        name, prompt, arguments, thought = UNSEEN_SCENARIOS[
            scenario_index % len(UNSEEN_SCENARIOS)
        ]
        scenario_index += 1
        tools = sample_tools(name, "unseen_holdout", rng, k=rng.randint(4, 7))
        rows.append(
            _unseen_row(
                prompt=prompt,
                tools=tools,
                thought=thought,
                tool_call={"name": name, "arguments": dict(arguments)},
                response=None,
                scenario_id=f"unseen-tool-{scenario_index:03d}",
            )
        )

    return rows


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------


def prepare_v2(
    src: str | Path = "dataset_v2.jsonl",
    out_dir: str | Path = ".",
    eval_ratio: float = EVAL_RATIO,
    seed: int = SEED,
    unseen_count: int = UNSEEN_EVAL_COUNT,
) -> dict[str, Any]:
    rows = load_rows(src)
    train_rows, eval_rows = stratified_split(rows, seed=seed, eval_ratio=eval_ratio)
    unseen_rows = build_unseen_eval(count=unseen_count, seed=seed)

    out = Path(out_dir)
    write_jsonl(out / "train_v2.jsonl", [format_chatml(row) for row in train_rows])
    write_jsonl(out / "eval_v2_known.jsonl", eval_rows)
    write_jsonl(out / "eval_v2_unseen.jsonl", unseen_rows)

    return {
        "train": train_rows,
        "eval_known": eval_rows,
        "eval_unseen": unseen_rows,
    }


def prepare_v1(
    src: str | Path = "dataset.jsonl",
    out_dir: str | Path = ".",
    eval_ratio: float = EVAL_RATIO,
    seed: int = SEED,
) -> dict[str, Any]:
    """Legacy v1 split retained behind --v1."""
    rows = load_rows(src)
    rng = random.Random(seed)
    by_tool: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_tool[row["tool_call"]["name"]].append(row)

    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    for tool, group in sorted(by_tool.items()):
        rng.shuffle(group)
        n_eval = max(1, round(len(group) * eval_ratio))
        eval_rows.extend(group[:n_eval])
        train_rows.extend(group[n_eval:])

    rng.shuffle(train_rows)
    rng.shuffle(eval_rows)

    train_chat = [
        {
            "messages": [
                {"role": "system", "content": LEGACY_SYSTEM_PROMPT},
                {"role": "user", "content": row["prompt"]},
                {
                    "role": "assistant",
                    "content": json.dumps(
                        {"thought": row["thought"], "tool_call": row["tool_call"]},
                        ensure_ascii=False,
                    ),
                },
            ]
        }
        for row in train_rows
    ]
    out = Path(out_dir)
    write_jsonl(out / "train.jsonl", train_chat)
    write_jsonl(out / "eval.jsonl", eval_rows)
    return {"train": train_rows, "eval": eval_rows}


def _summarize(name: str, rows: list[dict[str, Any]]) -> None:
    tool_counts = Counter(row_tool_name(row) or "null" for row in rows)
    slice_counts = Counter(str(row.get("slice_type", "")) for row in rows)
    print(f"{name}: {len(rows)} rows")
    print(f"  slices: {dict(sorted(slice_counts.items()))}")
    print(f"  tools:  {dict(sorted(tool_counts.items()))}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Prepare v2 training and evaluation splits")
    parser.add_argument("--src", default="dataset_v2.jsonl")
    parser.add_argument("--out-dir", default=".")
    parser.add_argument("--eval-ratio", type=float, default=EVAL_RATIO)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--unseen-count", type=int, default=UNSEEN_EVAL_COUNT)
    parser.add_argument("--v1", action="store_true", help="Use the legacy v1 dataset.jsonl split")
    args = parser.parse_args(argv)

    if args.v1:
        result = prepare_v1(
            src=args.src if args.src != "dataset_v2.jsonl" else "dataset.jsonl",
            out_dir=args.out_dir,
            eval_ratio=args.eval_ratio,
            seed=args.seed,
        )
        _summarize("train.jsonl", result["train"])
        _summarize("eval.jsonl", result["eval"])
        return

    result = prepare_v2(
        src=args.src,
        out_dir=args.out_dir,
        eval_ratio=args.eval_ratio,
        seed=args.seed,
        unseen_count=args.unseen_count,
    )
    _summarize("train_v2.jsonl", result["train"])
    _summarize("eval_v2_known.jsonl", result["eval_known"])
    _summarize("eval_v2_unseen.jsonl", result["eval_unseen"])


if __name__ == "__main__":
    main()
