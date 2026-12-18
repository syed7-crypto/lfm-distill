"""Benchmark v2 tool-calling models through a local llama-server."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import Request, urlopen

from prompt_format import render_system_prompt
from tools_catalog import TOOLS_BY_NAME, ToolSpec, validate_tool_arguments

LEGACY_TOOLS = {"read_file", "search_code", "edit_file", "run_tests"}
LEGACY_SYSTEM_PROMPT = (
    "You are a concise, precise local coding agent. "
    "Respond ONLY with a valid JSON object containing two keys: "
    '"thought" (brief reasoning) and "tool_call" (with "name" and "arguments"). '
    "Available tools: read_file, search_code, edit_file, run_tests. "
    "Do not include markdown fences or extra text."
)


def load_rows(path: str | Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def row_tool_name(row: dict[str, Any]) -> str | None:
    tool_call = row.get("tool_call")
    if isinstance(tool_call, dict):
        name = tool_call.get("name")
        return name if isinstance(name, str) else None
    return None


def build_eval_request(row: dict[str, Any]) -> tuple[str, list[dict[str, str]], set[str], bool]:
    """Return (system_prompt, messages, available_tool_names, is_v2)."""
    if row.get("tools"):
        tools = [ToolSpec.model_validate(tool) for tool in row["tools"]]
        system_prompt = render_system_prompt(tools)
        messages = row.get("messages") or [{"role": "user", "content": row["prompt"]}]
        return system_prompt, messages, {tool.name for tool in tools}, True
    return (
        LEGACY_SYSTEM_PROMPT,
        [{"role": "user", "content": row["prompt"]}],
        set(LEGACY_TOOLS),
        False,
    )


def query_model(
    base_url: str,
    system_prompt: str,
    messages: list[dict[str, str]],
    timeout: int = 60,
) -> tuple[str, float, float | None]:
    payload = {
        "messages": [{"role": "system", "content": system_prompt}, *messages],
        "temperature": 0.1,
        "top_k": 50,
        "repeat_penalty": 1.05,
        "max_tokens": 320,
    }
    req = Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    elapsed = time.perf_counter() - t0
    content = data["choices"][0]["message"]["content"]
    tps = data.get("timings", {}).get("predicted_per_second")
    return content, elapsed, tps


def evaluate_output(raw: str, row: dict[str, Any]) -> dict[str, Any]:
    """Score one model output against one eval row."""
    expected_tool = row_tool_name(row)
    result: dict[str, Any] = {
        "valid_json": False,
        "valid_schema": False,
        "tool_match": False,
        "full_args_valid": False,
        "arg_keys_match": False,
        "pred_tool": None,
        "expected_tool": expected_tool,
        "is_abstention": expected_tool is None,
        "is_multi_turn": len(row.get("messages") or []) >= 3,
        "error": None,
    }

    try:
        parsed = json.loads(raw.strip())
    except json.JSONDecodeError as exc:
        result["error"] = f"json_error: {exc.msg}"
        return result
    if not isinstance(parsed, dict):
        result["error"] = "not_a_json_object"
        return result

    is_v2 = bool(row.get("tools"))
    result["valid_json"] = True

    thought = parsed.get("thought")
    tool_call = parsed.get("tool_call")
    response = parsed.get("response")
    schema_error: str | None = None
    is_legacy_2key = (
        is_v2
        and set(parsed) == {"thought", "tool_call"}
        and isinstance(tool_call, dict)
    )

    if is_v2:
        if set(parsed) != {"thought", "tool_call", "response"}:
            if not is_legacy_2key:
                result["error"] = "schema_mismatch: expected thought/tool_call/response"
                return result
            schema_error = "schema_mismatch: legacy 2-key output (missing response)"
        elif tool_call is None:
            if not isinstance(response, str) or not response.strip():
                result["error"] = "schema_mismatch: response required when tool_call is null"
                return result
        elif response is not None:
            result["error"] = "schema_mismatch: response must be null with a tool_call"
            return result
    else:
        if tool_call is None:
            result["error"] = "schema_mismatch: legacy rows require a tool_call"
            return result

    if not isinstance(thought, str) or not thought.strip():
        result["error"] = "schema_mismatch: thought must be a non-empty string"
        return result

    if tool_call is not None:
        if not isinstance(tool_call, dict):
            result["error"] = "schema_mismatch: tool_call must be an object"
            return result
        name = tool_call.get("name")
        arguments = tool_call.get("arguments")
        available = build_eval_request(row)[2]
        if not isinstance(name, str) or name not in available:
            result["error"] = f"schema_mismatch: tool {name!r} is not available"
            return result
        if not isinstance(arguments, dict):
            result["error"] = "schema_mismatch: arguments must be an object"
            return result
        result["pred_tool"] = name
    else:
        name = None
        arguments = None

    result["valid_schema"] = schema_error is None
    result["tool_match"] = result["pred_tool"] == expected_tool

    if name is None:
        result["full_args_valid"] = True
    else:
        spec = TOOLS_BY_NAME.get(name)
        if spec is None:
            result["error"] = f"unknown_tool: {name}"
        else:
            ok, message = validate_tool_arguments(spec, arguments)
            result["full_args_valid"] = ok
            if not ok:
                result["error"] = f"invalid_args: {message}"

    # Legacy arg-key compatibility metric (v1 reports used this name).
    expected_call = row.get("tool_call")
    if isinstance(expected_call, dict) and result["tool_match"]:
        expected_keys = set((expected_call.get("arguments") or {}).keys())
        pred_args = arguments if isinstance(arguments, dict) else {}
        result["arg_keys_match"] = expected_keys.issubset(pred_args.keys()) and all(
            pred_args[key] not in (None, "") for key in expected_keys
        )

    if not result["tool_match"] and result["error"] is None:
        result["error"] = f"wrong_tool: got {result['pred_tool']}, expected {expected_tool}"
    if result["error"] is None and schema_error is not None:
        result["error"] = schema_error

    return result


def _pct(correct: int, total: int) -> float | None:
    return round(100 * correct / total, 1) if total else None


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    rows = load_rows(args.eval_file)
    if args.limit:
        rows = rows[: args.limit]

    total = len(rows)
    if total == 0:
        raise SystemExit(f"No eval rows found in {args.eval_file}")

    counts = Counter()
    per_tool_total: dict[str, int] = defaultdict(int)
    per_tool_correct: dict[str, int] = defaultdict(int)
    abstention_total = 0
    abstention_correct = 0
    multi_turn_total = 0
    multi_turn_correct = 0
    latencies: list[float] = []
    tps_values: list[float] = []
    failures: list[dict[str, Any]] = []

    print(f"Benchmarking '{args.tag}' on {total} rows via {args.url} ...")

    for i, row in enumerate(rows, start=1):
        system_prompt, messages, _, _ = build_eval_request(row)
        try:
            raw, elapsed, tps = query_model(args.url, system_prompt, messages)
        except URLError as exc:
            print(f"\n[ERROR] Could not reach llama-server at {args.url}: {exc}", file=sys.stderr)
            sys.exit(1)

        res = evaluate_output(raw, row)
        latencies.append(elapsed)
        if tps is not None:
            tps_values.append(tps)

        expected_tool = res["expected_tool"]
        tool_key = expected_tool or "null"
        per_tool_total[tool_key] += 1

        for metric in ("valid_json", "valid_schema", "tool_match", "full_args_valid", "arg_keys_match"):
            if res[metric]:
                counts[metric] += 1

        if res["tool_match"]:
            per_tool_correct[tool_key] += 1
        if res["is_abstention"]:
            abstention_total += 1
            if res["tool_match"]:
                abstention_correct += 1
        if res["is_multi_turn"]:
            multi_turn_total += 1
            if res["tool_match"]:
                multi_turn_correct += 1

        if res["error"] and len(failures) < 15:
            failures.append(
                {
                    "index": i,
                    "prompt": str(row.get("prompt", ""))[:120],
                    "expected_tool": expected_tool,
                    "pred_tool": res["pred_tool"],
                    "error": res["error"],
                    "raw_preview": raw[:200],
                }
            )

        if i % 10 == 0 or i == total:
            print(
                f"  [{i:3d}/{total}] JSON: {counts['valid_json']}/{i} | "
                f"Schema: {counts['valid_schema']}/{i} | "
                f"Tool: {counts['tool_match']}/{i} | "
                f"Args: {counts['full_args_valid']}/{i}",
                flush=True,
            )

    summary = {
        "tag": args.tag,
        "eval_file": str(args.eval_file),
        "total": total,
        "valid_json_pct": _pct(counts["valid_json"], total),
        "valid_schema_pct": _pct(counts["valid_schema"], total),
        "tool_accuracy_pct": _pct(counts["tool_match"], total),
        "full_args_valid_pct": _pct(counts["full_args_valid"], total),
        "arg_keys_pct": _pct(counts["arg_keys_match"], total),
        "abstention_accuracy_pct": _pct(abstention_correct, abstention_total),
        "multi_turn_accuracy_pct": _pct(multi_turn_correct, multi_turn_total),
        "abstention_rows": abstention_total,
        "multi_turn_rows": multi_turn_total,
        "avg_latency_s": round(sum(latencies) / total, 2),
        "avg_tps": round(sum(tps_values) / len(tps_values), 1) if tps_values else None,
        "per_tool_accuracy_pct": {
            tool: _pct(per_tool_correct[tool], per_tool_total[tool])
            for tool in sorted(per_tool_total)
        },
        "sample_failures": failures,
    }

    Path(args.out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved report to {args.out}")
    print(
        json.dumps(
            {key: value for key, value in summary.items() if key != "sample_failures"},
            indent=2,
        )
    )
    return summary


def _report_value(report: dict[str, Any], key: str) -> float | None:
    value = report.get(key)
    if value is None and key == "full_args_valid_pct":
        value = report.get("arg_keys_pct")
    return value


def _fmt_pct(value: float | None) -> str:
    return "—" if value is None else f"{value}%"


def _fmt_delta(base: float | None, ft: float | None) -> str:
    if base is None or ft is None:
        return "—"
    diff = ft - base
    sign = "+" if diff >= 0 else ""
    return f"**{sign}{diff:.1f}%**"


def compare_reports(base_path: str, ft_path: str) -> None:
    base = json.loads(Path(base_path).read_text(encoding="utf-8"))
    ft = json.loads(Path(ft_path).read_text(encoding="utf-8"))

    print(f"\n| Metric (n={ft['total']}) | {base['tag']} | {ft['tag']} | Delta |")
    print("| :--- | :---: | :---: | :---: |")
    metrics = [
        ("Valid JSON", "valid_json_pct"),
        ("Valid Schema", "valid_schema_pct"),
        ("Tool Accuracy", "tool_accuracy_pct"),
        ("Full Args Valid", "full_args_valid_pct"),
        ("Abstention Accuracy", "abstention_accuracy_pct"),
        ("Multi-Turn Accuracy", "multi_turn_accuracy_pct"),
        ("Arg Keys Match (legacy)", "arg_keys_pct"),
    ]
    for label, key in metrics:
        base_value = _report_value(base, key)
        ft_value = _report_value(ft, key)
        print(
            f"| {label} | {_fmt_pct(base_value)} | {_fmt_pct(ft_value)} | "
            f"{_fmt_delta(base_value, ft_value)} |"
        )

    if base.get("avg_tps") and ft.get("avg_tps"):
        print(f"| Speed (gen t/s) | {base['avg_tps']} | {ft['avg_tps']} | — |")
    if base.get("avg_latency_s") is not None and ft.get("avg_latency_s") is not None:
        print(f"| Avg Latency (s) | {base['avg_latency_s']} | {ft['avg_latency_s']} | — |")

    print("\nPer-Tool Accuracy:")
    print(f"| Tool | {base['tag']} | {ft['tag']} |")
    print("| :--- | :---: | :---: |")
    base_tools = base.get("per_tool_accuracy_pct", {})
    ft_tools = ft.get("per_tool_accuracy_pct", {})
    for tool in sorted(set(base_tools) | set(ft_tools)):
        print(
            f"| `{tool}` | {_fmt_pct(base_tools.get(tool))} | {_fmt_pct(ft_tools.get(tool))} |"
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Benchmark local GGUF models on v2 eval sets")
    parser.add_argument("--eval-file", default="eval_v2_known.jsonl")
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--tag", default="model")
    parser.add_argument("--out", default="bench_result.json")
    parser.add_argument("--limit", type=int, default=0, help="Run only first N rows (0 = all)")
    parser.add_argument("--compare", nargs=2, metavar=("BASE_JSON", "FT_JSON"))
    args = parser.parse_args(argv)

    if args.compare:
        compare_reports(args.compare[0], args.compare[1])
    else:
        run_benchmark(args)


if __name__ == "__main__":
    main()
