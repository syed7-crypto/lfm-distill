import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

VALID_TOOLS = {"read_file", "search_code", "edit_file", "run_tests"}

SYSTEM_PROMPT = (
    "You are a concise, precise local coding agent. "
    "Respond ONLY with a valid JSON object containing two keys: "
    '"thought" (brief reasoning) and "tool_call" (with "name" and "arguments"). '
    "Available tools: read_file, search_code, edit_file, run_tests. "
    "Do not include markdown fences or extra text."
)


def query_model(base_url: str, prompt: str, timeout: int = 60) -> tuple[str, float, float | None]:
    payload = {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.1,
        "top_k": 50,
        "repeat_penalty": 1.05,
        "max_tokens": 256,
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


def evaluate_output(raw: str, expected: dict) -> dict:
    result = {
        "valid_json": False,
        "valid_schema": False,
        "tool_match": False,
        "arg_keys_match": False,
        "pred_tool": None,
        "expected_tool": expected["tool_call"]["name"],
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

    result["valid_json"] = True

    thought = parsed.get("thought")
    tool_call = parsed.get("tool_call")
    if (
        not isinstance(thought, str)
        or not thought.strip()
        or not isinstance(tool_call, dict)
        or tool_call.get("name") not in VALID_TOOLS
        or not isinstance(tool_call.get("arguments"), dict)
    ):
        result["error"] = "schema_mismatch"
        return result

    result["valid_schema"] = True
    result["pred_tool"] = tool_call["name"]

    if tool_call["name"] == expected["tool_call"]["name"]:
        result["tool_match"] = True
        exp_keys = set(expected["tool_call"]["arguments"].keys())
        pred_args = tool_call["arguments"]
        if exp_keys.issubset(pred_args.keys()) and all(
            pred_args[k] not in (None, "") for k in exp_keys
        ):
            result["arg_keys_match"] = True
        else:
            result["error"] = f"arg_keys_mismatch: got {sorted(pred_args.keys())}, expected {sorted(exp_keys)}"
    else:
        result["error"] = f"wrong_tool: got {tool_call['name']}, expected {expected['tool_call']['name']}"

    return result


def run_benchmark(args: argparse.Namespace) -> None:
    rows = [
        json.loads(line)
        for line in Path(args.eval_file).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit:
        rows = rows[: args.limit]

    total = len(rows)
    counts = Counter()
    per_tool_total: dict[str, int] = defaultdict(int)
    per_tool_correct: dict[str, int] = defaultdict(int)
    latencies: list[float] = []
    tps_values: list[float] = []
    failures: list[dict] = []

    print(f"Benchmarking '{args.tag}' on {total} rows via {args.url} ...")

    for i, row in enumerate(rows, start=1):
        try:
            raw, elapsed, tps = query_model(args.url, row["prompt"])
        except URLError as exc:
            print(f"\n[ERROR] Could not reach llama-server at {args.url}: {exc}", file=sys.stderr)
            sys.exit(1)

        res = evaluate_output(raw, row)
        latencies.append(elapsed)
        if tps is not None:
            tps_values.append(tps)

        exp_tool = res["expected_tool"]
        per_tool_total[exp_tool] += 1

        if res["valid_json"]:
            counts["valid_json"] += 1
        if res["valid_schema"]:
            counts["valid_schema"] += 1
        if res["tool_match"]:
            counts["tool_match"] += 1
            per_tool_correct[exp_tool] += 1
        if res["arg_keys_match"]:
            counts["arg_keys_match"] += 1

        if res["error"] and len(failures) < 15:
            failures.append({
                "index": i,
                "prompt": row["prompt"][:120],
                "expected_tool": exp_tool,
                "error": res["error"],
                "raw_preview": raw[:200],
            })

        if i % 10 == 0 or i == total:
            print(
                f"  [{i:3d}/{total}] JSON: {counts['valid_json']}/{i} | "
                f"Schema: {counts['valid_schema']}/{i} | "
                f"Tool: {counts['tool_match']}/{i} | "
                f"Args: {counts['arg_keys_match']}/{i}",
                flush=True,
            )

    summary = {
        "tag": args.tag,
        "total": total,
        "valid_json_pct": round(100 * counts["valid_json"] / total, 1),
        "valid_schema_pct": round(100 * counts["valid_schema"] / total, 1),
        "tool_accuracy_pct": round(100 * counts["tool_match"] / total, 1),
        "arg_keys_pct": round(100 * counts["arg_keys_match"] / total, 1),
        "avg_latency_s": round(sum(latencies) / total, 2),
        "avg_tps": round(sum(tps_values) / len(tps_values), 1) if tps_values else None,
        "per_tool_accuracy_pct": {
            tool: round(100 * per_tool_correct[tool] / per_tool_total[tool], 1)
            for tool in sorted(per_tool_total)
        },
        "sample_failures": failures,
    }

    Path(args.out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved report to {args.out}")
    print(json.dumps({k: v for k, v in summary.items() if k != "sample_failures"}, indent=2))


def compare_reports(base_path: str, ft_path: str) -> None:
    base = json.loads(Path(base_path).read_text(encoding="utf-8"))
    ft = json.loads(Path(ft_path).read_text(encoding="utf-8"))

    def delta(key: str) -> str:
        diff = ft[key] - base[key]
        sign = "+" if diff >= 0 else ""
        return f"{sign}{diff:.1f}%"

    print(f"\n| Metric (n={ft['total']}) | {base['tag']} | {ft['tag']} | Delta |")
    print("| :--- | :---: | :---: | :---: |")
    for label, key in [
        ("Valid JSON", "valid_json_pct"),
        ("Valid Schema", "valid_schema_pct"),
        ("Tool Accuracy", "tool_accuracy_pct"),
        ("Arg Keys Match", "arg_keys_pct"),
    ]:
        print(f"| {label} | {base[key]}% | {ft[key]}% | **{delta(key)}** |")

    if base.get("avg_tps") and ft.get("avg_tps"):
        print(f"| Speed (gen t/s) | {base['avg_tps']} | {ft['avg_tps']} | — |")

    print("\nPer-Tool Accuracy:")
    print(f"| Tool | {base['tag']} | {ft['tag']} |")
    print("| :--- | :---: | :---: |")
    for tool in sorted(ft["per_tool_accuracy_pct"]):
        b_val = base["per_tool_accuracy_pct"].get(tool, 0.0)
        f_val = ft["per_tool_accuracy_pct"][tool]
        print(f"| `{tool}` | {b_val}% | {f_val}% |")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark local GGUF models on eval.jsonl")
    parser.add_argument("--eval-file", default="eval.jsonl")
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--tag", default="model")
    parser.add_argument("--out", default="bench_result.json")
    parser.add_argument("--limit", type=int, default=0, help="Run only first N rows (0 = all)")
    parser.add_argument("--compare", nargs=2, metavar=("BASE_JSON", "FT_JSON"))
    args = parser.parse_args()

    if args.compare:
        compare_reports(args.compare[0], args.compare[1])
    else:
        run_benchmark(args)


if __name__ == "__main__":
    main()