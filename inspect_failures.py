"""Inspect benchmark failure reports and replay specific eval rows against llama-server.

Examples:
    # Summarize error buckets and weakest tools from saved benchmark reports
    python inspect_failures.py bench_v2_known.json bench_v2_unseen.json

    # Replay 1-based eval rows directly against llama-server with finish_reason & token counts
    python inspect_failures.py --replay eval_v2_unseen.jsonl --indices 2 35

    # Compare unconstrained output vs. JSON Schema constrained decoding on nested-arg rows
    python inspect_failures.py --replay eval_v2_unseen.jsonl --indices 2 38 --json-schema
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time
import urllib.error
import urllib.request

V2_RESPONSE_FORMAT: dict = {
    "type": "json_schema",
    "json_schema": {
        "name": "tool_call_v2",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["thought", "tool_call", "response"],
            "properties": {
                "thought": {"type": "string"},
                "tool_call": {
                    "anyOf": [
                        {"type": "null"},
                        {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["name", "arguments"],
                            "properties": {
                                "name": {"type": "string"},
                                "arguments": {"type": "object"},
                            },
                        },
                    ]
                },
                "response": {
                    "anyOf": [
                        {"type": "null"},
                        {"type": "string"},
                    ]
                },
            },
        },
    },
}


def summarize_report(path: Path, show_samples: int = 10) -> None:
    if not path.exists():
        print(f"[error] Report not found: {path}", file=sys.stderr)
        return

    data = json.loads(path.read_text(encoding="utf-8"))
    tag = data.get("tag", path.stem)
    eval_file = data.get("eval_file", "?")
    total = data.get("total", 0)
    abs_rows = data.get("abstention_rows") or 0
    tool_pct = data.get("tool_accuracy_pct")
    abs_pct = data.get("abstention_accuracy_pct")

    print(f"\n=== {path.name} ({tag} | {eval_file} | n={total}) ===")
    print(
        f"JSON: {data.get('valid_json_pct')}% | "
        f"Schema: {data.get('valid_schema_pct')}% | "
        f"Tool: {tool_pct}% | "
        f"Full Args: {data.get('full_args_valid_pct')}%"
    )
    print(
        f"Abstention: {abs_pct}% ({abs_rows} rows) | "
        f"Multi-turn: {data.get('multi_turn_accuracy_pct')}% ({data.get('multi_turn_rows') or 0} rows) | "
        f"Latency: {data.get('avg_latency_s')}s ({data.get('avg_tps')} t/s)"
    )

    if total and abs_rows and isinstance(tool_pct, (int, float)) and isinstance(abs_pct, (int, float)):
        non_abs_rows = total - abs_rows
        if non_abs_rows > 0:
            est_total_correct = round((tool_pct / 100.0) * total)
            est_abs_correct = round((abs_pct / 100.0) * abs_rows)
            non_abs_pct = (est_total_correct - est_abs_correct) / non_abs_rows * 100.0
            print(f"Estimated non-abstention tool accuracy: {non_abs_pct:.1f}% ({non_abs_rows} rows)")

    per_tool = data.get("per_tool_accuracy_pct") or {}
    if per_tool:
        weakest = sorted(per_tool.items(), key=lambda kv: (kv[1], kv[0]))
        below_90 = [(k, v) for k, v in weakest if v < 90.0]
        if below_90:
            formatted = ", ".join(f"{name}={score:.1f}%" for name, score in below_90)
            print(f"Tools < 90%: {formatted}")
        else:
            print("All tools >= 90%.")

    failures = data.get("sample_failures") or []
    if not failures:
        print("No sample_failures recorded.")
        return

    buckets = Counter((f.get("error") or "unknown").split(":", 1)[0] for f in failures)
    print(f"Sample failure buckets ({len(failures)} recorded): {dict(buckets)}")
    for item in failures[:show_samples]:
        idx = item.get("index")
        exp = item.get("expected_tool")
        pred = item.get("pred_tool")
        err = item.get("error")
        print(f"  #{idx}: expected={exp!r} got={pred!r} | {err}")


def _build_messages(row: dict) -> list[dict[str, str]]:
    try:
        import benchmark  # type: ignore

        parts = benchmark.build_eval_request(row)
        system_prompt, messages = parts[0], list(parts[1])
        if system_prompt and not (messages and messages[0].get("role") == "system"):
            return [{"role": "system", "content": system_prompt}, *messages]
        return messages
    except Exception:
        msgs = row.get("messages")
        if isinstance(msgs, list) and msgs:
            if msgs[-1].get("role") == "assistant":
                return msgs[:-1]
            return msgs
        raise


def _check_json_status(raw: str) -> str:
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        opens = raw.count("{")
        closes = raw.count("}")
        return f"INVALID JSON ({exc.msg} at pos {exc.pos}; raw braces {{={opens} }}={closes})"

    if not isinstance(parsed, dict):
        return f"VALID JSON (non-object: {type(parsed).__name__})"

    keys = sorted(parsed.keys())
    tool_call = parsed.get("tool_call")
    tool_name = tool_call.get("name") if isinstance(tool_call, dict) else None
    return f"VALID JSON | keys={keys} | tool={tool_name!r}"


def replay_rows(
    eval_path: Path,
    indices: list[int],
    scheme: str,
    host: str,
    port: int,
    max_tokens: int,
    temperature: float,
    use_json_schema: bool,
    timeout: int,
) -> None:
    if not eval_path.exists():
        print(f"[error] Eval file not found: {eval_path}", file=sys.stderr)
        return

    rows = [
        json.loads(line)
        for line in eval_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    endpoint = f"{scheme}://{host}:{port}/v1/chat/completions"

    for idx in indices:
        if idx < 1 or idx > len(rows):
            print(f"\n[skip] {eval_path.name} #{idx} out of range (1..{len(rows)})")
            continue

        row = rows[idx - 1]
        messages = _build_messages(row)
        payload: dict = {
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if use_json_schema:
            payload["response_format"] = V2_RESPONSE_FORMAT

        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            print(f"\n[error] Failed calling {endpoint} for #{idx}: {exc}", file=sys.stderr)
            return
        latency = time.perf_counter() - t0

        choice = body["choices"][0]
        raw = choice["message"].get("content") or ""
        finish = choice.get("finish_reason")
        comp_toks = (body.get("usage") or {}).get("completion_tokens")
        mode = "json_schema" if use_json_schema else "unconstrained"

        print(
            f"\n=== {eval_path.name} #{idx} [{mode}] "
            f"(finish={finish}, toks={comp_toks}, len={len(raw)} chars, lat={latency:.1f}s) ==="
        )
        print(f"Parse: {_check_json_status(raw)}")
        print(raw)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect lfm-distill benchmark reports and replay failing eval rows."
    )
    parser.add_argument(
        "reports",
        nargs="*",
        type=Path,
        help="Path(s) to bench_*.json report files to summarize.",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=10,
        help="Max sample failures to print per report (default: 10).",
    )
    parser.add_argument(
        "--replay",
        type=Path,
        help="Eval JSONL file to replay rows from against llama-server.",
    )
    parser.add_argument(
        "--indices",
        nargs="+",
        type=int,
        help="1-based row indices to replay from --replay.",
    )
    parser.add_argument(
        "--scheme",
        default="http",
        help="Server URL scheme (default: http).",
    )
    parser.add_argument(
        "--host",
        default="localhost",
        help="llama-server host (default: localhost).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8080,
        help="llama-server port (default: 8080).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=512,
        help="max_tokens for replay requests (default: 512).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature for replay requests (default: 0.0).",
    )
    parser.add_argument(
        "--json-schema",
        action="store_true",
        help="Enable v2 strict JSON Schema response_format during replay.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=180,
        help="HTTP timeout in seconds for replay requests (default: 180).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.reports and not args.replay:
        print("Pass one or more bench_*.json reports and/or --replay <eval.jsonl> --indices ...", file=sys.stderr)
        sys.exit(2)

    for report_path in args.reports:
        summarize_report(report_path, show_samples=args.samples)

    if args.replay:
        if not args.indices:
            print("[error] --replay requires --indices (1-based row numbers).", file=sys.stderr)
            sys.exit(2)
        replay_rows(
            eval_path=args.replay,
            indices=args.indices,
            scheme=args.scheme,
            host=args.host,
            port=args.port,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            use_json_schema=args.json_schema,
            timeout=args.timeout,
        )


if __name__ == "__main__":
    main()
