"""Targeted local backfill for underrepresented lfm-distill v2 tools."""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from pydantic import ValidationError

import generate_data as generator
from clean_dataset import DEFAULT_ODDBALL_MARKERS, RM_R_RE, THIRD_PERSON_RE, parse_prior_tool_call
from tools_catalog import sample_tools

# (tool_name, slice_type, count)
DEFAULT_PLAN: list[tuple[str, str, int]] = [
    ("edit_file", "dynamic_schema", 30),
    ("edit_file", "multi_turn", 20),
    ("validate_json_schema", "dynamic_schema", 19),
    ("stat_file", "dynamic_schema", 12),
    ("query_sqlite", "dynamic_schema", 11),
    ("get_symbol_definition", "dynamic_schema", 6),
]

REJECT_MODEL_MARKERS: tuple[str, ...] = (
    *DEFAULT_ODDBALL_MARKERS,
    "lumimaid",
    "aion-3.0",
    "qwen3.5-9b",
    "kilo-auto/free",
    "template",
)

EDIT_SINGLE_TURN_SEEDS: list[str] = [
    "The engineer pastes a short 4-10 line buggy function from the source file and asks to fix one exact line (wrong operator, boundary condition, or typo).",
    "The engineer quotes a small config loader or validator snippet verbatim and asks to change a default value or return expression in that snippet.",
    "The engineer pastes a short failing helper block and asks for a minimal targeted replacement without rewriting unrelated lines.",
]

EDIT_MULTI_TURN_SEEDS: list[str] = [
    "The engineer asks to fix a bug in the source file without pasting code; the assistant reads the file first, receives a short snippet containing the buggy line, and then applies a minimal edit.",
    "The engineer reports an off-by-one error or wrong constant in the primary function; after reading the file and seeing the exact code snippet, the assistant replaces the faulty line.",
    "The engineer asks to patch a small exception-handling bug in the module; once the prior read_file result exposes the exact snippet, the assistant performs a targeted edit.",
]

EXTRA_SEEDS: dict[str, list[str]] = {
    "validate_json_schema": [
        "The engineer asks to validate a JSON config or API fixture against its JSON Schema file and report any violations.",
        "The engineer wants to confirm a deployment manifest obeys a schema file before opening a PR.",
        "The engineer asks whether a test payload matches a declared JSON Schema document.",
    ],
    "stat_file": [
        "The engineer asks for only the file size, type, and last-modified timestamp of a build artifact or dataset without reading its contents.",
        "The engineer wants to verify whether a generated cache or database file exists and when it was last updated.",
        "The engineer checks metadata for a large model or archive file to avoid loading it into context.",
    ],
    "query_sqlite": [
        "The engineer asks for a read-only SQL query to inspect row counts, recent entries, or NULL values in a local SQLite database.",
        "The engineer wants to check for duplicate keys in a table inside a local SQLite file.",
        "The engineer asks which tables or latest status rows exist in a local SQLite database.",
    ],
    "get_symbol_definition": [
        "The engineer wants to jump straight to the declaration of a named class, function, or constant in the indexed codebase.",
        "The engineer asks where a specific symbol is defined in a given language (python, typescript, javascript, go, or rust).",
        "The engineer wants the definition location of a helper before deciding whether to modify it.",
    ],
}


def is_rejected_model(model: str) -> bool:
    lowered = model.strip().casefold()
    return not lowered or any(marker in lowered for marker in REJECT_MODEL_MARKERS)


def build_target_scenario(
    tool_name: str,
    slice_type: str,
    rng: random.Random,
) -> tuple[Any, str]:
    if tool_name == "edit_file" and slice_type == "multi_turn":
        seed = rng.choice(EDIT_MULTI_TURN_SEEDS)
    elif tool_name == "edit_file":
        seed = rng.choice(EDIT_SINGLE_TURN_SEEDS)
    else:
        seed = rng.choice(EXTRA_SEEDS[tool_name])

    k = rng.randint(4, 7)
    tools = sample_tools(tool_name, "train_eval", rng, k=k)
    if tool_name == "edit_file" and slice_type == "multi_turn":
        # Protect both edit_file and read_file when len(tools) == 7.
        tools = generator._ensure_tools_present(tools, ["edit_file", "read_file"], rng)

    context = generator._build_teacher_context(
        rng,
        slice_type,
        seed_instruction=seed,
        expected_tool=tool_name,
    )
    base = generator.build_scenario(slice_type, rng, seed_instruction=seed)
    scenario = replace(
        base,
        tools=tools,
        expected_tool=tool_name,
        teacher_context=context,
        authored_user_message=None,
    )

    user_prompt = generator._teacher_user_message(scenario)
    if tool_name == "edit_file" and slice_type == "dynamic_schema":
        user_prompt += (
            "\n\nExtra edit_file requirement: messages[0][\"content\"] must include a "
            "4-10 line verbatim code block (fenced or indented) from the source file, and "
            "tool_call.arguments.old_text must match a non-empty substring copied character-"
            "for-character from that code block."
        )
    elif tool_name == "edit_file" and slice_type == "multi_turn":
        user_prompt += (
            "\n\nExtra multi-turn edit_file requirement: messages[1] must call \"read_file\" "
            "on the source file, messages[2] (role \"tool\") must return a realistic 4-10 "
            "line snippet of that file containing the buggy line, and "
            "tool_call.arguments.old_text must be copied character-for-character from "
            "messages[2][\"content\"]."
        )

    return scenario, user_prompt


def generate_target_row(
    tool_name: str,
    slice_type: str,
    model: str,
    rng: random.Random,
) -> dict[str, Any] | None:
    scenario, user_prompt = build_target_scenario(tool_name, slice_type, rng)
    messages = [
        {"role": "system", "content": generator._teacher_system_prompt()},
        {"role": "user", "content": user_prompt},
    ]
    raw, actual_model = generator._teacher_completion(messages, model)
    if raw is None:
        return None
    actual_model = actual_model or model
    if is_rejected_model(actual_model):
        print(f"[SKIP] Rejected teacher model: {actual_model}")
        return None

    try:
        authored_messages, parsed = generator._parse_teacher_scenario_output(raw, scenario)
    except ValueError as exc:
        print(f"[SKIP] Invalid teacher output ({tool_name}): {exc}")
        return None

    tool_call = parsed["tool_call"]
    if not isinstance(tool_call, dict) or tool_call.get("name") != tool_name:
        got = tool_call.get("name") if isinstance(tool_call, dict) else None
        print(f"[SKIP] Wrong tool: got {got!r}, expected {tool_name!r}")
        return None

    if tool_name == "edit_file" and slice_type == "multi_turn":
        prior_call = parse_prior_tool_call(authored_messages[1]["content"])
        if not prior_call or prior_call.get("name") != "read_file":
            print("[SKIP] Multi-turn edit_file did not call read_file in turn 2")
            return None

    thought = str(parsed["thought"])
    if len(thought.strip()) < 20 or THIRD_PERSON_RE.search(thought):
        print("[SKIP] Hygiene check failed on thought")
        return None
    if any(
        m.get("role") == "assistant" and RM_R_RE.search(str(m.get("content", "")))
        for m in authored_messages
    ):
        print("[SKIP] rm -r found in prior assistant turn")
        return None

    try:
        row = generator.TrainingRowV2(
            slice_type=slice_type,
            tools=[t.model_dump() for t in scenario.tools],
            messages=authored_messages,
            prompt=authored_messages[0]["content"],
            thought=thought,
            tool_call=tool_call,
            response=None,
            teacher_model=actual_model,
        )
    except ValidationError as exc:
        print(f"[SKIP] Validation failed ({tool_name}): {exc.errors()[0]['msg']}")
        return None

    return row.model_dump()


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill underrepresented v2 tools")
    parser.add_argument("--existing", default="dataset_v2_final.jsonl")
    parser.add_argument("--out", default="dataset_v2_backfill.jsonl")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--delay", type=float, default=1.5, help="Seconds between API calls")
    parser.add_argument("--max-multiplier", type=int, default=5, help="Max attempts per needed row")
    args = parser.parse_args()

    existing_keys = generator.load_existing_keys(Path(args.existing))
    out_path = Path(args.out)
    existing_keys |= generator.load_existing_keys(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    total_target = sum(count for _, _, count in DEFAULT_PLAN)
    total_saved = 0

    print(f"Loaded {len(existing_keys)} existing dedup keys | Target new rows: {total_target}")
    print(f"Teacher rotation: {generator.TEACHER_MODELS}\n")

    try:
        with out_path.open("a", encoding="utf-8") as f:
            for tool_name, slice_type, needed in DEFAULT_PLAN:
                saved = 0
                attempts = 0
                max_attempts = needed * args.max_multiplier
                print(f"=== {tool_name} ({slice_type}): need {needed} ===")
                while saved < needed and attempts < max_attempts:
                    attempts += 1
                    model = generator.next_teacher_model()
                    row = generate_target_row(tool_name, slice_type, model, rng)
                    if row is None:
                        time.sleep(args.delay * 1.5)
                        continue
                    key = generator.row_dedup_key(row)
                    if key in existing_keys:
                        print(f"[SKIP] Duplicate prompt/toolset for {tool_name}")
                        time.sleep(args.delay)
                        continue
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()
                    existing_keys.add(key)
                    saved += 1
                    total_saved += 1
                    print(f"  [SAVED {saved:2d}/{needed}] {tool_name} ({slice_type}) via {row['teacher_model']}")
                    time.sleep(args.delay)
                if saved < needed:
                    print(f"  [WARN] Stopped at {saved}/{needed} after {attempts} attempts.")
    except KeyboardInterrupt:
        print(f"\nInterrupted. {total_saved} flushed rows preserved in {out_path}.")
        return

    print(f"\nDone. Wrote {total_saved}/{total_target} new rows to {out_path}")


if __name__ == "__main__":
    main()