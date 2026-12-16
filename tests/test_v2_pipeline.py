from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

os.environ.setdefault("OPENROUTER_API_KEY", "test-openrouter-key")

import benchmark
import generate_data as generator
import prepare_dataset
from prompt_format import parse_and_validate_assistant_json, render_system_prompt
from tools_catalog import (
    DISTRACTOR_GROUPS,
    TOOLS,
    TOOLS_BY_NAME,
    TRAIN_TOOL_NAMES,
    UNSEEN_TOOL_NAMES,
    ToolSpec,
    get_tool,
    sample_tools,
    validate_tool_arguments,
)

TRAIN_TOOL_SET = set(TRAIN_TOOL_NAMES)
UNSEEN_TOOL_SET = set(UNSEEN_TOOL_NAMES)


def make_tools(*names: str) -> list[dict[str, Any]]:
    return [get_tool(name).model_dump() for name in names]


DEFAULT_TOOL_NAMES = [
    "read_file",
    "edit_file",
    "write_file",
    "search_code",
    "run_tests",
]

EDIT_PROMPT = (
    "The file src/app.py contains:\n"
    "def add(a, b):\n"
    "    return a - b\n"
    "Fix add() so it returns the sum."
)
EDIT_OLD_TEXT = "return a - b"


def make_row(**overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "schema_version": 2,
        "slice_type": "dynamic_schema",
        "tools": make_tools(*DEFAULT_TOOL_NAMES),
        "messages": [{"role": "user", "content": "Inspect src/app.py and summarize it."}],
        "prompt": "Inspect src/app.py and summarize it.",
        "thought": "Reading the file is required before summarizing it.",
        "tool_call": {"name": "read_file", "arguments": {"path": "src/app.py"}},
        "response": None,
        "teacher_model": "test-teacher",
    }
    row.update(overrides)
    return row


def make_multi_turn_row() -> dict[str, Any]:
    assistant_history = json.dumps(
        {
            "thought": "The snippet is visible, so edit it directly.",
            "tool_call": {
                "name": "edit_file",
                "arguments": {
                    "path": "src/app.py",
                    "old_text": EDIT_OLD_TEXT,
                    "new_text": "return a + b",
                },
            },
            "response": None,
        },
        ensure_ascii=False,
    )
    return make_row(
        slice_type="multi_turn",
        messages=[
            {"role": "user", "content": f"The file src/app.py contains:\n{EDIT_OLD_TEXT}\nFix it."},
            {"role": "assistant", "content": assistant_history},
            {"role": "tool", "content": "Applied edit to src/app.py."},
        ],
        prompt=f"The file src/app.py contains:\n{EDIT_OLD_TEXT}\nFix it.",
        thought="The edit succeeded, so run the tests to verify the fix.",
        tool_call={"name": "run_tests", "arguments": {"command": "pytest -q"}},
        response=None,
    )


def make_abstention_row(**overrides: Any) -> dict[str, Any]:
    return make_row(
        slice_type="abstention",
        prompt="Explain the difference between a list and a tuple in Python.",
        messages=[{"role": "user", "content": "Explain the difference between a list and a tuple in Python."}],
        thought="This is general Python knowledge, so no tool is needed.",
        tool_call=None,
        response="Lists are mutable and tuples are immutable.",
        **overrides,
    )


# ---------------------------------------------------------------------------
# tools_catalog.py
# ---------------------------------------------------------------------------


def test_catalog_has_26_tools_with_disjoint_splits() -> None:
    assert len(TOOLS) == 26
    assert len(TRAIN_TOOL_NAMES) == 20
    assert len(UNSEEN_TOOL_NAMES) == 6
    assert len(TRAIN_TOOL_SET) == 20
    assert TRAIN_TOOL_SET.isdisjoint(UNSEEN_TOOL_SET)
    assert len(TOOLS_BY_NAME) == 26
    for name in TRAIN_TOOL_SET:
        assert get_tool(name).split == "train_eval"
    for name in UNSEEN_TOOL_SET:
        assert get_tool(name).split == "unseen_holdout"


def test_all_tool_schemas_are_valid_json_schema_objects() -> None:
    for tool in TOOLS:
        params = tool.parameters
        assert params["type"] == "object"
        assert isinstance(params["properties"], dict) and params["properties"]
        assert isinstance(params["required"], list)
        assert set(params["required"]) <= set(params["properties"])
        assert params["additionalProperties"] is False
        assert ToolSpec.model_validate(tool.model_dump()) == tool


def test_sample_tools_includes_target_and_close_distractors() -> None:
    for name in TRAIN_TOOL_NAMES:
        tools = sample_tools(name, "train_eval", random.Random(42), k=5)
        names = {tool.name for tool in tools}
        assert 4 <= len(tools) <= 7
        assert name in names
        assert names <= TRAIN_TOOL_SET
        # At least one member from the target's confusable group is present.
        groups = [group for group in DISTRACTOR_GROUPS if name in group]
        assert any((group - {name}) & names for group in groups)

    first = [t.name for t in sample_tools("edit_file", "train_eval", random.Random(7), k=5)]
    second = [t.name for t in sample_tools("edit_file", "train_eval", random.Random(7), k=5)]
    assert first == second

    for target in UNSEEN_TOOL_NAMES:
        tools = sample_tools(target, "unseen_holdout", random.Random(11), k=6)
        names = {tool.name for tool in tools}
        assert 4 <= len(tools) <= 7
        assert target in names
        # Unseen tools are mixed with train_eval distractors.
        assert names & UNSEEN_TOOL_SET
        assert any(tool.split == "train_eval" for tool in tools)

    with pytest.raises(ValueError):
        sample_tools("read_file", "unseen_holdout", random.Random(1))
    with pytest.raises(ValueError):
        sample_tools("http_request", "train_eval", random.Random(1))


def test_validate_tool_arguments_accepts_valid_and_rejects_bad_args() -> None:
    read_file = get_tool("read_file")
    assert validate_tool_arguments(read_file, {"path": "src/app.py"}) == (True, None)
    assert validate_tool_arguments(read_file, {"path": "src/app.py", "start_line": 1})[0]
    assert not validate_tool_arguments(read_file, {})[0]
    assert not validate_tool_arguments(read_file, {"path": ""})[0]
    assert not validate_tool_arguments(read_file, {"path": 123})[0]
    assert not validate_tool_arguments(read_file, {"path": "a.py", "bogus": 1})[0]
    assert not validate_tool_arguments(read_file, "not-a-dict")[0]
    assert not validate_tool_arguments(read_file, {"path": "a.py", "start_line": True})[0]
    assert not validate_tool_arguments(read_file, {"path": "a.py", "start_line": 0})[0]

    search_code = get_tool("search_code")
    assert validate_tool_arguments(search_code, {"query": "x", "mode": "regex"}) == (True, None)
    assert not validate_tool_arguments(search_code, {"query": "x", "mode": "fuzzy"})[0]

    inspect_logs = get_tool("inspect_logs")
    assert not validate_tool_arguments(inspect_logs, {"path": "a.log", "level": "fatal"})[0]

    run_tests = get_tool("run_tests")
    assert not validate_tool_arguments(run_tests, {"command": "pytest", "timeout_seconds": "60"})[0]
    assert validate_tool_arguments(run_tests, {"command": "pytest", "timeout_seconds": 60}) == (True, None)

    create_issue = get_tool("create_github_issue")
    assert validate_tool_arguments(
        create_issue,
        {"repo": "o/r", "title": "t", "labels": ["bug"]},
    ) == (True, None)
    assert not validate_tool_arguments(
        create_issue,
        {"repo": "o/r", "title": "t", "labels": [1]},
    )[0]


# ---------------------------------------------------------------------------
# prompt_format.py
# ---------------------------------------------------------------------------


def test_render_system_prompt_is_deterministic_and_includes_schemas() -> None:
    tools = [get_tool("read_file"), get_tool("edit_file"), get_tool("run_tests"), get_tool("git_status")]
    prompt_a = render_system_prompt(tools)
    prompt_b = render_system_prompt([tool.model_dump() for tool in tools])
    assert prompt_a == prompt_b
    for tool in tools:
        assert tool.name in prompt_a
        assert tool.description in prompt_a
        for key in tool.parameters["properties"]:
            assert key in prompt_a
    assert '"thought"' in prompt_a
    assert '"tool_call"' in prompt_a
    assert '"response"' in prompt_a
    assert "null" in prompt_a
    assert "edit_file" in prompt_a
    assert "read_file" in prompt_a or "search_code" in prompt_a
    assert "three keys" in prompt_a

    with pytest.raises(ValueError):
        render_system_prompt([])


def test_parse_and_validate_accepts_tool_call_and_abstention() -> None:
    tools = make_tools("read_file", "edit_file", "search_code", "run_tests")
    tool_output = json.dumps(
        {
            "thought": "Need the file contents first.",
            "tool_call": {"name": "read_file", "arguments": {"path": "src/app.py"}},
            "response": None,
        }
    )
    parsed = parse_and_validate_assistant_json(tool_output, tools)
    assert parsed["tool_call"]["name"] == "read_file"

    abstain_output = json.dumps(
        {
            "thought": "General question, no tool needed.",
            "tool_call": None,
            "response": "A tuple is immutable; a list is mutable.",
        }
    )
    parsed = parse_and_validate_assistant_json(abstain_output, tools)
    assert parsed["tool_call"] is None
    assert parsed["response"]


@pytest.mark.parametrize(
    "payload,needle",
    [
        ({"thought": "x", "tool_call": None}, "exactly keys"),
        (
            {"thought": "x", "tool_call": None, "response": "ok", "extra": 1},
            "exactly keys",
        ),
        (
            {"thought": "x", "tool_call": {"name": "read_file", "arguments": {"path": "a"}}, "response": "both"},
            "response must be null",
        ),
        ({"thought": "x", "tool_call": None, "response": "   "}, "response must be a non-empty"),
        (
            {"thought": "", "tool_call": None, "response": "ok"},
            "thought",
        ),
        (
            {"thought": "x", "tool_call": {"name": "delete_file", "arguments": {"path": "a"}}, "response": None},
            "not in the available tools",
        ),
        (
            {"thought": "x", "tool_call": {"name": "read_file", "arguments": {}}, "response": None},
            "invalid arguments",
        ),
        (
            {"thought": "x", "tool_call": {"name": "read_file", "arguments": {"path": 5}}, "response": None},
            "invalid arguments",
        ),
    ],
)
def test_parse_and_validate_rejects_invalid_outputs(payload: dict[str, Any], needle: str) -> None:
    tools = make_tools("read_file", "edit_file", "search_code", "run_tests")
    with pytest.raises(ValueError, match=needle):
        parse_and_validate_assistant_json(json.dumps(payload), tools)


def test_parse_and_validate_rejects_fences_and_non_json() -> None:
    tools = make_tools("read_file", "edit_file", "search_code", "run_tests")
    body = json.dumps(
        {
            "thought": "x",
            "tool_call": {"name": "read_file", "arguments": {"path": "a.py"}},
            "response": None,
        }
    )
    with pytest.raises(ValueError, match="fences"):
        parse_and_validate_assistant_json(f"```json\n{body}\n```", tools)
    with pytest.raises(ValueError, match="invalid JSON"):
        parse_and_validate_assistant_json("{not json", tools)
    with pytest.raises(ValueError, match="JSON object"):
        parse_and_validate_assistant_json("[]", tools)


# ---------------------------------------------------------------------------
# TrainingRowV2 validation
# ---------------------------------------------------------------------------


def test_training_row_v2_accepts_all_four_slices() -> None:
    rows = [
        make_row(),
        make_row(
            slice_type="contrastive_distractor",
            messages=[{"role": "user", "content": EDIT_PROMPT}],
            prompt=EDIT_PROMPT,
            thought="The snippet is visible in the prompt, so a targeted edit is safe.",
            tool_call={
                "name": "edit_file",
                "arguments": {
                    "path": "src/app.py",
                    "old_text": EDIT_OLD_TEXT,
                    "new_text": "return a + b",
                },
            },
        ),
        make_multi_turn_row(),
        make_abstention_row(),
    ]
    for row in rows:
        validated = generator.TrainingRowV2.model_validate(row)
        assert validated.schema_version == 2
        assert validated.prompt == validated.messages[0]["content"]
    assert generator.TrainingRowV2.model_validate(rows[2]).messages[2]["role"] == "tool"
    assert generator.TrainingRowV2.model_validate(rows[3]).response


def test_training_row_v2_rejects_hallucinated_or_wrong_split_tools() -> None:
    row = make_row(tool_call={"name": "git_diff", "arguments": {}})
    with pytest.raises(ValidationError, match="not present in row.tools"):
        generator.TrainingRowV2.model_validate(row)

    unseen_tools = make_tools("read_file", "edit_file", "http_request", "run_tests")
    with pytest.raises(ValidationError, match="train_eval"):
        generator.TrainingRowV2.model_validate(make_row(tools=unseen_tools))

    with pytest.raises(ValidationError):
        generator.TrainingRowV2.model_validate(make_row(tools=make_tools("read_file", "edit_file")))


def test_training_row_v2_enforces_read_before_edit() -> None:
    edit_call = {
        "name": "edit_file",
        "arguments": {
            "path": "src/app.py",
            "old_text": EDIT_OLD_TEXT,
            "new_text": "return a + b",
        },
    }
    without_snippet = make_row(
        messages=[{"role": "user", "content": "Fix the bug in src/app.py."}],
        prompt="Fix the bug in src/app.py.",
        tool_call=edit_call,
    )
    with pytest.raises(ValidationError, match="visible in the conversation"):
        generator.TrainingRowV2.model_validate(without_snippet)

    with_snippet = make_row(
        messages=[{"role": "user", "content": EDIT_PROMPT}],
        prompt=EDIT_PROMPT,
        tool_call=edit_call,
    )
    assert generator.TrainingRowV2.model_validate(with_snippet).tool_call["name"] == "edit_file"


def test_training_row_v2_enforces_mutual_exclusivity_and_argument_schema() -> None:
    with pytest.raises(ValidationError, match="response must be null"):
        generator.TrainingRowV2.model_validate(make_row(response="extra text"))

    with pytest.raises(ValidationError, match="response must be a non-empty"):
        generator.TrainingRowV2.model_validate(
            make_row(slice_type="abstention", tool_call=None, response=None)
        )

    with pytest.raises(ValidationError, match="missing required argument"):
        generator.TrainingRowV2.model_validate(
            make_row(tool_call={"name": "read_file", "arguments": {}})
        )

    with pytest.raises(ValidationError, match="prompt must match"):
        generator.TrainingRowV2.model_validate(make_row(prompt="Different user text entirely."))


def test_row_dedup_key_keeps_contrastive_pairs_with_different_tools() -> None:
    prompt = "Inspect src/app.py."
    row_a = make_row(
        prompt=prompt,
        messages=[{"role": "user", "content": prompt}],
        tool_call={"name": "read_file", "arguments": {"path": "src/app.py"}},
        tools=make_tools("read_file", "edit_file", "search_code", "run_tests"),
    )
    row_b = make_row(
        prompt=prompt,
        messages=[{"role": "user", "content": prompt}],
        tool_call={"name": "read_file", "arguments": {"path": "src/app.py"}},
        tools=make_tools("read_file", "write_file", "git_diff", "git_log"),
    )
    # Same prompt, different toolset.
    assert generator.row_dedup_key(row_a) != generator.row_dedup_key(row_b)
    # Identical row -> identical key.
    assert generator.row_dedup_key(row_a) == generator.row_dedup_key(dict(row_a))
    # Same prompt and toolset, different slice -> different key.
    row_c = {**row_a, "slice_type": "contrastive_distractor"}
    assert generator.row_dedup_key(row_a) != generator.row_dedup_key(row_c)

    keys = generator.load_existing_keys_from_rows([row_a, row_b, dict(row_a), row_c])
    assert len(keys) == 3


def test_load_existing_keys_reads_jsonl_and_skips_malformed(tmp_path: Path) -> None:
    prompt = "Inspect src/app.py."
    row_a = make_row(
        prompt=prompt,
        messages=[{"role": "user", "content": prompt}],
        tool_call={"name": "read_file", "arguments": {"path": "src/app.py"}},
        tools=make_tools("read_file", "edit_file", "search_code", "run_tests"),
    )
    row_b = {**row_a, "tools": make_tools("read_file", "write_file", "git_diff", "git_log")}
    path = tmp_path / "dataset_v2.jsonl"
    path.write_text(
        json.dumps(row_a) + "\n" + "{bad json\n" + json.dumps(row_a) + "\n" + json.dumps(row_b) + "\n",
        encoding="utf-8",
    )
    keys = generator.load_existing_keys(path)
    assert len(keys) == 2


# ---------------------------------------------------------------------------
# generate_data.py v2 generation
# ---------------------------------------------------------------------------


def test_generation_produces_balanced_valid_v2_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(generator, "TEMPLATE_ONLY", True)
    generator.set_generation_position(0)
    rows = []
    for index in range(40):
        row = generator.generate_one(generator.SAMPLE_SEEDS[index % len(generator.SAMPLE_SEEDS)])
        assert row is not None
        row["teacher_model"] = "template"
        validated = generator.TrainingRowV2.model_validate(row)
        assert validated.teacher_model == "template"
        rows.append(validated.model_dump())

    slice_counts = {}
    for row in rows:
        slice_counts[row["slice_type"]] = slice_counts.get(row["slice_type"], 0) + 1
    assert slice_counts == {
        "dynamic_schema": 18,
        "contrastive_distractor": 10,
        "multi_turn": 6,
        "abstention": 6,
    }
    assert all(4 <= len(row["tools"]) <= 7 for row in rows)
    assert all(
        set(tool["name"] for tool in row["tools"]) <= TRAIN_TOOL_SET for row in rows
    )
    multi_turn_rows = [row for row in rows if row["slice_type"] == "multi_turn"]
    assert all(len(row["messages"]) == 3 for row in multi_turn_rows)
    for row in multi_turn_rows:
        tool_names = {tool["name"] for tool in row["tools"]}
        for message in row["messages"]:
            if message["role"] != "assistant":
                continue
            history_call = json.loads(message["content"])["tool_call"]
            if history_call:
                assert history_call["name"] in tool_names
    abstention_rows = [row for row in rows if row["slice_type"] == "abstention"]
    assert all(row["tool_call"] is None and row["response"] for row in abstention_rows)


def test_teacher_model_rotation_parses_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_MODELS", "teacher/a:free, teacher/b:free ,teacher/c:free")
    assert generator._teacher_models() == ["teacher/a:free", "teacher/b:free", "teacher/c:free"]
    monkeypatch.delenv("OPENROUTER_MODELS", raising=False)
    monkeypatch.setenv("OPENROUTER_MODEL", "single/model")
    assert generator._teacher_models() == ["single/model"]


# ---------------------------------------------------------------------------
# prepare_dataset.py
# ---------------------------------------------------------------------------


def _write_fixture_dataset(tmp_path: Path) -> Path:
    """Write a small v2 dataset covering all slices and multiple tools."""
    generator.set_generation_position(0)
    rows = []
    prompts_seen: set[str] = set()
    index = 0
    while len(rows) < 60 and index < 400:
        rng = random.Random(f"fixture|{index}")
        index += 1
        slice_type = generator.SLICE_ROTATION[len(rows) % len(generator.SLICE_ROTATION)]
        scenario = generator.build_scenario(slice_type, rng)
        row = generator._template_row(scenario).model_dump()
        if row["prompt"] in prompts_seen:
            continue
        prompts_seen.add(row["prompt"])
        rows.append(row)
    # Ensure some multi-turn and abstention rows exist even with unique prompts.
    rows.append(make_multi_turn_row())
    rows.append(make_abstention_row())
    src = tmp_path / "dataset_v2.jsonl"
    src.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )
    return src


def test_prepare_v2_writes_chatml_train_and_stratified_eval(tmp_path: Path) -> None:
    src = _write_fixture_dataset(tmp_path)
    source_rows = prepare_dataset.load_rows(src)
    result = prepare_dataset.prepare_v2(src=src, out_dir=tmp_path, seed=42, unseen_count=72)

    train_rows = result["train"]
    eval_rows = result["eval_known"]
    assert len(train_rows) + len(eval_rows) == len(source_rows)
    assert train_rows and eval_rows
    assert len(eval_rows) < len(source_rows)

    # Stratified: every (slice_type, tool) stratum with >1 row has an eval row.
    strata = {}
    for row in source_rows:
        key = (row["slice_type"], prepare_dataset.row_tool_name(row))
        strata.setdefault(key, []).append(row)
    eval_keys = {(row["slice_type"], prepare_dataset.row_tool_name(row)) for row in eval_rows}
    for key, group in strata.items():
        if len(group) > 1:
            assert key in eval_keys

    # ChatML formatting matches the shared renderer and output parser.
    train_lines = (tmp_path / "train_v2.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(train_lines) == len(train_rows)
    for line in train_lines:
        example = json.loads(line)
        messages = example["messages"]
        assert messages[0]["role"] == "system"
        assert messages[-1]["role"] == "assistant"
        last = json.loads(messages[-1]["content"])
        assert set(last) == {"thought", "tool_call", "response"}
        assert "Available tools:" in messages[0]["content"]

    # Verify one known eval row matches its rendered prompt.
    eval_loaded = prepare_dataset.load_rows(tmp_path / "eval_v2_known.jsonl")
    assert len(eval_loaded) == len(eval_rows)
    assert all(row["tool_call"] is None or row["tool_call"]["name"] in TRAIN_TOOL_SET for row in eval_loaded)

    # Deterministic across runs.
    result_again = prepare_dataset.prepare_v2(src=src, out_dir=tmp_path, seed=42, unseen_count=72)
    assert [row["prompt"] for row in result_again["train"]] == [row["prompt"] for row in train_rows]
    assert [row["prompt"] for row in result_again["eval_known"]] == [row["prompt"] for row in eval_rows]


def test_prepare_v2_renders_system_prompt_matching_row_tools(tmp_path: Path) -> None:
    src = _write_fixture_dataset(tmp_path)
    prepare_dataset.prepare_v2(src=src, out_dir=tmp_path, seed=42, unseen_count=72)
    train_rows = prepare_dataset.load_rows(tmp_path / "train_v2.jsonl")
    example = train_rows[0]
    system_prompt = example["messages"][0]["content"]
    assert system_prompt.startswith("You are a precise local coding agent")
    # The rendered prompt must contain a serialized parameters schema.
    assert '"additionalProperties":false' in system_prompt.replace(" ", "")


def test_prepare_v2_unseen_eval_uses_holdout_tools(tmp_path: Path) -> None:
    src = _write_fixture_dataset(tmp_path)
    unseen_rows = prepare_dataset.build_unseen_eval(count=72, seed=42)
    assert 60 <= len(unseen_rows) <= 90

    unseen_expected = set()
    abstentions = 0
    for row in unseen_rows:
        assert 4 <= len(row["tools"]) <= 7
        tool_names = {tool["name"] for tool in row["tools"]}
        assert tool_names & UNSEEN_TOOL_SET
        if row["tool_call"] is None:
            abstentions += 1
            assert row["response"]
        else:
            unseen_expected.add(row["tool_call"]["name"])
            assert row["tool_call"]["name"] in tool_names
            assert row["tool_call"]["name"] in UNSEEN_TOOL_SET
            spec = TOOLS_BY_NAME[row["tool_call"]["name"]]
            assert validate_tool_arguments(spec, row["tool_call"]["arguments"])[0]
    assert abstentions > 0
    assert unseen_expected == UNSEEN_TOOL_SET

    result = prepare_dataset.prepare_v2(src=src, out_dir=tmp_path, seed=42, unseen_count=72)
    assert len(result["eval_unseen"]) == 72
    written = prepare_dataset.load_rows(tmp_path / "eval_v2_unseen.jsonl")
    assert len(written) == 72


def test_prepare_v1_flag_keeps_legacy_split(tmp_path: Path) -> None:
    rows = []
    for index in range(20):
        rows.append(
            {
                "prompt": f"Legacy prompt number {index}",
                "thought": "Legacy thought about the task.",
                "tool_call": {"name": "read_file", "arguments": {"path": f"src/{index}.py"}},
            }
        )
    src = tmp_path / "dataset.jsonl"
    src.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    result = prepare_dataset.prepare_v1(src=src, out_dir=tmp_path, seed=42)
    assert len(result["train"]) == 18
    assert len(result["eval"]) == 2


# ---------------------------------------------------------------------------
# benchmark.py
# ---------------------------------------------------------------------------


def test_benchmark_scores_tool_calls_and_abstention() -> None:
    tool_row = make_row()
    correct_tool = json.dumps(
        {
            "thought": "Read the file.",
            "tool_call": {"name": "read_file", "arguments": {"path": "src/app.py"}},
            "response": None,
        }
    )
    res = benchmark.evaluate_output(correct_tool, tool_row)
    assert res["valid_json"] and res["valid_schema"] and res["tool_match"] and res["full_args_valid"]

    wrong_tool = json.dumps(
        {
            "thought": "Search instead.",
            "tool_call": {"name": "search_code", "arguments": {"query": "app"}},
            "response": None,
        }
    )
    res = benchmark.evaluate_output(wrong_tool, tool_row)
    assert res["valid_schema"] and not res["tool_match"]

    bad_args = json.dumps(
        {
            "thought": "Read the file.",
            "tool_call": {"name": "read_file", "arguments": {}},
            "response": None,
        }
    )
    res = benchmark.evaluate_output(bad_args, tool_row)
    assert res["valid_schema"] and not res["full_args_valid"]

    abstention_row = make_abstention_row()
    correct_abstain = json.dumps(
        {
            "thought": "No tool needed.",
            "tool_call": None,
            "response": "Lists are mutable; tuples are immutable.",
        }
    )
    res = benchmark.evaluate_output(correct_abstain, abstention_row)
    assert res["valid_schema"] and res["tool_match"] and res["is_abstention"]

    wrong_abstain = json.dumps(
        {
            "thought": "Call a tool anyway.",
            "tool_call": {"name": "read_file", "arguments": {"path": "x.py"}},
            "response": None,
        }
    )
    res = benchmark.evaluate_output(wrong_abstain, abstention_row)
    assert res["valid_schema"] and not res["tool_match"]

    # Mutual exclusivity violation fails schema.
    both = json.dumps(
        {
            "thought": "Both.",
            "tool_call": {"name": "read_file", "arguments": {"path": "x.py"}},
            "response": "Also text.",
        }
    )
    res = benchmark.evaluate_output(both, tool_row)
    assert res["valid_json"] and not res["valid_schema"]

    # Unknown tool fails schema.
    unknown = json.dumps(
        {
            "thought": "Unknown.",
            "tool_call": {"name": "delete_file", "arguments": {"path": "x.py"}},
            "response": None,
        }
    )
    res = benchmark.evaluate_output(unknown, tool_row)
    assert res["valid_json"] and not res["valid_schema"]

    res = benchmark.evaluate_output("not json", tool_row)
    assert not res["valid_json"]


def test_run_benchmark_reports_all_metrics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tool_row = make_row()
    multi_turn = make_multi_turn_row()
    abstention = make_abstention_row()
    eval_file = tmp_path / "eval_v2_known.jsonl"
    eval_file.write_text(
        "\n".join(json.dumps(row) for row in [tool_row, tool_row, multi_turn, abstention])
        + "\n",
        encoding="utf-8",
    )

    outputs = [
        json.dumps(
            {
                "thought": "Read it.",
                "tool_call": {"name": "read_file", "arguments": {"path": "src/app.py"}},
                "response": None,
            }
        ),
        json.dumps(
            {
                "thought": "Wrong tool.",
                "tool_call": {"name": "search_code", "arguments": {"query": "app"}},
                "response": None,
            }
        ),
        json.dumps(
            {
                "thought": "Run the tests.",
                "tool_call": {"name": "run_tests", "arguments": {"command": "pytest -q"}},
                "response": None,
            }
        ),
        json.dumps(
            {
                "thought": "Answer directly.",
                "tool_call": None,
                "response": "Lists are mutable and tuples are immutable.",
            }
        ),
    ]
    calls = iter(outputs)
    prompts_seen: list[str] = []

    def fake_query(base_url: str, system_prompt: str, messages: list[dict[str, str]]):
        prompts_seen.append(system_prompt)
        return next(calls), 0.1, 25.0

    monkeypatch.setattr(benchmark, "query_model", fake_query)
    out_file = tmp_path / "bench.json"
    args = argparse.Namespace(
        eval_file=str(eval_file),
        url="http://127.0.0.1:8080",
        tag="Test v2",
        out=str(out_file),
        limit=0,
    )
    summary = benchmark.run_benchmark(args)

    assert summary["total"] == 4
    assert summary["valid_json_pct"] == 100.0
    assert summary["valid_schema_pct"] == 100.0
    assert summary["tool_accuracy_pct"] == 75.0
    assert summary["full_args_valid_pct"] == 100.0
    assert summary["abstention_accuracy_pct"] == 100.0
    assert summary["multi_turn_accuracy_pct"] == 100.0
    assert summary["per_tool_accuracy_pct"] == {"null": 100.0, "read_file": 50.0, "run_tests": 100.0}
    assert summary["avg_tps"] == 25.0
    assert json.loads(out_file.read_text(encoding="utf-8"))["tool_accuracy_pct"] == 75.0
    assert "Available tools:" in prompts_seen[0]
    assert "Available tools:" in prompts_seen[2]


def test_compare_reports_prints_markdown_table(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    base = {
        "tag": "Base",
        "total": 10,
        "valid_json_pct": 50.0,
        "valid_schema_pct": 40.0,
        "tool_accuracy_pct": 20.0,
        "arg_keys_pct": 10.0,
        "per_tool_accuracy_pct": {"read_file": 20.0},
    }
    ft = {
        "tag": "Distilled v2",
        "total": 10,
        "valid_json_pct": 100.0,
        "valid_schema_pct": 100.0,
        "tool_accuracy_pct": 80.0,
        "full_args_valid_pct": 90.0,
        "abstention_accuracy_pct": 75.0,
        "multi_turn_accuracy_pct": 100.0,
        "arg_keys_pct": 80.0,
        "per_tool_accuracy_pct": {"read_file": 80.0, "null": 100.0},
    }
    base_path = tmp_path / "base.json"
    ft_path = tmp_path / "ft.json"
    base_path.write_text(json.dumps(base), encoding="utf-8")
    ft_path.write_text(json.dumps(ft), encoding="utf-8")

    benchmark.compare_reports(str(base_path), str(ft_path))
    output = capsys.readouterr().out
    assert "| Metric (n=10) | Base | Distilled v2 | Delta |" in output
    assert "Valid JSON" in output
    assert "Tool Accuracy" in output
    assert "Full Args Valid" in output
    assert "Abstention Accuracy" in output
    assert "Multi-Turn Accuracy" in output
    assert "+50.0%" in output
    assert "`read_file`" in output
    assert "`null`" in output


def test_benchmark_handles_legacy_v1_rows() -> None:
    row = {
        "prompt": "Legacy prompt about reading a file.",
        "thought": "Legacy thought.",
        "tool_call": {"name": "read_file", "arguments": {"path": "src/app.py"}},
    }
    legacy_output = json.dumps(
        {
            "thought": "Read the file.",
            "tool_call": {"name": "read_file", "arguments": {"path": "src/app.py"}},
        }
    )
    res = benchmark.evaluate_output(legacy_output, row)
    assert res["valid_json"] and res["valid_schema"] and res["tool_match"]
    assert res["full_args_valid"] and res["arg_keys_match"]
