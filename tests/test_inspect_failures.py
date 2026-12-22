"""Unit tests for inspect_failures.py."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import inspect_failures


class TestCheckJsonStatus:
    def test_valid_tool_call_object(self) -> None:
        raw = json.dumps(
            {
                "thought": "need shell",
                "tool_call": {"name": "run_bash", "arguments": {"cmd": "ls"}},
                "response": None,
            }
        )
        status = inspect_failures._check_json_status(raw)
        assert status == "VALID JSON | keys=['response', 'thought', 'tool_call'] | tool='run_bash'"

    def test_valid_abstention_object(self) -> None:
        raw = json.dumps({"thought": "no tool needed", "tool_call": None, "response": "42"})
        status = inspect_failures._check_json_status(raw)
        assert status == "VALID JSON | keys=['response', 'thought', 'tool_call'] | tool=None"

    def test_valid_non_object_json(self) -> None:
        assert inspect_failures._check_json_status("[1, 2, 3]") == "VALID JSON (non-object: list)"

    def test_invalid_json_reports_brace_counts(self) -> None:
        raw = '{"thought": "cut off", "tool_call": {"name": "calc"'
        status = inspect_failures._check_json_status(raw)
        assert status.startswith("INVALID JSON (")
        assert "{=2 }=0" in status


class TestBuildMessages:
    def test_fallback_strips_trailing_assistant_message(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(sys.modules, "benchmark", None)
        row = {
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "answer"},
            ]
        }
        assert inspect_failures._build_messages(row) == [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hello"},
        ]

    def test_fallback_keeps_trailing_user_message(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(sys.modules, "benchmark", None)
        row = {"messages": [{"role": "user", "content": "ping"}]}
        assert inspect_failures._build_messages(row) == [{"role": "user", "content": "ping"}]


class TestSummarizeReport:
    def test_missing_report_prints_stderr(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        missing = tmp_path / "does_not_exist.json"
        inspect_failures.summarize_report(missing)
        captured = capsys.readouterr()
        assert "[error] Report not found:" in captured.err
        assert captured.out == ""

    def test_report_with_failures_and_weak_tools(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        report = tmp_path / "bench_v2_unseen.json"
        report.write_text(
            json.dumps(
                {
                    "tag": "v2",
                    "eval_file": "eval_v2_unseen.jsonl",
                    "total": 100,
                    "abstention_rows": 20,
                    "valid_json_pct": 98.0,
                    "valid_schema_pct": 96.0,
                    "tool_accuracy_pct": 90.0,
                    "full_args_valid_pct": 88.0,
                    "abstention_accuracy_pct": 100.0,
                    "multi_turn_accuracy_pct": 85.0,
                    "multi_turn_rows": 10,
                    "avg_latency_s": 1.2,
                    "avg_tps": 42.5,
                    "per_tool_accuracy_pct": {
                        "alpha": 95.0,
                        "beta": 80.0,
                        "gamma": 85.0,
                    },
                    "sample_failures": [
                        {
                            "index": 2,
                            "expected_tool": "beta",
                            "pred_tool": "alpha",
                            "error": "wrong_tool: expected beta",
                        },
                        {
                            "index": 9,
                            "expected_tool": "gamma",
                            "pred_tool": None,
                            "error": "invalid_json: truncated",
                        },
                    ],
                }
            ),
            encoding="utf-8",
        )

        inspect_failures.summarize_report(report, show_samples=1)
        out = capsys.readouterr().out
        assert "=== bench_v2_unseen.json (v2 | eval_v2_unseen.jsonl | n=100) ===" in out
        assert "Estimated non-abstention tool accuracy: 87.5% (80 rows)" in out
        assert "Tools < 90%: beta=80.0%, gamma=85.0%" in out
        assert "Sample failure buckets (2 recorded):" in out
        assert "#2: expected='beta' got='alpha' | wrong_tool: expected beta" in out
        assert "#9:" not in out

    def test_report_with_all_strong_tools_and_no_failures(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        report = tmp_path / "bench_clean.json"
        report.write_text(
            json.dumps(
                {
                    "tag": "v2",
                    "eval_file": "eval.jsonl",
                    "total": 10,
                    "per_tool_accuracy_pct": {"alpha": 100.0, "beta": 90.0},
                    "sample_failures": [],
                }
            ),
            encoding="utf-8",
        )

        inspect_failures.summarize_report(report)
        out = capsys.readouterr().out
        assert "All tools >= 90%." in out
        assert "No sample_failures recorded." in out


def test_v2_response_format_schema_contract() -> None:
    fmt = inspect_failures.V2_RESPONSE_FORMAT
    assert fmt["type"] == "json_schema"
    assert fmt["json_schema"]["strict"] is True
    schema = fmt["json_schema"]["schema"]
    assert schema["required"] == ["thought", "tool_call", "response"]
    assert schema["additionalProperties"] is False
