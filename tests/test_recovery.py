from __future__ import annotations

import json
import os
import threading
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

os.environ.setdefault("OPENROUTER_API_KEY", "test-openrouter-key")

import pytest

import generate_data as generator


def training_row(prompt: str) -> dict[str, object]:
    return {
        "prompt": prompt,
        "thought": "Inspect the function before editing it.",
        "tool_call": {"name": "read_file", "arguments": {"path": "src/app.py"}},
    }


def snapshot(dataset: str, *, saved: int = 1, attempts: int = 2) -> dict:
    return {
        "schema_version": 1,
        "dataset": dataset,
        "checkpoint": {
            "schema_version": 1,
            "batch_id": "test-batch",
            "target_valid_rows": 2,
            "saved": saved,
            "attempts": attempts,
            "revision": 4,
            "completed": False,
        },
    }


def test_validate_snapshot_checks_jsonl_rows() -> None:
    valid = snapshot(json.dumps(training_row("Existing saved prompt")) + "\n")
    assert generator.validate_snapshot(valid).checkpoint.saved == 1

    invalid = snapshot('{"prompt": "not a valid training row"}\n')
    try:
        generator.validate_snapshot(invalid)
    except ValueError as exc:
        assert "line 1" in str(exc)
    else:
        raise AssertionError("Invalid training rows must be rejected")


def test_restore_remote_checkpoint_replaces_local_dataset(tmp_path, monkeypatch) -> None:
    output = tmp_path / "nested" / "dataset.jsonl"
    output.parent.mkdir()
    output.write_text("stale local data\n", encoding="utf-8")
    saved_snapshot = snapshot(json.dumps(training_row("Restored prompt")) + "\n")
    monkeypatch.setattr(generator, "OUTPUT_FILE", output)
    monkeypatch.setattr(generator, "BACKUP_ENABLED", True)
    monkeypatch.setattr(
        generator,
        "worker_request",
        lambda path: json.dumps({"snapshot": saved_snapshot}).encode(),
    )

    checkpoint = generator.restore_remote_checkpoint()

    assert checkpoint is not None
    assert checkpoint.batch_id == "test-batch"
    assert output.read_text(encoding="utf-8") == saved_snapshot["dataset"]


def test_snapshot_endpoint_requires_token_and_returns_checkpoint(tmp_path, monkeypatch) -> None:
    output = tmp_path / "dataset.jsonl"
    row = training_row("Snapshot endpoint prompt")
    output.write_text(json.dumps(row) + "\n", encoding="utf-8")
    checkpoint = generator.RecoveryCheckpoint(
        batch_id="snapshot-batch",
        target_valid_rows=2,
        saved=1,
        attempts=1,
        revision=3,
    )
    recovery_ready = threading.Event()
    recovery_ready.set()
    monkeypatch.setattr(generator, "OUTPUT_FILE", output)
    monkeypatch.setattr(generator, "CURRENT_CHECKPOINT", checkpoint)
    monkeypatch.setattr(generator, "RECOVERY_READY", recovery_ready)
    monkeypatch.setattr(generator, "BACKUP_ENABLED", True)
    monkeypatch.setattr(generator, "BACKUP_TOKEN", "test-token")

    server = ThreadingHTTPServer(("127.0.0.1", 0), generator.StatusHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_port}"
    try:
        with pytest.raises(HTTPError) as error:
            urlopen(f"{base_url}/snapshot", timeout=2)
        assert error.value.code == 401

        request = Request(
            f"{base_url}/snapshot",
            headers={"Authorization": "Bearer test-token"},
        )
        with urlopen(request, timeout=2) as response:
            saved = json.load(response)
        assert saved["checkpoint"]["revision"] == 3
        assert saved["dataset"] == output.read_text(encoding="utf-8")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_main_resumes_saved_rows_and_persists_completion(tmp_path, monkeypatch) -> None:
    output = tmp_path / "dataset.jsonl"
    output.write_text(json.dumps(training_row("Existing saved prompt")) + "\n", encoding="utf-8")
    recovery = generator.RecoveryCheckpoint(
        batch_id="resume-this-batch",
        target_valid_rows=2,
        saved=1,
        attempts=2,
        revision=4,
        completed=False,
    )
    snapshots = []
    monkeypatch.setattr(generator, "OUTPUT_FILE", output)
    monkeypatch.setattr(generator, "RECOVERY_READY", generator.threading.Event())
    monkeypatch.setattr(generator, "CURRENT_CHECKPOINT", None)
    monkeypatch.setattr(generator, "BACKUP_ENABLED", True)
    monkeypatch.setattr(generator, "time", type("Time", (), {"sleep": staticmethod(lambda _: None)}))
    monkeypatch.setattr(generator, "generate_one", lambda _seed: training_row("New saved prompt"))
    monkeypatch.setattr(
        generator,
        "persist_current_checkpoint",
        lambda: snapshots.append(generator.make_dataset_snapshot()) or True,
    )

    generator.main(target_valid_rows=1000, recovery_state=recovery)

    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert [row["prompt"] for row in rows] == ["Existing saved prompt", "New saved prompt"]
    assert generator.CURRENT_CHECKPOINT.saved == 2
    assert generator.CURRENT_CHECKPOINT.attempts == 3
    assert generator.CURRENT_CHECKPOINT.completed is True
    assert len(snapshots) == 2

def test_main_stays_idle_when_checkpoint_is_already_completed(tmp_path, monkeypatch) -> None:
    output = tmp_path / "dataset.jsonl"
    output.write_text(json.dumps(training_row("Completed row")) + "\n", encoding="utf-8")
    completed = generator.RecoveryCheckpoint(
        batch_id="done-batch",
        target_valid_rows=1,
        saved=1,
        attempts=1,
        revision=5,
        completed=True,
    )
    recovery_ready = threading.Event()
    monkeypatch.setattr(generator, "OUTPUT_FILE", output)
    monkeypatch.setattr(generator, "RECOVERY_READY", recovery_ready)
    monkeypatch.setattr(generator, "CURRENT_CHECKPOINT", None)
    monkeypatch.setattr(
        generator,
        "generate_one",
        lambda _seed: (_ for _ in ()).throw(AssertionError("Should not call LLM")),
    )
    monkeypatch.setattr(
        generator,
        "persist_current_checkpoint",
        lambda: (_ for _ in ()).throw(AssertionError("Should not rewrite KV")),
    )

    generator.main(target_valid_rows=1000, recovery_state=completed)

    assert recovery_ready.is_set()
    assert generator.CURRENT_CHECKPOINT == completed
    assert generator.GENERATION_STATUS["status"] == "completed"
    assert generator.GENERATION_STATUS["saved"] == 1