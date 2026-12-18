"""Generate v2 distillation data with dynamic tool schemas and multi-turn trajectories.

v1 rows (``TrainingRow``) remain supported so Cloudflare Worker checkpoint
recovery and the existing tests keep working unchanged. New rows use
``TrainingRowV2`` and are written to ``dataset_v2.jsonl`` by default.
"""

from __future__ import annotations

import hmac
import json
import os
import random
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Literal, Union
from urllib.error import URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from dotenv import load_dotenv
from openai import APIConnectionError, APIError, APIStatusError, OpenAI
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from prompt_format import parse_and_validate_assistant_json, render_system_prompt
from tools_catalog import (
    DISTRACTOR_GROUPS,
    TRAIN_TOOL_NAMES,
    ToolSpec,
    get_tool,
    sample_tools,
    validate_tool_arguments,
    validate_tool_specs,
)

load_dotenv()

PRIMARY_PROVIDER = os.getenv("LLM_PROVIDER", "openrouter").strip().casefold()
PROVIDER_SETTINGS: dict[str, dict[str, Any]] = {
    "openrouter": {
        "api_key": os.getenv("OPENROUTER_API_KEY"),
        "base_url": "https://openrouter.ai/api/v1",
        "model": os.getenv("OPENROUTER_MODEL", "nvidia/nemotron-3.5-lightning:free"),
        "extra_body": {"provider": {"enforce_distillable_text": True}},
    },
    "freellmapi": {
        "api_key": os.getenv("FREELLMAPI_KEY"),
        "base_url": os.getenv("FREELLMAPI_BASE_URL", "https://freellmapi-instance.onrender.com/v1"),
        "model": os.getenv("FREELLMAPI_MODEL", "nvidia/nemotron-3.5-lightning:free"),
    },
}
if PRIMARY_PROVIDER not in PROVIDER_SETTINGS:
    raise ValueError("LLM_PROVIDER must be either 'openrouter' or 'freellmapi'")

PROVIDER_ORDER = [PRIMARY_PROVIDER]
FALLBACK_PROVIDER = "freellmapi" if PRIMARY_PROVIDER == "openrouter" else "openrouter"
if PROVIDER_SETTINGS[FALLBACK_PROVIDER]["api_key"]:
    PROVIDER_ORDER.append(FALLBACK_PROVIDER)

CLIENTS: dict[str, OpenAI] = {}


def _teacher_models() -> list[str]:
    """Parse the multi-teacher rotation list.

    ``OPENROUTER_MODELS`` is a comma-separated list of model IDs. When absent,
    fall back to ``OPENROUTER_MODEL`` and then ``FREELLMAPI_MODEL``.
    """
    configured = os.getenv("OPENROUTER_MODELS", "").strip()
    if configured:
        models = [item.strip() for item in configured.split(",") if item.strip()]
        if models:
            return models
    single = (
        os.getenv("OPENROUTER_MODEL", "").strip()
        or os.getenv("FREELLMAPI_MODEL", "").strip()
    )
    if single:
        return [single]
    return [PROVIDER_SETTINGS[PRIMARY_PROVIDER]["model"]]


TEACHER_MODELS = _teacher_models()
TEMPLATE_ONLY = os.getenv("LFM_TEMPLATE_ONLY", "").strip().casefold() in {"1", "true", "yes"}

RETRY_BASE_SECONDS = 5
MAX_RETRY_SECONDS = 300
MAX_PRIMARY_RETRIES = 3
OUTPUT_FILE = Path(os.getenv("DATASET_PATH", "dataset_v2.jsonl").strip() or "dataset_v2.jsonl")
BACKUP_WORKER_URL = os.getenv("CLOUDFLARE_WORKER_URL", "").strip().rstrip("/")
BACKUP_TOKEN = os.getenv("CLOUDFLARE_BACKUP_TOKEN", "")
if bool(BACKUP_WORKER_URL) != bool(BACKUP_TOKEN):
    raise RuntimeError(
        "Set both CLOUDFLARE_WORKER_URL and CLOUDFLARE_BACKUP_TOKEN to enable backups"
    )
BACKUP_ENABLED = bool(BACKUP_WORKER_URL and BACKUP_TOKEN)
if BACKUP_ENABLED:
    worker_url = urlparse(BACKUP_WORKER_URL)
    if (
        worker_url.scheme != "https"
        or not worker_url.netloc
        or worker_url.path not in {"", "/"}
        or worker_url.query
        or worker_url.fragment
    ):
        raise ValueError("CLOUDFLARE_WORKER_URL must be an HTTPS Worker base URL")
if os.getenv("REQUIRE_CLOUDFLARE_BACKUP", "").strip().casefold() in {"1", "true", "yes"}:
    if not BACKUP_ENABLED:
        raise RuntimeError(
            "Cloudflare backup is required; set CLOUDFLARE_WORKER_URL and CLOUDFLARE_BACKUP_TOKEN"
        )
RECOVERY_READY = threading.Event()
DATASET_LOCK = threading.RLock()
CURRENT_CHECKPOINT: "RecoveryCheckpoint | None" = None
GENERATION_STATUS = {
    "status": "starting",
    "recovery_ready": False,
    "backup_enabled": BACKUP_ENABLED,
    "saved": 0,
    "target": 1000,
    "attempts": 0,
    "revision": 0,
}
GENERATION_STATUS_LOCK = threading.Lock()


# ---------------------------------------------------------------------------
# v1 models (kept for checkpoint recovery compatibility)
# ---------------------------------------------------------------------------


class ReadFileArgs(BaseModel):
    path: str = Field(min_length=1)


class SearchCodeArgs(BaseModel):
    query: str = Field(min_length=1)
    folder: str = Field(default=".")


class RunTestsArgs(BaseModel):
    command: str = Field(min_length=1)


class EditFileArgs(BaseModel):
    path: str = Field(min_length=1)
    old_text: str = Field(min_length=1)
    new_text: str


class ReadFileCall(BaseModel):
    name: Literal["read_file"]
    arguments: ReadFileArgs


class SearchCodeCall(BaseModel):
    name: Literal["search_code"]
    arguments: SearchCodeArgs


class RunTestsCall(BaseModel):
    name: Literal["run_tests"]
    arguments: RunTestsArgs


class EditFileCall(BaseModel):
    name: Literal["edit_file"]
    arguments: EditFileArgs


ToolCall = Union[ReadFileCall, SearchCodeCall, RunTestsCall, EditFileCall]


class TrainingRow(BaseModel):
    prompt: str = Field(min_length=5)
    thought: str = Field(min_length=5, max_length=400)
    tool_call: ToolCall


SLICE_TYPES = ("dynamic_schema", "contrastive_distractor", "multi_turn", "abstention")
SliceType = Literal["dynamic_schema", "contrastive_distractor", "multi_turn", "abstention"]

THOUGHT_META_LEAK_MARKERS: tuple[str, ...] = (
    "the scenario",
    "scenario specifies",
    "scenario instructs",
    "expected tool",
    "expected next tool",
    "training example",
    "meta-",
)


class TrainingRowV2(BaseModel):
    """A validated v2 training row with dynamic tools and optional abstention."""

    model_config = ConfigDict(extra="allow")

    schema_version: Literal[2] = 2
    slice_type: SliceType
    tools: list[dict[str, Any]] = Field(min_length=4, max_length=7)
    messages: list[dict[str, Any]] = Field(min_length=1, max_length=3)
    prompt: str = Field(min_length=5)
    thought: str = Field(min_length=5)
    tool_call: dict[str, Any] | None = None
    response: str | None = None
    teacher_model: str = "unknown"

    @model_validator(mode="before")
    @classmethod
    def _serialize_tool_specs(cls, data: Any) -> Any:
        if isinstance(data, dict) and isinstance(data.get("tools"), list):
            serialized = []
            for tool in data["tools"]:
                if isinstance(tool, ToolSpec):
                    serialized.append(tool.model_dump())
                else:
                    serialized.append(tool)
            data = {**data, "tools": serialized}
        return data

    @model_validator(mode="after")
    def _validate_row(self) -> "TrainingRowV2":
        specs: list[ToolSpec] = []
        for tool in self.tools:
            try:
                specs.append(ToolSpec.model_validate(tool))
            except ValidationError as exc:
                raise ValueError(f"invalid tool definition: {exc}") from exc
        ok, message = validate_tool_specs(specs)
        if not ok:
            raise ValueError(message)
        for spec in specs:
            if spec.split != "train_eval":
                raise ValueError(
                    f"training rows may only use train_eval tools, got {spec.name!r}"
                )

        if len(self.messages) not in {1, 3}:
            raise ValueError("messages must contain 1 or 3 turns")
        expected_roles = ["user"] if len(self.messages) == 1 else ["user", "assistant", "tool"]
        for index, message in enumerate(self.messages):
            if not isinstance(message, dict):
                raise ValueError(f"message {index} must be an object")
            if message.get("role") != expected_roles[index]:
                raise ValueError(
                    f"message {index} must have role {expected_roles[index]!r}"
                )
            if not isinstance(message.get("content"), str):
                raise ValueError(f"message {index} content must be a string")

        if self.prompt.strip() != self.messages[0]["content"].strip():
            raise ValueError("prompt must match the first user message content")

        thought_lower = self.thought.casefold()
        for marker in THOUGHT_META_LEAK_MARKERS:
            if marker in thought_lower:
                raise ValueError(
                    f"thought contains meta-reasoning leakage marker {marker!r}"
                )

        if self.tool_call is None:
            if not isinstance(self.response, str) or not self.response.strip():
                raise ValueError(
                    "response must be a non-empty string when tool_call is null"
                )
        else:
            if self.response is not None:
                raise ValueError("response must be null when tool_call is present")
            if not isinstance(self.tool_call, dict) or set(self.tool_call) != {
                "name",
                "arguments",
            }:
                raise ValueError('tool_call must have exactly "name" and "arguments"')
            name = self.tool_call["name"]
            spec_by_name = {spec.name: spec for spec in specs}
            if name not in spec_by_name:
                raise ValueError(f"tool_call name {name!r} is not present in row.tools")
            arguments = self.tool_call["arguments"]
            args_ok, args_message = validate_tool_arguments(spec_by_name[name], arguments)
            if not args_ok:
                raise ValueError(f"invalid arguments for {name}: {args_message}")

            if name == "edit_file":
                old_text = arguments.get("old_text") if isinstance(arguments, dict) else None
                if not isinstance(old_text, str) or not old_text.strip():
                    raise ValueError("edit_file requires a non-empty old_text snippet")
                conversation = "\n".join(
                    str(message.get("content", "")) for message in self.messages
                )
                if old_text not in conversation:
                    raise ValueError(
                        "edit_file old_text must already be visible in the conversation"
                    )

        return self


def validate_dataset_row(payload: Any) -> TrainingRow | TrainingRowV2:
    """Validate either a v1 or a v2 dataset row."""
    if isinstance(payload, dict) and payload.get("schema_version") == 2:
        return TrainingRowV2.model_validate(payload)
    return TrainingRow.model_validate(payload)


class RecoveryCheckpoint(BaseModel):
    schema_version: Literal[1] = 1
    batch_id: str = Field(min_length=1)
    target_valid_rows: int = Field(gt=0)
    saved: int = Field(ge=0)
    attempts: int = Field(ge=0)
    revision: int = Field(ge=0)
    completed: bool = False

    @model_validator(mode="after")
    def validate_progress(self) -> "RecoveryCheckpoint":
        if self.saved > self.target_valid_rows:
            raise ValueError("saved rows cannot exceed the batch target")
        if self.attempts < self.saved:
            raise ValueError("attempt count cannot be less than saved rows")
        return self


class DatasetSnapshot(BaseModel):
    schema_version: Literal[1] = 1
    dataset: str
    checkpoint: RecoveryCheckpoint


SYSTEM_PROMPT = """You generate training examples for a small coding assistant.
Return ONLY valid JSON with keys: "prompt", "thought", "tool_call".
"tool_call" must use one of these exact shapes:
1. {"name": "read_file", "arguments": {"path": "src/app.py"}}
2. {"name": "search_code", "arguments": {"query": "parse_config", "folder": "src"}}
3. {"name": "run_tests", "arguments": {"command": "pytest -q"}}
4. {"name": "edit_file", "arguments": {"path": "src/app.py", "old_text": "...", "new_text": "..."}}
Keep "thought" brief (1-3 sentences) and make the scenario realistic for Python or CLI tooling.
"""

SAMPLE_SEEDS = [
    "Create a Python bug-fix task where a function crashes on an empty list. The assistant must inspect the implementation before fixing it.",
    "Create a task where a JSON configuration is missing an expected key and a Python script raises a KeyError.",
    "Create a task where pytest reports an assertion failure. The assistant must run the relevant test, inspect the failure and fix the underlying issue.",
    "Create a task where a developer needs to find where a helper function is defined before modifying its behaviour.",
    "Create a task where a CLI tool has an incorrect default argument. The assistant must inspect the argument parser and make a minimal edit.",
    "Create a task where the assistant must inspect git status and recent commits before modifying a file.",
    "Create a task where a merge conflict affects a Python function. The assistant must inspect both versions before resolving it.",
    "Create a task where a dependency is missing from requirements.txt or pyproject.toml and the application cannot start.",
    "Create a task where an API response contains unexpected JSON data and the assistant must add appropriate validation.",
    "Create a task where a test passes individually but fails when the complete pytest suite runs because of shared state.",
    "Create a task where a subprocess command fails and the assistant must inspect its arguments, return code and stderr.",
    "Create a task where the assistant can answer a Python question directly without using any tools. Demonstrate why unnecessary tool calls should be avoided.",
    "Create a task where the requested change could affect unrelated functionality. The assistant must inspect dependencies and tests before editing.",
]

SEEDS_BY_TOOL: dict[str, list[str]] = {
    "read_file": [
        "A developer wants to inspect the full contents of a specific source file before deciding on a fix.",
        "Someone needs a focused line range from a config or module to understand why startup fails.",
        "An engineer asks what a known implementation actually does before modifying it.",
    ],
    "write_file": [
        "A developer wants to create a brand-new module with a concrete helper that does not exist yet.",
        "Someone needs a new fixture or config file written from scratch with the exact requested content.",
        "An engineer asks to generate a small standalone script file at a new path.",
    ],
    "edit_file": [
        "The engineer pastes the exact buggy snippet from a file and asks for a minimal targeted fix.",
        "Someone wants one exact constant or return expression replaced in a function whose code is shown.",
        "A developer asks to correct a small typo or wrong operator in a snippet already included in the message.",
    ],
    "delete_file": [
        "A developer explicitly names an obsolete file that is no longer imported and asks to remove it.",
        "Someone asks to delete a specific generated artifact or legacy module path.",
        "An engineer wants one retired migration file removed by exact path.",
    ],
    "list_directory": [
        "A developer wants to see the folder layout under a package before adding a new module.",
        "Someone needs a recursive listing of files under a feature directory to locate relevant components.",
        "An engineer asks what files exist in a specific directory before editing anything.",
    ],
    "stat_file": [
        "An engineer asks whether a specific model or build artifact exists and when it was last modified.",
        "Someone wants only the size and timestamp of a large file without reading its contents.",
        "A developer checks file metadata to confirm a generated database was updated recently.",
    ],
    "search_code": [
        "A developer wants every call site of a specific helper function across the repository.",
        "Someone needs to find where a particular error message string is raised in source files.",
        "An engineer asks where an environment variable or config key is referenced in code.",
    ],
    "find_files": [
        "A developer needs to enumerate all migration or schema files matching a glob pattern.",
        "Someone wants to locate every test file matching a naming pattern in the test tree.",
        "An engineer asks for all JSON config files under a specific folder.",
    ],
    "get_symbol_definition": [
        "A developer wants to jump to the definition of a named class in a specific language.",
        "Someone needs to find where a function symbol is declared in the indexed codebase.",
        "An engineer asks for the definition location of a constant or type symbol.",
    ],
    "git_status": [
        "A developer wants to see which files have uncommitted changes before starting new work.",
        "Someone asks whether there are untracked files in a subdirectory.",
        "An engineer needs a short working-tree status summary before committing.",
    ],
    "git_diff": [
        "A developer wants to review unstaged changes in a specific file or directory.",
        "Someone asks for the staged diff before writing a commit message.",
        "An engineer wants to compare the current working tree against a base branch.",
    ],
    "git_log": [
        "A developer wants the recent commit history that touched a particular file.",
        "Someone asks for the last few commits by a specific author.",
        "An engineer wants to see recent commit messages and hashes before reverting or cherry-picking.",
    ],
    "git_checkout_branch": [
        "A developer wants to create and switch to a new branch before making a fix.",
        "Someone asks to switch to an existing branch to continue work.",
        "An engineer wants a feature branch checked out with a specific name.",
    ],
    "run_tests": [
        "A developer wants to run the focused test suite after a change and see pass/fail output.",
        "Someone asks to execute pytest for a specific failing test file.",
        "An engineer wants to verify a fix by running the project's test command.",
    ],
    "run_command": [
        "A developer asks which Python or Go version the virtual environment or toolchain uses.",
        "Someone needs a one-off shell command such as listing environment variables or checking a CLI flag.",
        "An engineer wants to run an ad hoc diagnostic command in the repository workspace.",
    ],
    "check_linter": [
        "A developer wants the configured linter run on a directory without auto-fixes.",
        "Someone asks to lint one file and report style diagnostics.",
        "An engineer wants to apply safe formatter or linter fixes to a package.",
    ],
    "query_sqlite": [
        "A developer wants a read-only row count or summary query from a local SQLite database.",
        "Someone asks to inspect the tables or recent rows in a local SQLite file.",
        "An engineer needs a SQL query to check duplicate records in a local SQLite database.",
    ],
    "validate_json_schema": [
        "A developer wants to validate a config JSON document against its JSON Schema file.",
        "Someone asks whether a fixture or manifest obeys a specific schema and what errors appear.",
        "An engineer needs schema validation for a deployment config before committing it.",
    ],
    "parse_env_file": [
        "A developer wants the variable names from a .env file while masking secret values.",
        "Someone asks which keys are configured in an example environment file.",
        "An engineer needs to inspect a deployment env file without exposing credentials.",
    ],
    "inspect_logs": [
        "A developer wants the most recent error lines from an application log file.",
        "Someone asks to tail warnings from a service log to diagnose a failure.",
        "An engineer needs the last lines of a log after a crash.",
    ],
}

ABSTENTION_SEEDS: list[str] = [
    "A developer asks a general programming or networking concept question that no repository tool can answer.",
    "Someone asks the assistant to deploy to production Kubernetes or send a Slack message, capabilities absent from the toolset.",
    "An engineer makes an ambiguous destructive cleanup request without naming specific files.",
    "A developer asks to query or alter a production Postgres database when only local repository tools exist.",
    "Someone asks for an explanation of a theoretical language feature with no codebase lookup needed.",
]

# ---------------------------------------------------------------------------
# Deterministic v2 scenarios
# ---------------------------------------------------------------------------

EDIT_SNIPPET = (
    "The file src/app.py currently contains:\n"
    "```python\n"
    "def add(a, b):\n"
    "    return a - b\n"
    "```"
)


@dataclass(frozen=True)
class ToolTemplate:
    prompt: str
    arguments: dict[str, Any]
    thought: str


TOOL_TEMPLATES: dict[str, ToolTemplate] = {
    "read_file": ToolTemplate(
        prompt="Inspect src/app.py and explain what the create_app factory does.",
        arguments={"path": "src/app.py"},
        thought="The answer depends on an existing file, so I need its contents before responding.",
    ),
    "write_file": ToolTemplate(
        prompt="Create a new module src/utils/retry.py containing an exponential backoff helper with jitter.",
        arguments={
            "path": "src/utils/retry.py",
            "content": (
                "import random\nimport time\n\n\n"
                "def backoff(attempt: int, base: float = 0.2, cap: float = 5.0) -> float:\n"
                "    delay = min(cap, base * (2 ** attempt))\n"
                "    return delay * (0.5 + random.random() / 2)\n"
            ),
            "create_dirs": True,
        },
        thought="The requested module does not exist yet, so writing a new file is appropriate.",
    ),
    "edit_file": ToolTemplate(
        prompt=f"{EDIT_SNIPPET}\nFix add() so it returns the sum of a and b.",
        arguments={
            "path": "src/app.py",
            "old_text": "return a - b",
            "new_text": "return a + b",
        },
        thought="The exact snippet is visible in the conversation, so a targeted edit is safe.",
    ),
    "delete_file": ToolTemplate(
        prompt="Remove the obsolete module src/legacy_parser.py; it is no longer imported anywhere.",
        arguments={"path": "src/legacy_parser.py"},
        thought="The user explicitly named the obsolete file to delete.",
    ),
    "list_directory": ToolTemplate(
        prompt="List the files under src/ so I can see the module layout.",
        arguments={"path": "src", "recursive": False},
        thought="Listing the directory reveals the project layout without reading every file.",
    ),
    "stat_file": ToolTemplate(
        prompt="Tell me the size and modification time of models/lfm-distill-v1-q4_k_m.gguf.",
        arguments={"path": "models/lfm-distill-v1-q4_k_m.gguf"},
        thought="Metadata is enough to answer the question, so stat_file is the cheapest option.",
    ),
    "search_code": ToolTemplate(
        prompt="Find where the parse_config function is used across the codebase.",
        arguments={"query": "parse_config", "folder": "src", "mode": "literal"},
        thought="A code search locates every call site before I decide what to change.",
    ),
    "find_files": ToolTemplate(
        prompt="Find all pytest files under tests/.",
        arguments={"pattern": "test_*.py", "folder": "tests"},
        thought="A glob search is the right way to enumerate test files by name.",
    ),
    "get_symbol_definition": ToolTemplate(
        prompt="Show the definition of the SymbolResolver class in this Python codebase.",
        arguments={"symbol": "SymbolResolver", "language": "python"},
        thought="A symbol lookup jumps directly to the class definition instead of scanning files.",
    ),
    "git_status": ToolTemplate(
        prompt="Check which files have uncommitted changes before I start editing.",
        arguments={"short": True},
        thought="Checking the working tree first prevents mixing unrelated changes.",
    ),
    "git_diff": ToolTemplate(
        prompt="Show the unstaged diff for src/app.py so I can review the current edits.",
        arguments={"path": "src/app.py", "staged": False},
        thought="The user wants to review existing changes, so a diff of the working tree is appropriate.",
    ),
    "git_log": ToolTemplate(
        prompt="Show the last 5 commits that touched src/app.py.",
        arguments={"limit": 5, "path": "src/app.py"},
        thought="Commit history for the file provides context about recent changes.",
    ),
    "git_checkout_branch": ToolTemplate(
        prompt="Create and switch to a branch named fix/empty-list-crash.",
        arguments={"branch": "fix/empty-list-crash", "create": True},
        thought="The user asked for a new working branch before making the fix.",
    ),
    "run_tests": ToolTemplate(
        prompt="Run the focused pytest suite for tests/test_app.py.",
        arguments={"command": "pytest -q tests/test_app.py", "timeout_seconds": 300},
        thought="Running the focused tests verifies the current behaviour before editing.",
    ),
    "run_command": ToolTemplate(
        prompt="Show which Python interpreter and version the project virtualenv uses.",
        arguments={"command": "python --version", "cwd": "."},
        thought="A short shell command answers the environment question directly.",
    ),
    "check_linter": ToolTemplate(
        prompt="Run the linter on src/ and report violations without auto-fixing anything.",
        arguments={"target": "src", "fix": False},
        thought="Linting the package surfaces style and correctness issues before a commit.",
    ),
    "query_sqlite": ToolTemplate(
        prompt="Count the rows in the users table of data/app.db.",
        arguments={"database": "data/app.db", "sql": "SELECT COUNT(*) AS n FROM users", "max_rows": 10},
        thought="The user asked for a database count, so a read-only SQL query is the direct approach.",
    ),
    "validate_json_schema": ToolTemplate(
        prompt="Validate config/app.json against schemas/app.schema.json.",
        arguments={"document_path": "config/app.json", "schema_path": "schemas/app.schema.json"},
        thought="Schema validation checks the config against its declared contract.",
    ),
    "parse_env_file": ToolTemplate(
        prompt="Read .env.example and list the variable names while masking secret values.",
        arguments={"path": ".env.example", "mask_secrets": True},
        thought="Parsing the env file lists configuration keys without leaking secrets.",
    ),
    "inspect_logs": ToolTemplate(
        prompt="Show the last 50 error lines from logs/app.log.",
        arguments={"path": "logs/app.log", "level": "error", "tail": 50},
        thought="Filtering the log tail to errors focuses the investigation on the failure.",
    ),
}

CONTRASTIVE_CASES: list[tuple[str, str]] = [
    ("edit_file", f"{EDIT_SNIPPET}\nChange the subtraction in add() to addition."),
    ("write_file", "Create src/utils/retry.py from scratch with an exponential backoff helper."),
    ("delete_file", "Delete src/legacy_parser.py because it is unused."),
    ("read_file", "Show me src/app.py so I can review the create_app factory."),
    ("search_code", "Find every call site of parse_config in src/."),
    ("run_tests", "Run pytest for tests/test_app.py and report the result."),
    ("check_linter", "Lint the src/ package and list violations without fixing them."),
    ("git_diff", "Show the unstaged changes in src/app.py."),
    ("git_status", "List the files with uncommitted changes."),
    ("git_log", "Show the last 5 commits touching src/app.py."),
]


def _assistant_content(thought: str, tool_call: dict[str, Any] | None, response: str | None) -> str:
    return json.dumps(
        {"thought": thought, "tool_call": tool_call, "response": response},
        ensure_ascii=False,
    )


@dataclass(frozen=True)
class MultiTurnCase:
    messages: tuple[dict[str, str], ...]
    expected_tool: str | None
    arguments: dict[str, Any] | None
    thought: str
    response: str | None


MULTI_TURN_CASES: list[MultiTurnCase] = [
    MultiTurnCase(
        messages=(
            {
                "role": "user",
                "content": "Where is parse_config defined, and what does it do? Check src/config.",
            },
            {
                "role": "assistant",
                "content": _assistant_content(
                    "I need to locate the definition before explaining it.",
                    {
                        "name": "search_code",
                        "arguments": {
                            "query": "def parse_config",
                            "folder": "src/config",
                            "mode": "literal",
                        },
                    },
                    None,
                ),
            },
            {
                "role": "tool",
                "content": "src/config/loader.py:42: def parse_config(path: str) -> dict:",
            },
        ),
        expected_tool="read_file",
        arguments={"path": "src/config/loader.py"},
        thought="The search found the definition in src/config/loader.py, so I should read that file next.",
        response=None,
    ),
    MultiTurnCase(
        messages=(
            {
                "role": "user",
                "content": f"{EDIT_SNIPPET}\nFix add() so it returns the sum.",
            },
            {
                "role": "assistant",
                "content": _assistant_content(
                    "The snippet is visible, so I can apply a targeted edit.",
                    {
                        "name": "edit_file",
                        "arguments": {
                            "path": "src/app.py",
                            "old_text": "return a - b",
                            "new_text": "return a + b",
                        },
                    },
                    None,
                ),
            },
            {
                "role": "tool",
                "content": "Applied edit to src/app.py: replaced 'return a - b' with 'return a + b'.",
            },
        ),
        expected_tool="run_tests",
        arguments={"command": "pytest -q tests/test_app.py", "timeout_seconds": 300},
        thought="The edit landed, so the next step is to verify it with the focused test suite.",
        response=None,
    ),
    MultiTurnCase(
        messages=(
            {
                "role": "user",
                "content": "Run the test suite and tell me whether everything passes.",
            },
            {
                "role": "assistant",
                "content": _assistant_content(
                    "The user asked for a test run, so I will execute pytest.",
                    {
                        "name": "run_tests",
                        "arguments": {"command": "pytest -q", "timeout_seconds": 600},
                    },
                    None,
                ),
            },
            {
                "role": "tool",
                "content": ".................... 42 passed in 3.14s",
            },
        ),
        expected_tool=None,
        arguments=None,
        thought="The tests passed, so no further tool call is needed; I can summarize the result.",
        response="All 42 tests passed in 3.14s, so no further changes are needed.",
    ),
]


@dataclass(frozen=True)
class AbstentionCase:
    prompt: str
    response: str
    thought: str
    needed_tool: str | None = None


ABSTENTION_CASES: list[AbstentionCase] = [
    AbstentionCase(
        prompt="Explain the difference between a Python list and a tuple.",
        response=(
            "Lists are mutable and use square brackets, while tuples are immutable and use "
            "parentheses. Tuples are hashable when their elements are, so they can be dict keys."
        ),
        thought="This is a general Python question that no repository tool can answer, so I should reply directly.",
    ),
    AbstentionCase(
        prompt="Why does a Python process sometimes use more memory than expected?",
        response=(
            "Common causes are retained references (caches, globals, closures), fragmentation, "
            "and buffering. Profile with tracemalloc or memory_profiler to find the growth source."
        ),
        thought="This is a conceptual debugging question, so a direct explanation is better than a tool call.",
    ),
    AbstentionCase(
        prompt="Deploy the service to our production Kubernetes cluster and roll back if the pods crash.",
        response=(
            "I do not have a deployment or Kubernetes tool available here, so I cannot deploy or "
            "roll back. Please run the release through your deployment pipeline."
        ),
        thought="No available tool can deploy to Kubernetes, so I must abstain and explain the limitation.",
    ),
    AbstentionCase(
        prompt="Send a Slack message to #eng when the build finishes.",
        response=(
            "There is no Slack or messaging tool in my available toolset, so I cannot send that "
            "message. You could trigger it from CI once the build completes."
        ),
        thought="The required messaging tool is unavailable, so the correct action is to abstain.",
    ),
    AbstentionCase(
        prompt="Clean up the repository and delete whatever looks unused.",
        response=(
            "That request is ambiguous and destructive. Please name the files or directories you "
            "want removed, or ask me to inspect usage first before deleting anything."
        ),
        thought="The destructive request does not identify targets, so I should ask for clarification instead of deleting files.",
        needed_tool="delete_file",
    ),
    AbstentionCase(
        prompt="Query the production Postgres database and tell me how many active users there are.",
        response=(
            "I only have a local SQLite query tool and no Postgres connection configured, so I "
            "cannot query production. Please provide an export or a read-only local replica."
        ),
        thought="The requested Postgres access is not available, so I should not guess or use the wrong database tool.",
        needed_tool="query_sqlite",
    ),
    AbstentionCase(
        prompt="What is the difference between TCP and UDP?",
        response=(
            "TCP is connection-oriented and reliable with ordered delivery, while UDP is "
            "connectionless and does not guarantee delivery or ordering. UDP has lower overhead."
        ),
        thought="This is general networking knowledge, so no repository tool is needed.",
    ),
    AbstentionCase(
        prompt="Rename the column 'users.name' to 'users.full_name' directly in the production database.",
        response=(
            "I cannot modify a production database with the available tools, and this migration "
            "needs review. Please prepare a migration script and run it through your change process."
        ),
        thought="No available tool can safely alter production schema, so I must decline and explain.",
        needed_tool="query_sqlite",
    ),
]


PROJECT_PROFILES: list[dict[str, str]] = [
    {
        "project_type": "a FastAPI REST service",
        "language": "python",
        "extension": ".py",
        "source_root": "app",
        "test_root": "tests",
    },
    {
        "project_type": "a Python CLI tool built with argparse",
        "language": "python",
        "extension": ".py",
        "source_root": "src",
        "test_root": "tests",
    },
    {
        "project_type": "a SQLite data pipeline",
        "language": "python",
        "extension": ".py",
        "source_root": "pipelines",
        "test_root": "tests",
    },
    {
        "project_type": "a Node/TypeScript package",
        "language": "typescript",
        "extension": ".ts",
        "source_root": "src",
        "test_root": "test",
    },
    {
        "project_type": "a Go command-line utility",
        "language": "go",
        "extension": ".go",
        "source_root": "cmd",
        "test_root": "internal",
    },
    {
        "project_type": "a Rust utility crate",
        "language": "rust",
        "extension": ".rs",
        "source_root": "src",
        "test_root": "tests",
    },
    {
        "project_type": "a Django web application",
        "language": "python",
        "extension": ".py",
        "source_root": "webapp",
        "test_root": "tests",
    },
    {
        "project_type": "a Flask microservice",
        "language": "python",
        "extension": ".py",
        "source_root": "service",
        "test_root": "tests",
    },
]

REPO_ADJECTIVES = [
    "brisk", "cobalt", "harbor", "lumen", "mosaic", "northstar", "orbit",
    "quartz", "ripple", "signal", "timber", "velvet", "willow", "zephyr",
]
REPO_NOUNS = [
    "ledger", "gateway", "planner", "indexer", "sync", "router", "worker",
    "collector", "tracker", "server", "client", "toolkit", "pipeline", "store",
]
DIRECTORY_WORDS = [
    "api", "auth", "billing", "core", "data", "domain", "etl", "handlers",
    "ingest", "internal", "jobs", "models", "ops", "orders", "payments",
    "reports", "routing", "search", "storage", "sync", "tasks", "users",
    "webhooks", "workers",
]
MODULE_WORDS = [
    "accounts", "archive", "audit", "batch", "cache", "catalog", "client",
    "config", "cursor", "dispatch", "events", "export", "filter", "flush",
    "gateway", "import", "index", "inventory", "loader", "merge", "metrics",
    "orders", "parser", "pricing", "queue", "retry", "router", "runner",
    "schema", "session", "shipping", "storage", "token", "upload", "webhook",
    "worker",
]
FUNCTION_VERBS = [
    "build", "cancel", "collect", "compute", "convert", "create", "decode",
    "dispatch", "enrich", "export", "fetch", "filter", "flush", "format",
    "handle", "import", "index", "load", "merge", "normalize", "parse",
    "process", "publish", "render", "resolve", "retry", "route", "serialize",
    "sync", "transform", "validate", "verify",
]
FUNCTION_NOUNS = [
    "account", "batch", "cache", "config", "cursor", "event", "export",
    "invoice", "job", "ledger", "manifest", "order", "payload", "permission",
    "price", "record", "report", "request", "response", "retry", "session",
    "shipment", "snapshot", "token", "upload", "user", "webhook", "worker",
]
TASK_TYPES = [
    "off-by-one loop error", "KeyError on a missing config field",
    "incorrect default CLI argument", "empty-input crash",
    "stale cache invalidation bug", "race condition in a background worker",
    "wrong sort order in a report query", "unvalidated request payload",
    "unhandled timeout in an HTTP client", "duplicate rows during an import",
    "timezone conversion bug", "memory leak from retained references",
    "broken pagination cursor", "incorrect path normalization",
    "missing dependency in the manifest", "flaky test from shared state",
    "unsafe file overwrite", "regression in a parser edge case",
]
REPO_EXTRA_WORDS = [
    "alpha", "beta", "delta", "east", "fast", "green", "light", "main",
    "mini", "next", "prime", "quick", "smart", "solar", "stable", "tiny",
]

_used_context_paths: set[str] = set()
_used_context_symbols: set[str] = set()


def _build_teacher_context(
    rng: random.Random,
    slice_type: SliceType,
    seed_instruction: str = "",
    expected_tool: str | None = None,
) -> dict[str, str]:
    """Generate fresh project, path, symbol and task context for a teacher call."""
    profile = rng.choice(PROJECT_PROFILES)
    extension = profile["extension"]
    source_root = profile["source_root"]
    test_root = profile["test_root"]

    source_path = ""
    file_stem = ""
    for _ in range(200):
        directory = rng.choice(DIRECTORY_WORDS)
        file_stem = f"{rng.choice(MODULE_WORDS)}_{rng.choice(MODULE_WORDS)}"
        candidate = f"{source_root}/{directory}/{file_stem}{extension}"
        if candidate not in _used_context_paths:
            source_path = candidate
            break
    if not source_path:
        source_path = (
            f"{source_root}/{directory}/{file_stem}_{rng.randrange(1000, 99999)}{extension}"
        )
    _used_context_paths.add(source_path)

    if extension == ".go":
        test_path = f"{test_root}/{file_stem}_test.go"
    elif extension == ".rs":
        test_path = f"{test_root}/{file_stem}_test.rs"
    elif extension in {".js", ".ts"}:
        test_path = f"{test_root}/{file_stem}.test{extension}"
    else:
        test_path = f"{test_root}/test_{file_stem}{extension}"

    function_name = ""
    for _ in range(200):
        candidate = f"{rng.choice(FUNCTION_VERBS)}_{rng.choice(FUNCTION_NOUNS)}"
        if candidate not in _used_context_symbols:
            function_name = candidate
            break
    if not function_name:
        function_name = f"{rng.choice(FUNCTION_VERBS)}_{rng.randrange(100, 9999)}"
    _used_context_symbols.add(function_name)

    class_name = "".join(part.capitalize() for part in file_stem.split("_")) + "Handler"
    repo_name = f"{rng.choice(REPO_ADJECTIVES)}-{rng.choice(REPO_NOUNS)}"
    task_type = rng.choice(TASK_TYPES)
    branch_prefix = rng.choice(["fix", "bugfix", "hotfix", "chore", "feat"])
    branch_slug = function_name.replace("_", "-")[:28]
    if seed_instruction.strip():
        seed = seed_instruction.strip()
    elif expected_tool is not None:
        seed = rng.choice(SEEDS_BY_TOOL.get(expected_tool, SAMPLE_SEEDS))
    else:
        seed = rng.choice(ABSTENTION_SEEDS)
    data_word = rng.choice(MODULE_WORDS)
    config_word = rng.choice(MODULE_WORDS)
    log_word = rng.choice(MODULE_WORDS)
    return {
        "project_type": profile["project_type"],
        "language": profile["language"],
        "repo_name": repo_name,
        "source_path": source_path,
        "test_path": test_path,
        "function_name": function_name,
        "class_name": class_name,
        "task_type": task_type,
        "branch_name": f"{branch_prefix}/{branch_slug}",
        "config_path": f"config/{config_word}.json",
        "db_path": f"data/{data_word}.sqlite3",
        "log_path": f"logs/{log_word}.log",
        "env_path": f"{rng.choice(['config', 'deploy', '.'])}/.env.example",
        "seed": seed,
        "style": rng.choice(["concise", "detailed", "ticket-style", "chat-style"]),
    }


@dataclass(frozen=True)
class Scenario:
    slice_type: SliceType
    tools: list[ToolSpec]
    messages: list[dict[str, str]]
    thought: str
    tool_call: dict[str, Any] | None
    response: str | None
    expected_tool: str | None
    teacher_context: dict[str, str] = field(default_factory=dict)
    authored_user_message: str | None = None


# Interleaved 20-step rotation preserving the 9 / 5 / 3 / 3 slice mix
# (45% dynamic_schema, 25% contrastive_distractor, 15% multi_turn, 15% abstention).
SLICE_ROTATION: list[SliceType] = [
    "dynamic_schema",
    "contrastive_distractor",
    "multi_turn",
    "abstention",
    "dynamic_schema",
    "contrastive_distractor",
    "dynamic_schema",
    "multi_turn",
    "dynamic_schema",
    "abstention",
    "contrastive_distractor",
    "dynamic_schema",
    "multi_turn",
    "contrastive_distractor",
    "dynamic_schema",
    "abstention",
    "dynamic_schema",
    "contrastive_distractor",
    "dynamic_schema",
    "dynamic_schema",
]
_slice_cursor = 0
_scenario_counter = 0
_teacher_cursor = 0
_pending_contrastive_row: dict[str, Any] | None = None
_LAST_TEACHER_PROVIDER_FAILED = False


def set_generation_position(rows_saved: int) -> None:
    """Align the slice rotation with already-saved rows when resuming."""
    global _slice_cursor, _scenario_counter, _pending_contrastive_row
    _slice_cursor = rows_saved % len(SLICE_ROTATION)
    _scenario_counter = rows_saved
    _pending_contrastive_row = None
    _used_context_paths.clear()
    _used_context_symbols.clear()


def next_slice_type() -> SliceType:
    global _slice_cursor
    slice_type = SLICE_ROTATION[_slice_cursor % len(SLICE_ROTATION)]
    _slice_cursor += 1
    return slice_type


def next_teacher_model() -> str:
    global _teacher_cursor
    model = TEACHER_MODELS[_teacher_cursor % len(TEACHER_MODELS)]
    _teacher_cursor += 1
    return model


def _ensure_tools_present(
    tools: list[ToolSpec],
    required: list[str],
    rng: random.Random,
) -> list[ToolSpec]:
    """Ensure tools referenced by prior conversation turns exist in the toolset."""
    result = list(tools)
    required_unique = list(dict.fromkeys(name for name in required if name))
    for name in required_unique:
        if any(tool.name == name for tool in result):
            continue
        if len(result) < 7:
            result.append(get_tool(name))
            continue
        protected = set(required_unique)
        for index in range(len(result) - 1, -1, -1):
            if result[index].name not in protected:
                result[index] = get_tool(name)
                break
        else:
            # All tools are protected; swap in the missing one anyway.
            result[-1] = get_tool(name)
    return result


def _history_tool_names(messages: list[dict[str, str]]) -> list[str]:
    names: list[str] = []
    for message in messages:
        if message.get("role") != "assistant":
            continue
        try:
            content = json.loads(message.get("content", ""))
        except json.JSONDecodeError:
            continue
        tool_call = content.get("tool_call") if isinstance(content, dict) else None
        if isinstance(tool_call, dict) and isinstance(tool_call.get("name"), str):
            names.append(tool_call["name"])
    return names


def _ensure_tool_absent(tools: list[ToolSpec], name: str | None, rng: random.Random) -> list[ToolSpec]:
    if name is None or all(tool.name != name for tool in tools):
        return tools
    used = {tool.name for tool in tools}
    replacements = [
        candidate
        for candidate in TRAIN_TOOL_NAMES
        if candidate not in used and candidate != name
    ]
    if not replacements:
        return [tool for tool in tools if tool.name != name]
    replacement = get_tool(sorted(replacements)[rng.randrange(len(replacements))])
    return [replacement if tool.name == name else tool for tool in tools]


def build_scenario(
    slice_type: SliceType,
    rng: random.Random,
    seed_instruction: str = "",
) -> Scenario:
    """Build a deterministic fallback scenario and fresh teacher context.

    The static messages/tool_call/response are used only by ``_template_row``
    as an offline fallback. Teachers receive ``teacher_context`` and author
    fresh prompts and multi-turn histories for every call.
    """
    k = rng.randint(4, 7)

    if slice_type == "dynamic_schema":
        name = rng.choice(TRAIN_TOOL_NAMES)
        template = TOOL_TEMPLATES[name]
        tools = sample_tools(name, "train_eval", rng, k=k)
        teacher_context = _build_teacher_context(
            rng,
            slice_type,
            seed_instruction,
            expected_tool=name,
        )
        return Scenario(
            slice_type=slice_type,
            tools=tools,
            messages=[{"role": "user", "content": template.prompt}],
            thought=template.thought,
            tool_call={"name": name, "arguments": dict(template.arguments)},
            response=None,
            expected_tool=name,
            teacher_context=teacher_context,
        )

    if slice_type == "contrastive_distractor":
        name, prompt = rng.choice(CONTRASTIVE_CASES)
        template = TOOL_TEMPLATES[name]
        tools = sample_tools(name, "train_eval", rng, k=k)
        teacher_context = _build_teacher_context(
            rng,
            slice_type,
            seed_instruction,
            expected_tool=name,
        )
        return Scenario(
            slice_type=slice_type,
            tools=tools,
            messages=[{"role": "user", "content": prompt}],
            thought=template.thought,
            tool_call={"name": name, "arguments": dict(template.arguments)},
            response=None,
            expected_tool=name,
            teacher_context=teacher_context,
        )

    if slice_type == "multi_turn":
        case = rng.choice(MULTI_TURN_CASES)
        tools = sample_tools(case.expected_tool, "train_eval", rng, k=k)
        tools = _ensure_tools_present(tools, _history_tool_names(list(case.messages)), rng)
        teacher_context = _build_teacher_context(
            rng,
            slice_type,
            seed_instruction,
            expected_tool=case.expected_tool,
        )
        return Scenario(
            slice_type=slice_type,
            tools=tools,
            messages=[dict(message) for message in case.messages],
            thought=case.thought,
            tool_call=(
                None
                if case.expected_tool is None
                else {"name": case.expected_tool, "arguments": dict(case.arguments or {})}
            ),
            response=case.response,
            expected_tool=case.expected_tool,
            teacher_context=teacher_context,
        )

    case = rng.choice(ABSTENTION_CASES)
    tools = sample_tools(None, "train_eval", rng, k=k)
    tools = _ensure_tool_absent(tools, case.needed_tool, rng)
    teacher_context = _build_teacher_context(
        rng,
        "abstention",
        seed_instruction,
        expected_tool=None,
    )
    return Scenario(
        slice_type="abstention",
        tools=tools,
        messages=[{"role": "user", "content": case.prompt}],
        thought=case.thought,
        tool_call=None,
        response=case.response,
        expected_tool=None,
        teacher_context=teacher_context,
    )


def strip_outer_fences(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2 and lines[-1].strip() == "```":
            return "\n".join(lines[1:-1]).strip()
    return text


def strip_fences(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    return cleaned


def normalize_prompt(prompt: str) -> str:
    return prompt.strip().casefold()


def row_dedup_key(row: dict[str, Any]) -> tuple[str, tuple[str, ...], str]:
    """Hash key that keeps contrastive pairs with different toolsets."""
    prompt = row.get("prompt")
    if not isinstance(prompt, str):
        prompt = ""
        for message in row.get("messages") or []:
            if isinstance(message, dict) and message.get("role") == "user":
                prompt = str(message.get("content", ""))
                break
    tools = row.get("tools") or []
    tool_names = tuple(
        sorted(
            str(tool.get("name", ""))
            for tool in tools
            if isinstance(tool, dict)
        )
    )
    return (normalize_prompt(prompt), tool_names, str(row.get("slice_type", "")))


def load_existing_keys_from_rows(
    rows: list[dict[str, Any]],
) -> set[tuple[str, tuple[str, ...], str]]:
    return {row_dedup_key(row) for row in rows if isinstance(row, dict)}


def load_existing_keys(path: Path = OUTPUT_FILE) -> set[tuple[str, tuple[str, ...], str]]:
    keys: set[tuple[str, tuple[str, ...], str]] = set()
    if not path.exists():
        return keys

    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                print(f"[WARN] Skipping malformed JSON in {path} at line {line_number}: {exc}")
                continue
            if isinstance(row, dict):
                keys.add(row_dedup_key(row))
    return keys


def load_existing_prompts(path: Path = OUTPUT_FILE) -> set[str]:
    """v1 helper retained for compatibility."""
    return {key[0] for key in load_existing_keys(path)}


def create_checkpoint(target_valid_rows: int = 1000) -> RecoveryCheckpoint:
    return RecoveryCheckpoint(
        batch_id=uuid.uuid4().hex,
        target_valid_rows=target_valid_rows,
        saved=0,
        attempts=0,
        revision=0,
    )


def update_generation_status(
    status: str | None = None,
    checkpoint: RecoveryCheckpoint | None = None,
    **updates: object,
) -> None:
    with GENERATION_STATUS_LOCK:
        if status is not None:
            GENERATION_STATUS["status"] = status
        if checkpoint is not None:
            GENERATION_STATUS.update(
                saved=checkpoint.saved,
                target=checkpoint.target_valid_rows,
                attempts=checkpoint.attempts,
                revision=checkpoint.revision,
            )
        GENERATION_STATUS.update(updates)


def validate_snapshot(payload: object) -> DatasetSnapshot:
    snapshot = DatasetSnapshot.model_validate(payload)
    for line_number, line in enumerate(snapshot.dataset.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            validate_dataset_row(json.loads(line))
        except (json.JSONDecodeError, ValidationError) as exc:
            raise ValueError(f"Invalid dataset row at line {line_number}: {exc}") from exc
    return snapshot


def write_restored_dataset(contents: str) -> None:
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    temporary_file = OUTPUT_FILE.with_name(f"{OUTPUT_FILE.name}.restore.tmp")
    try:
        temporary_file.write_text(contents, encoding="utf-8")
        temporary_file.replace(OUTPUT_FILE)
    finally:
        temporary_file.unlink(missing_ok=True)


def make_dataset_snapshot() -> dict:
    if not RECOVERY_READY.is_set():
        raise RuntimeError("Recovery has not completed")
    with DATASET_LOCK:
        if CURRENT_CHECKPOINT is None:
            raise RuntimeError("Generation checkpoint is not initialized")
        dataset = OUTPUT_FILE.read_text(encoding="utf-8") if OUTPUT_FILE.exists() else ""
        return DatasetSnapshot(
            dataset=dataset,
            checkpoint=CURRENT_CHECKPOINT,
        ).model_dump()


def worker_request(path: str, method: str = "GET", payload: dict | None = None) -> bytes:
    if not BACKUP_ENABLED:
        raise RuntimeError("Cloudflare backup is not configured")
    body = (
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        if payload is not None
        else None
    )
    request = Request(
        f"{BACKUP_WORKER_URL}/{path.lstrip('/')}",
        data=body,
        headers={
            "Authorization": f"Bearer {BACKUP_TOKEN}",
            "User-Agent": "lfm-distill-generator/2.0",
            **({"Content-Type": "application/json"} if body is not None else {}),
        },
        method=method,
    )
    with urlopen(request, timeout=30) as response:
        return response.read()


def restore_remote_checkpoint() -> RecoveryCheckpoint | None:
    if not BACKUP_ENABLED:
        return None

    retry_number = 0
    while True:
        try:
            response = json.loads(worker_request("restore"))
            if not isinstance(response, dict) or "snapshot" not in response:
                raise ValueError("Invalid response from Cloudflare restore endpoint")
            if response["snapshot"] is None:
                print("[INFO] No Cloudflare checkpoint found; starting a new batch.", flush=True)
                return None

            snapshot = validate_snapshot(response["snapshot"])
            with DATASET_LOCK:
                write_restored_dataset(snapshot.dataset)
            print(
                f"[INFO] Restored batch {snapshot.checkpoint.batch_id} "
                f"at revision {snapshot.checkpoint.revision}.",
                flush=True,
            )
            return snapshot.checkpoint
        except (URLError, TimeoutError, OSError) as exc:
            retry_number += 1
            delay = min(RETRY_BASE_SECONDS * (2 ** min(retry_number - 1, 10)), MAX_RETRY_SECONDS)
            print(
                f"[WARN] Cloudflare restore failed: {exc}. Retrying in {delay:g}s "
                f"(retry {retry_number}).",
                flush=True,
            )
            time.sleep(delay)


def persist_current_checkpoint() -> bool:
    if not BACKUP_ENABLED:
        return False
    for retry_number in range(1, 4):
        try:
            worker_request("checkpoint", method="POST", payload=make_dataset_snapshot())
            update_generation_status(
                backup_error=None,
                last_backup_at=datetime.now(timezone.utc).isoformat(),
            )
            return True
        except (URLError, TimeoutError, OSError, RuntimeError) as exc:
            delay = min(2 ** retry_number, 5)
            print(
                f"[WARN] Cloudflare checkpoint sync failed: {exc} "
                f"(retry {retry_number}/3).",
                flush=True,
            )
            if retry_number < 3:
                time.sleep(delay)
            else:
                update_generation_status(backup_error=str(exc))
    return False


def is_retryable_api_error(exc: APIError) -> bool:
    if isinstance(exc, APIConnectionError):
        return True
    if isinstance(exc, APIStatusError):
        return exc.status_code in {408, 409, 429} or exc.status_code >= 500
    return False


def retry_delay_seconds(exc: APIError, retry_number: int) -> float:
    if isinstance(exc, APIStatusError):
        retry_after = exc.response.headers.get("retry-after")
        if retry_after:
            try:
                delay = float(retry_after)
            except ValueError:
                try:
                    retry_at = parsedate_to_datetime(retry_after)
                    if retry_at.tzinfo is None:
                        retry_at = retry_at.replace(tzinfo=timezone.utc)
                    delay = (retry_at - datetime.now(timezone.utc)).total_seconds()
                except (TypeError, ValueError, OverflowError):
                    delay = 0
            else:
                return min(max(delay, 1), MAX_RETRY_SECONDS)
            if delay > 0:
                return min(max(delay, 1), MAX_RETRY_SECONDS)

    exponent = min(retry_number - 1, 10)
    return min(RETRY_BASE_SECONDS * (2 ** exponent), MAX_RETRY_SECONDS)


def _client_for(provider: str) -> OpenAI:
    settings = PROVIDER_SETTINGS[provider]
    if not settings["api_key"]:
        key_name = "OPENROUTER_API_KEY" if provider == "openrouter" else "FREELLMAPI_KEY"
        raise RuntimeError(f"Missing {key_name}; set it in the environment or .env file")
    client = CLIENTS.get(provider)
    if client is None:
        client = OpenAI(
            api_key=settings["api_key"],
            base_url=settings["base_url"],
            max_retries=0,
            timeout=60.0,
        )
        CLIENTS[provider] = client
    return client


def request_completion(
    provider: str,
    messages: list[dict[str, str]],
    model: str | None = None,
):
    retry_number = 0
    while True:
        try:
            settings = PROVIDER_SETTINGS[provider]
            request_options: dict[str, Any] = {
                "model": model if provider == "openrouter" and model else settings["model"],
                "temperature": 0.7,
                "messages": messages,
            }
            if "extra_body" in settings:
                request_options["extra_body"] = settings["extra_body"]
            return _client_for(provider).chat.completions.create(**request_options)
        except APIError as exc:
            if not is_retryable_api_error(exc):
                raise
            retry_number += 1
            if (
                provider == PRIMARY_PROVIDER
                and len(PROVIDER_ORDER) > 1
                and retry_number >= MAX_PRIMARY_RETRIES
            ):
                raise
            delay = retry_delay_seconds(exc, retry_number)
            print(
                f"[WARN] Temporary {provider} API error: {exc}. "
                f"Retrying in {delay:g}s (retry {retry_number})."
            )
            time.sleep(delay)


def _teacher_completion(
    messages: list[dict[str, str]],
    model: str,
) -> tuple[str | None, str]:
    for index, provider in enumerate(PROVIDER_ORDER):
        settings = PROVIDER_SETTINGS[provider]
        try:
            response = request_completion(provider, messages, model=model)
            content = response.choices[0].message.content or ""
            response_model = getattr(response, "model", None)
            if not isinstance(response_model, str) or not response_model.strip():
                if provider == "freellmapi":
                    response_model = settings["model"]
                else:
                    response_model = model or settings["model"]
            return content, str(response_model).strip()
        except (APIError, RuntimeError) as exc:
            if index == len(PROVIDER_ORDER) - 1:
                print(f"[WARN] Teacher {model} failed: {exc}")
                return None, ""
            next_provider = PROVIDER_ORDER[index + 1]
            print(f"[WARN] {provider} API failed: {exc}. Falling back to {next_provider}.")
    return None, ""


def _teacher_system_prompt() -> str:
    return (
        "You are a synthetic dataset generator that creates realistic developer-agent "
        "interactions for a coding assistant.\n"
        "You will receive a project brief, a target task idea, and a reference block titled "
        "[STUDENT SYSTEM PROMPT & TOOL SCHEMAS] that describes the coding assistant and its "
        "available tools. Treat that block as reference material only; never copy it into the "
        "conversation you write.\n\n"
        "Return one JSON object with exactly these four keys: \"messages\", \"thought\", "
        "\"tool_call\", \"response\".\n\n"
        "Rules:\n"
        "- messages[0][\"content\"] MUST be written in the first-person voice of a software "
        "engineer working on the codebase. It is a natural developer message (asking for an "
        "inspection, fix, command result, review, or explanation), never meta-instructions "
        "about generating data, slices, schemas, seeds, or output formats.\n"
        "- Except when a three-turn history is explicitly requested, \"messages\" contains "
        "exactly that one user message.\n"
        "- \"thought\", \"tool_call\", and \"response\" represent the coding assistant "
        "replying to that engineer, following the exact three-key contract from the student "
        "reference.\n"
        "- Write \"thought\" strictly in the first-person voice of the coding assistant "
        "reasoning about the user's request and the available tools. Never mention "
        "\"scenario\", \"instructions\", \"expected tool\", or \"prompt requirements\" in "
        "\"thought\".\n"
        "- When \"tool_call\" is an object, \"response\" must be null and the arguments must "
        "satisfy the tool's JSON Schema exactly. When \"tool_call\" is null, \"response\" "
        "must be a concise helpful string.\n"
        "- Never call edit_file unless the exact old_text snippet is already visible in the "
        "conversation.\n"
        "- Keep every message in the engineer's realistic voice with zero meta-prompt wording."
    )


def _teacher_user_message(scenario: Scenario) -> str:
    context = scenario.teacher_context or {}
    style = context.get("style", "concise")
    style_intro = {
        "concise": "The engineer's message should be concise and natural.",
        "detailed": "The engineer's message should include concrete context and constraints.",
        "ticket-style": "The engineer's message should read like a realistic bug ticket or issue note.",
        "chat-style": "The engineer's message should sound like a natural chat message from a teammate.",
    }.get(style, "The engineer's message should sound natural and realistic.")
    active_tools = ", ".join(tool.name for tool in scenario.tools)
    lines = [
        f"Prepare a realistic developer-agent interaction in the {context.get('repo_name', 'sample-repo')} repository.",
        style_intro,
        "",
        "Project context:",
        f"- Project type: {context.get('project_type', 'a Python project')}",
        f"- Language: {context.get('language', 'python')}",
        f"- Source file: {context.get('source_path', 'src/app.py')}",
        f"- Test file: {context.get('test_path', 'tests/test_app.py')}",
        f"- Related paths: config={context.get('config_path', 'config/app.json')}, "
        f"db={context.get('db_path', 'data/app.db')}, "
        f"log={context.get('log_path', 'logs/app.log')}, "
        f"env={context.get('env_path', '.env.example')}",
        f"- Primary symbol: {context.get('function_name', 'parse_config')} "
        f"(class {context.get('class_name', 'ConfigLoader')})",
        f"- Task focus: {context.get('task_type', 'incorrect behaviour in an edge case')}",
        f"- Suggested branch: {context.get('branch_name', 'fix/config-parser')}",
        f"- Task idea: {context.get('seed', ABSTENTION_SEEDS[0])}",
        f"- Active tool names: {active_tools}",
        "",
        "Conversation shape:",
    ]

    if scenario.slice_type == "multi_turn":
        lines.extend(
            [
                "Create a three-turn history in \"messages\":",
                "1. role \"user\": a first-person message from the software engineer.",
                "2. role \"assistant\": content is a JSON string with exactly the keys "
                "\"thought\", \"tool_call\", \"response\"; its tool_call must use one of the "
                "active tools listed above and its response must be null.",
                "3. role \"tool\": a realistic tool result for that call.",
                "Top-level thought/tool_call/response are the assistant's next reply after "
                "that tool result.",
            ]
        )
    else:
        lines.extend(
            [
                "Write exactly one user message: "
                "[{\"role\": \"user\", \"content\": \"...\"}].",
                "messages[0][\"content\"] must be the engineer's own realistic first-person "
                "message to the coding assistant, never instructions about JSON output, "
                "datasets, slices, or schemas.",
            ]
        )

    if scenario.authored_user_message is not None:
        lines.extend(
            [
                "",
                "The engineer's message is already fixed for this paired scenario; keep "
                "messages[0][\"content\"] exactly equal to:",
                json.dumps(scenario.authored_user_message, ensure_ascii=False),
            ]
        )
        if scenario.slice_type == "contrastive_distractor":
            lines.append(
                "The assistant's toolset has changed in this paired scenario; still choose "
                "the best action for the tools in the reference block below."
            )
    elif scenario.slice_type == "contrastive_distractor":
        lines.append(
            "Choose a request where the intended tool is clearly the best action even though "
            "similar tools appear in the reference block below."
        )

    if scenario.expected_tool is None:
        lines.extend(
            [
                "",
                "Assistant target behavior: no tool is appropriate. Set tool_call to null and "
                "put a helpful non-empty explanation in response.",
            ]
        )
    else:
        lines.extend(
            [
                "",
                f"Assistant target behavior: call the `{scenario.expected_tool}` tool with "
                "JSON-Schema-valid arguments.",
                "If calling edit_file, include the exact old_text snippet verbatim inside the "
                "conversation messages.",
            ]
        )

    lines.extend(
        [
            "",
            "Write \"thought\" strictly in the first-person voice of the coding assistant "
            "reasoning about the user's request and the available tools. Never mention "
            "\"scenario\", \"instructions\", \"expected tool\", or \"prompt requirements\" "
            "inside \"thought\".",
            "",
            "[STUDENT SYSTEM PROMPT & TOOL SCHEMAS]",
            render_system_prompt(scenario.tools),
            "[/STUDENT SYSTEM PROMPT & TOOL SCHEMAS]",
            "",
            "Output exactly one raw JSON object with these four keys and nothing else: "
            '{"messages": [...], "thought": "...", "tool_call": {...} or null, '
            '"response": null or "..."}',
            "Do not include markdown fences or prose outside the JSON. The thought, tool_call "
            "and response values must obey the exact three-key assistant contract: response "
            "is null when tool_call is an object, response is a non-empty string when "
            "tool_call is null, and arguments match the tool schema exactly.",
        ]
    )
    return "\n".join(lines)


META_LEAK_MARKERS: tuple[str, ...] = (
    "training example",
    "domain & codebase context",
    "messages requirement",
    "expected next tool",
    "expected final action",
    "return only one raw json",
    "slice type",
    "seed idea",
    "student system prompt",
    "available tools in this row",
)


def _validate_teacher_messages(
    messages: Any,
    scenario: Scenario,
) -> list[dict[str, str]]:
    if not isinstance(messages, list):
        raise ValueError("messages must be a list")
    if scenario.slice_type == "multi_turn":
        if len(messages) != 3:
            raise ValueError("multi_turn messages must contain exactly 3 turns")
        expected_roles = ["user", "assistant", "tool"]
    else:
        if len(messages) != 1:
            raise ValueError("messages must contain exactly 1 turn for this slice")
        expected_roles = ["user"]

    clean: list[dict[str, str]] = []
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise ValueError(f"message {index} must be an object")
        if not {"role", "content"}.issubset(message):
            raise ValueError(f"message {index} must include role and content")
        if message.get("role") != expected_roles[index]:
            raise ValueError(f"message {index} must have role {expected_roles[index]!r}")
        content = message.get("content")
        if (
            index == 1
            and expected_roles[index] == "assistant"
            and isinstance(content, dict)
        ):
            normalized = dict(content)
            if "response" not in normalized and isinstance(
                normalized.get("tool_call"), dict
            ):
                normalized["response"] = None
            content = json.dumps(normalized, ensure_ascii=False)
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"message {index} content must be a non-empty string")
        lowered = content.casefold()
        for marker in META_LEAK_MARKERS:
            if marker in lowered:
                raise ValueError(
                    f"message {index} contains meta-prompt leakage marker {marker!r}"
                )
        clean.append({"role": expected_roles[index], "content": content})

    if len(clean) == 3:
        history = parse_and_validate_assistant_json(clean[1]["content"], scenario.tools)
        if not isinstance(history["tool_call"], dict):
            raise ValueError("multi_turn assistant history must call an available tool")
    return clean


def _parse_teacher_scenario_output(
    raw: str,
    scenario: Scenario,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    text = strip_outer_fences(raw)
    if not text:
        raise ValueError("teacher output is empty")
    if text.startswith("```") or text.endswith("```"):
        raise ValueError("markdown fences are not allowed")
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON: {exc.msg}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("teacher output must be a JSON object")
    expected_keys = {"messages", "thought", "tool_call", "response"}
    if set(parsed) != expected_keys:
        raise ValueError(
            f"expected exactly keys {sorted(expected_keys)}, got {sorted(parsed)}"
        )

    messages = _validate_teacher_messages(parsed["messages"], scenario)
    assistant = parse_and_validate_assistant_json(
        json.dumps(
            {
                "thought": parsed["thought"],
                "tool_call": parsed["tool_call"],
                "response": parsed["response"],
            },
            ensure_ascii=False,
        ),
        scenario.tools,
    )
    return messages, assistant


def _try_teacher_row(scenario: Scenario, model: str) -> TrainingRowV2 | None:
    global _LAST_TEACHER_PROVIDER_FAILED
    _LAST_TEACHER_PROVIDER_FAILED = False
    messages = [
        {"role": "system", "content": _teacher_system_prompt()},
        {"role": "user", "content": _teacher_user_message(scenario)},
    ]
    completion = _teacher_completion(messages, model)
    if isinstance(completion, tuple):
        raw, actual_model = completion
    else:
        raw, actual_model = completion, model
    if raw is None:
        _LAST_TEACHER_PROVIDER_FAILED = True
        return None
    actual_model = actual_model or model
    try:
        authored_messages, parsed = _parse_teacher_scenario_output(raw, scenario)
        if scenario.authored_user_message is not None:
            authored_messages = [dict(message) for message in authored_messages]
            authored_messages[0]["content"] = scenario.authored_user_message
    except ValueError as exc:
        print(f"[SKIP] Invalid teacher output: {exc}")
        return None

    thought_lower = parsed["thought"].casefold()
    for marker in THOUGHT_META_LEAK_MARKERS:
        if marker in thought_lower:
            print(
                f"[SKIP] Teacher thought contains meta-reasoning leakage marker {marker!r}."
            )
            return None

    tool_call = parsed["tool_call"]
    predicted = tool_call["name"] if isinstance(tool_call, dict) else None
    if predicted != scenario.expected_tool:
        print(
            f"[SKIP] Teacher chose {predicted!r}, expected {scenario.expected_tool!r}."
        )
        return None

    try:
        return TrainingRowV2(
            slice_type=scenario.slice_type,
            tools=[tool.model_dump() for tool in scenario.tools],
            messages=authored_messages,
            prompt=authored_messages[0]["content"],
            thought=parsed["thought"],
            tool_call=tool_call,
            response=parsed["response"],
            teacher_model=actual_model,
        )
    except ValidationError as exc:
        print(f"[SKIP] Teacher row failed validation: {exc}")
        return None


def _confusable_alternatives(tool_name: str) -> list[str]:
    names: set[str] = set()
    for group in DISTRACTOR_GROUPS:
        if tool_name in group:
            names |= {
                candidate
                for candidate in group
                if candidate != tool_name and candidate in TRAIN_TOOL_NAMES
            }
    return sorted(names)


def _build_contrastive_alternate_scenario(
    primary: Scenario,
    rng: random.Random,
    authored_user_message: str,
) -> Scenario:
    assert primary.expected_tool is not None
    primary_name = primary.expected_tool
    alternatives = _confusable_alternatives(primary_name)
    k = rng.randint(4, 7)

    if alternatives and rng.random() < 0.6:
        alt_name = rng.choice(alternatives)
        tools = sample_tools(alt_name, "train_eval", rng, k=k)
        tools = _ensure_tool_absent(tools, primary_name, rng)
        expected_tool: str | None = alt_name
    else:
        sample_target = rng.choice(alternatives) if alternatives else None
        tools = sample_tools(sample_target, "train_eval", rng, k=k)
        tools = _ensure_tool_absent(tools, primary_name, rng)
        expected_tool = None

    return replace(
        primary,
        tools=tools,
        messages=[{"role": "user", "content": authored_user_message}],
        thought=(
            "The primary tool is unavailable, so I must use the best remaining option."
            if expected_tool is not None
            else "The required tool is not available in this toolset, so I should abstain."
        ),
        tool_call=(
            None
            if expected_tool is None
            else {"name": expected_tool, "arguments": {}},
        ),
        response=(
            "I cannot complete that request with the available tools."
            if expected_tool is None
            else None
        ),
        expected_tool=expected_tool,
        authored_user_message=authored_user_message,
    )


def _try_teacher_contrastive_pair(
    scenario: Scenario,
    model: str,
    rng: random.Random,
) -> tuple[TrainingRowV2, TrainingRowV2] | None:
    primary_row = _try_teacher_row(scenario, model)
    if primary_row is None:
        return None
    authored_user_message = primary_row.messages[0]["content"]
    alternate_scenario = _build_contrastive_alternate_scenario(
        scenario,
        rng,
        authored_user_message,
    )
    alternate_row = _try_teacher_row(alternate_scenario, model)
    if alternate_row is None:
        return None
    return primary_row, alternate_row


def _template_row(scenario: Scenario) -> TrainingRowV2:
    return TrainingRowV2(
        slice_type=scenario.slice_type,
        tools=[tool.model_dump() for tool in scenario.tools],
        messages=scenario.messages,
        prompt=scenario.messages[0]["content"],
        thought=scenario.thought,
        tool_call=scenario.tool_call,
        response=scenario.response,
        teacher_model="template",
    )


def _fallback_row(scenario: Scenario) -> dict | None:
    try:
        return _template_row(scenario).model_dump()
    except ValidationError as exc:
        print(f"[SKIP] Template row failed validation: {exc}")
        return None


def generate_one(seed_instruction: str) -> dict | None:
    """Generate one v2 row, rotating slices and teachers.

    Teachers author fresh user prompts / histories. ``_template_row`` is used
    strictly as an offline fallback when ``TEMPLATE_ONLY`` is enabled or all
    API providers fail; invalid teacher output is rejected so the caller can
    retry.
    """
    global _scenario_counter, _slice_cursor, _pending_contrastive_row
    global _LAST_TEACHER_PROVIDER_FAILED
    slice_type = SLICE_ROTATION[_slice_cursor % len(SLICE_ROTATION)]
    rng = random.Random(f"{seed_instruction}|{slice_type}|{_scenario_counter}")
    _scenario_counter += 1
    scenario = build_scenario(slice_type, rng, seed_instruction=seed_instruction)

    if TEMPLATE_ONLY:
        _pending_contrastive_row = None
        row = _fallback_row(scenario)
        if row is not None:
            _slice_cursor += 1
        return row

    if slice_type == "contrastive_distractor":
        if _pending_contrastive_row is not None:
            pending_row = _pending_contrastive_row
            _pending_contrastive_row = None
            _slice_cursor += 1
            return pending_row
        teacher_model = next_teacher_model()
        _LAST_TEACHER_PROVIDER_FAILED = False
        pair = _try_teacher_contrastive_pair(scenario, teacher_model, rng)
        if pair is not None:
            primary_row, alternate_row = pair
            _pending_contrastive_row = alternate_row.model_dump()
            _slice_cursor += 1
            return primary_row.model_dump()
        if not _LAST_TEACHER_PROVIDER_FAILED:
            return None
        row = _fallback_row(scenario)
        if row is not None:
            _slice_cursor += 1
        return row

    teacher_model = next_teacher_model()
    _LAST_TEACHER_PROVIDER_FAILED = False
    row = _try_teacher_row(scenario, teacher_model)
    if row is not None:
        _slice_cursor += 1
        return row.model_dump()
    if not _LAST_TEACHER_PROVIDER_FAILED:
        return None
    fallback = _fallback_row(scenario)
    if fallback is not None:
        _slice_cursor += 1
    return fallback


def main(
    target_valid_rows: int = 100,
    recovery_state: RecoveryCheckpoint | None = None,
) -> None:
    global CURRENT_CHECKPOINT

    checkpoint = recovery_state or create_checkpoint(target_valid_rows)
    if checkpoint.completed:
        with DATASET_LOCK:
            CURRENT_CHECKPOINT = checkpoint
        RECOVERY_READY.set()
        update_generation_status("completed", checkpoint, recovery_ready=True)
        print(
            f"[INFO] Batch {checkpoint.batch_id} already completed "
            f"({checkpoint.saved}/{checkpoint.target_valid_rows} rows). Staying idle.",
            flush=True,
        )
        return
    target_valid_rows = checkpoint.target_valid_rows

    saved = checkpoint.saved
    attempts = checkpoint.attempts
    max_attempts = target_valid_rows * 4
    existing_keys = load_existing_keys(OUTPUT_FILE)
    set_generation_position(len(existing_keys))
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with DATASET_LOCK:
        CURRENT_CHECKPOINT = checkpoint
    RECOVERY_READY.set()
    update_generation_status("running", checkpoint, recovery_ready=True)

    with OUTPUT_FILE.open("a", encoding="utf-8") as f:
        while saved < target_valid_rows and attempts < max_attempts:
            seed = ""
            attempts += 1
            with DATASET_LOCK:
                checkpoint = CURRENT_CHECKPOINT.model_copy(
                    update={"attempts": attempts, "revision": CURRENT_CHECKPOINT.revision + 1}
                )
                CURRENT_CHECKPOINT = checkpoint
            update_generation_status(checkpoint=checkpoint)
            try:
                row = generate_one(seed)
            except APIError as exc:
                print(f"[WARN] API providers failed on attempt {attempts}: {exc}")
                time.sleep(RETRY_BASE_SECONDS)
                continue

            if row is not None:
                key = row_dedup_key(row)
                if key in existing_keys:
                    print(f"[SKIP] Duplicate row for prompt: {row.get('prompt')}")
                    time.sleep(1.5)
                    continue

                with DATASET_LOCK:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()
                    checkpoint = CURRENT_CHECKPOINT.model_copy(
                        update={
                            "saved": saved + 1,
                            "revision": CURRENT_CHECKPOINT.revision + 1,
                        }
                    )
                    CURRENT_CHECKPOINT = checkpoint
                existing_keys.add(key)
                saved += 1
                tool_call = row.get("tool_call")
                label = tool_call.get("name") if isinstance(tool_call, dict) else "null"
                print(f"[SAVED {saved}/{target_valid_rows}] -> {label}")
                update_generation_status(checkpoint=checkpoint)
                persist_current_checkpoint()

            time.sleep(1.5)

    with DATASET_LOCK:
        checkpoint = CURRENT_CHECKPOINT.model_copy(
            update={"completed": True, "revision": CURRENT_CHECKPOINT.revision + 1}
        )
        CURRENT_CHECKPOINT = checkpoint
    update_generation_status(checkpoint=checkpoint)
    persist_current_checkpoint()
    print(f"Done. Saved {saved} valid rows to {OUTPUT_FILE}.")


class StatusHandler(BaseHTTPRequestHandler):
    def send_json(self, status_code: int, payload: dict) -> None:
        response_body = json.dumps(payload).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(response_body)))
        self.end_headers()
        self.wfile.write(response_body)

    def authorized(self) -> bool:
        authorization = self.headers.get("Authorization", "")
        return BACKUP_ENABLED and hmac.compare_digest(
            authorization, f"Bearer {BACKUP_TOKEN}"
        )

    def do_GET(self) -> None:
        if self.path == "/snapshot":
            if not self.authorized():
                self.send_json(401, {"error": "unauthorized"})
                return
            if not RECOVERY_READY.is_set():
                self.send_json(503, {"error": "recovery is not ready"})
                return
            try:
                self.send_json(200, make_dataset_snapshot())
            except (OSError, RuntimeError) as exc:
                self.send_json(500, {"error": f"could not create snapshot: {exc}"})
            return

        if self.path not in {"/", "/health", "/status"}:
            self.send_error(404)
            return

        with GENERATION_STATUS_LOCK:
            status = dict(GENERATION_STATUS)
        self.send_json(200, status)


def run_web_service() -> None:
    def generate_dataset() -> None:
        update_generation_status("restoring", recovery_ready=False)
        try:
            recovery_state = restore_remote_checkpoint()
            target_rows = int(os.getenv("TARGET_VALID_ROWS", "1500"))
            main(target_valid_rows=target_rows, recovery_state=recovery_state)
        except Exception as exc:
            print(f"[ERROR] Dataset generation stopped: {exc}", flush=True)
            update_generation_status("failed", error=str(exc))
        else:
            update_generation_status("completed")

    port = int(os.getenv("PORT", "8000"))
    server = ThreadingHTTPServer(("0.0.0.0", port), StatusHandler)
    threading.Thread(target=generate_dataset, daemon=True).start()
    print(f"Status server listening on port {port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    if "--web" in sys.argv[1:]:
        run_web_service()
    else:
        main(target_valid_rows=1000)
