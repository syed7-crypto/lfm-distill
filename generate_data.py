import json
import os
import sys
import threading
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Literal, Union

from dotenv import load_dotenv
from openai import APIConnectionError, APIError, APIStatusError, OpenAI
from pydantic import BaseModel, Field, ValidationError

load_dotenv()

PRIMARY_PROVIDER = os.getenv("LLM_PROVIDER", "openrouter").strip().casefold()
PROVIDER_SETTINGS = {
    "openrouter": {
        "api_key": os.getenv("OPENROUTER_API_KEY"),
        "base_url": "https://openrouter.ai/api/v1",
        "model": "nvidia/nemotron-3.5-lightning:free",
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
if not PROVIDER_SETTINGS[PRIMARY_PROVIDER]["api_key"]:
    key_name = "OPENROUTER_API_KEY" if PRIMARY_PROVIDER == "openrouter" else "FREELLMAPI_KEY"
    raise RuntimeError(f"Missing {key_name}; set it in the environment or .env file")

PROVIDER_ORDER = [PRIMARY_PROVIDER]
FALLBACK_PROVIDER = "freellmapi" if PRIMARY_PROVIDER == "openrouter" else "openrouter"
if PROVIDER_SETTINGS[FALLBACK_PROVIDER]["api_key"]:
    PROVIDER_ORDER.append(FALLBACK_PROVIDER)

CLIENTS = {
    provider: OpenAI(
        api_key=settings["api_key"],
        base_url=settings["base_url"],
        max_retries=0,
        timeout=60.0,
    )
    for provider, settings in PROVIDER_SETTINGS.items()
    if settings["api_key"]
}

RETRY_BASE_SECONDS = 5
MAX_RETRY_SECONDS = 300
MAX_PRIMARY_RETRIES = 3
OUTPUT_FILE = Path(os.getenv("DATASET_PATH", "dataset.jsonl").strip() or "dataset.jsonl")
GENERATION_STATUS = {"status": "starting"}
GENERATION_STATUS_LOCK = threading.Lock()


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
    # Edge cases and unexpected input
    "Create a Python bug-fix task where a function crashes on an empty list. The assistant must inspect the implementation before fixing it.",
    "Create a task where a JSON configuration is missing an expected key and a Python script raises a KeyError.",
    "Create a task where a function receives None instead of a valid string and fails with a TypeError.",
    "Create a task involving an empty or malformed YAML configuration that causes a Python application to fail during startup.",

    # Tracebacks and test failures
    "Create a task where a Python script crashes with FileNotFoundError. The assistant must inspect the file-handling logic before making a targeted fix.",
    "Create a task where pytest reports an assertion failure. The assistant must run the relevant test, inspect the failure and fix the underlying issue.",
    "Create a task where a CLI application exits with a non-zero status because an invalid argument is not handled correctly.",
    "Create a task where an off-by-one error causes a Python function to return an incorrect slice of a list.",

    # Codebase exploration
    "Create a task where a developer needs to find where a helper function is defined before modifying its behaviour.",
    "Create a task where a Python module references a missing import. The assistant must search the codebase to determine whether the symbol exists elsewhere.",
    "Create a task where a developer needs to understand how a YAML configuration file is loaded and validated before changing its schema.",

    # Targeted modifications
    "Create a task where a CLI tool has an incorrect default argument. The assistant must inspect the argument parser and make a minimal edit.",
    "Create a task where an error message is misleading. The assistant must locate the message, understand its context and update it without changing unrelated behaviour.",
    "Create a task where a Python function handles environment variables incorrectly when a variable is empty or missing.",
    "Create a task where an API response is converted into JSON but fails when an optional field is absent. The assistant must fix the handling and add a regression test.",

    # Verification and regression prevention
    "Create a task where an existing bug has no regression test. The assistant must reproduce the issue, fix it and add a focused pytest test.",

    #Git and repository operations
    "Create a task where the assistant must inspect git status and recent commits before modifying a file.",
    "Create a task where a developer accidentally modified unrelated files. The assistant must identify the intended changes without discarding unrelated work.",
    "Create a task where a Python bug fix must be implemented on an existing feature branch and verified using git diff.",
    "Create a task where a merge conflict affects a Python function. The assistant must inspect both versions before resolving it.",

    #Python project structure and dependencies
    "Create a task where a Python application fails because a module import path is incorrect. The assistant must inspect the project structure.",
    "Create a task where a dependency is missing from requirements.txt or pyproject.toml and the application cannot start.",
    "Create a task where two modules import each other and cause a circular import error. The assistant must investigate the dependency structure.",
    "Create a task where a function works when executed directly but fails when imported from another module.",

    #HTTP, APIs and external services
    "Create a task where an API request fails with an HTTP error status. The assistant must inspect the request and response handling.",
    "Create a task where an API client does not correctly handle connection timeouts and needs a targeted fix.",
    "Create a task where an API response contains unexpected JSON data and the assistant must add appropriate validation.",
    "Create a task where an API client needs retry handling for temporary server errors without retrying permanent client errors.",

    #Advanced testing
    "Create a task where a test passes individually but fails when the complete pytest suite runs because of shared state.",
    "Create a task where a Python function depends on an external service and the assistant must use mocking to write an isolated unit test.",
    "Create a task where a pytest fixture is incorrectly scoped and causes tests to interfere with each other.",
    "Create a task where an existing test passes despite an underlying bug. The assistant must investigate and improve the test.",

    #Filesystem and subprocess operations
    "Create a task where a Python script incorrectly handles relative and absolute file paths.",
    "Create a task where a subprocess command fails and the assistant must inspect its arguments, return code and stderr.",
    "Create a task where a file-writing operation can accidentally overwrite existing data. The assistant must inspect the behaviour and implement a safer solution.",

    #Tool-use decisions and recovery
    "Create a task where the assistant can answer a Python question directly without using any tools. Demonstrate why unnecessary tool calls should be avoided.",
    "Create a task where the first file search returns no results. The assistant must try a more appropriate search strategy.",
    "Create a task where a test command fails because the required dependency is unavailable. The assistant must identify the environmental issue instead of claiming the code is broken.",
    "Create a task where the assistant must inspect multiple files before deciding which file needs modification.",
    "Create a task where the requested change could affect unrelated functionality. The assistant must inspect dependencies and tests before editing.",
]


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


def load_existing_prompts(path: Path = OUTPUT_FILE) -> set[str]:
    prompts: set[str] = set()
    if not path.exists():
        return prompts

    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                print(f"[WARN] Skipping malformed JSON in {path} at line {line_number}: {exc}")
                continue

            prompt = row.get("prompt") if isinstance(row, dict) else None
            if isinstance(prompt, str):
                prompts.add(normalize_prompt(prompt))

    return prompts


def request_completion(provider: str, seed_instruction: str):
    retry_number = 0
    while True:
        try:
            settings = PROVIDER_SETTINGS[provider]
            request_options = {
                "model": settings["model"],
                "temperature": 0.7,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": seed_instruction},
                ],
            }
            if "extra_body" in settings:
                request_options["extra_body"] = settings["extra_body"]
            return CLIENTS[provider].chat.completions.create(**request_options)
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


def generate_one(seed_instruction: str) -> dict | None:
    response = None
    for index, provider in enumerate(PROVIDER_ORDER):
        try:
            response = request_completion(provider, seed_instruction)
            break
        except APIError as exc:
            if index == len(PROVIDER_ORDER) - 1:
                raise
            next_provider = PROVIDER_ORDER[index + 1]
            print(f"[WARN] {provider} API failed: {exc}. Falling back to {next_provider}.")

    raw_content = response.choices[0].message.content or ""
    cleaned = strip_fences(raw_content)

    try:
        parsed = json.loads(cleaned)
        validated = TrainingRow.model_validate(parsed)
        return validated.model_dump()
    except (json.JSONDecodeError, ValidationError) as exc:
        print(f"[SKIP] Invalid teacher output: {exc}")
        return None


def main(target_valid_rows: int = 100) -> None:
    saved = 0
    attempts = 0
    max_attempts = target_valid_rows * 4
    existing_prompts = load_existing_prompts()
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_FILE.open("a", encoding="utf-8") as f:
        while saved < target_valid_rows and attempts < max_attempts:
            seed = SAMPLE_SEEDS[attempts % len(SAMPLE_SEEDS)]
            attempts += 1
            try:
                row = generate_one(seed)
            except APIError as exc:
                print(f"[WARN] API providers failed on attempt {attempts}: {exc}")
                time.sleep(RETRY_BASE_SECONDS)
                continue

            if row is not None:
                normalized_prompt = normalize_prompt(row["prompt"])
                if normalized_prompt in existing_prompts:
                    print(f"[SKIP] Duplicate prompt: {row['prompt']}")
                    time.sleep(1.5)
                    continue

                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                existing_prompts.add(normalized_prompt)
                saved += 1
                print(f"[SAVED {saved}/{target_valid_rows}] -> {row['tool_call']['name']}")

            time.sleep(1.5)

    print(f"Done. Saved {saved} valid rows to {OUTPUT_FILE}.")


class StatusHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path not in {"/", "/health", "/status"}:
            self.send_error(404)
            return

        with GENERATION_STATUS_LOCK:
            response_body = json.dumps(GENERATION_STATUS).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(response_body)))
        self.end_headers()
        self.wfile.write(response_body)


def run_web_service() -> None:
    def generate_dataset() -> None:
        with GENERATION_STATUS_LOCK:
            GENERATION_STATUS["status"] = "running"
        try:
            main(target_valid_rows=1000)
        except Exception as exc:
            print(f"[ERROR] Dataset generation stopped: {exc}", flush=True)
            with GENERATION_STATUS_LOCK:
                GENERATION_STATUS["status"] = "failed"
                GENERATION_STATUS["error"] = str(exc)
        else:
            with GENERATION_STATUS_LOCK:
                GENERATION_STATUS["status"] = "completed"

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