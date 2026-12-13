import json
import os
import time
from pathlib import Path
from typing import Literal, Union

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError

load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
if not OPENROUTER_API_KEY:
    raise RuntimeError("Missing OPENROUTER_API_KEY in .env")

client = OpenAI(
    api_key=OPENROUTER_API_KEY,
    base_url="https://openrouter.ai/api/v1",
)

# Update model ID if needed from OpenRouter's free distillable models
TEACHER_MODEL = "nvidia/nemotron-3.5-lightning:free"
OUTPUT_FILE = Path("dataset.jsonl")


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


def generate_one(seed_instruction: str) -> dict | None:
    response = client.chat.completions.create(
        model=TEACHER_MODEL,
        temperature=0.7,
        extra_body={"provider": {"enforce_distillable_text": True}},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": seed_instruction},
        ],
    )
    raw_content = response.choices[0].message.content or ""
    cleaned = strip_fences(raw_content)

    try:
        parsed = json.loads(cleaned)
        validated = TrainingRow.model_validate(parsed)
        return validated.model_dump()
    except (json.JSONDecodeError, ValidationError) as exc:
        print(f"[SKIP] Invalid teacher output: {exc}")
        return None


def main(target_valid_rows: int = 10) -> None:
    saved = 0
    attempts = 0
    max_attempts = target_valid_rows * 4
    existing_prompts = load_existing_prompts()

    with OUTPUT_FILE.open("a", encoding="utf-8") as f:
        while saved < target_valid_rows and attempts < max_attempts:
            seed = SAMPLE_SEEDS[attempts % len(SAMPLE_SEEDS)]
            attempts += 1
            try:
                row = generate_one(seed)
            except Exception as exc:
                print(f"[WARN] API error on attempt {attempts}: {exc}")
                time.sleep(3)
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


if __name__ == "__main__":
    main(target_valid_rows=10)