"""Single source of truth for the v2 tool catalog and JSON Schemas."""

from __future__ import annotations

import random
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

Category = Literal["filesystem", "search", "git", "execution", "data", "network_containers"]
Split = Literal["train_eval", "unseen_holdout"]

JSON_TYPES = {"string", "integer", "number", "boolean", "array", "object"}


class ToolSpec(BaseModel):
    """A single tool definition with a JSON Schema for its arguments."""

    model_config = ConfigDict(extra="forbid")

    name: str
    description: str
    parameters: dict[str, Any]
    category: Category
    split: Split

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned or not cleaned.replace("_", "").isalnum():
            raise ValueError("tool name must be a non-empty snake_case identifier")
        return cleaned

    @field_validator("description")
    @classmethod
    def _validate_description(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("tool description must not be empty")
        return value.strip()

    @field_validator("parameters")
    @classmethod
    def _validate_parameters(cls, value: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(value, dict):
            raise ValueError("parameters must be a JSON Schema object")
        if value.get("type") != "object":
            raise ValueError('parameters must have "type": "object"')
        properties = value.get("properties")
        if not isinstance(properties, dict) or not properties:
            raise ValueError('parameters must define a non-empty "properties" object')
        required = value.get("required")
        if not isinstance(required, list) or not all(isinstance(item, str) for item in required):
            raise ValueError('parameters must define "required" as a list of strings')
        if value.get("additionalProperties") is not False:
            raise ValueError('parameters must set "additionalProperties": false')
        unknown_required = set(required) - set(properties)
        if unknown_required:
            raise ValueError(f"required keys not in properties: {sorted(unknown_required)}")
        for prop_name, schema in properties.items():
            if not isinstance(schema, dict):
                raise ValueError(f"property {prop_name!r} schema must be an object")
            prop_type = schema.get("type")
            if prop_type not in JSON_TYPES:
                raise ValueError(f"property {prop_name!r} has unsupported type {prop_type!r}")
            if "enum" in schema:
                enum_values = schema["enum"]
                if not isinstance(enum_values, list) or not enum_values:
                    raise ValueError(f"property {prop_name!r} enum must be a non-empty list")
            if prop_type == "array":
                items = schema.get("items")
                if not isinstance(items, dict) or items.get("type") not in JSON_TYPES:
                    raise ValueError(f"array property {prop_name!r} must define typed items")
        return value


def _schema(
    properties: dict[str, dict[str, Any]],
    required: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": required or [],
        "additionalProperties": False,
    }


def _str(description: str, **extra: Any) -> dict[str, Any]:
    return {"type": "string", "description": description, **extra}


def _int(description: str, **extra: Any) -> dict[str, Any]:
    return {"type": "integer", "description": description, **extra}


def _bool(description: str, **extra: Any) -> dict[str, Any]:
    return {"type": "boolean", "description": description, **extra}


TRAIN_TOOLS: list[ToolSpec] = [
    # --- Filesystem (6) ---
    ToolSpec(
        name="read_file",
        description="Read the UTF-8 text contents of a file at a repository-relative or absolute path.",
        parameters=_schema(
            {
                "path": _str("Path of the file to read."),
                "start_line": _int("Optional first line to return (1-based).", minimum=1),
                "end_line": _int("Optional last line to return (inclusive).", minimum=1),
            },
            ["path"],
        ),
        category="filesystem",
        split="train_eval",
    ),
    ToolSpec(
        name="write_file",
        description="Create or completely overwrite a file with the given text content (use edit_file for small changes to existing files).",
        parameters=_schema(
            {
                "path": _str("Path of the file to create or overwrite."),
                "content": _str("Full text content to write."),
                "create_dirs": _bool("Create missing parent directories when true."),
            },
            ["path", "content"],
        ),
        category="filesystem",
        split="train_eval",
    ),
    ToolSpec(
        name="edit_file",
        description="Replace one exact snippet (old_text) with new_text inside an existing file. Only call after the snippet is visible in the conversation.",
        parameters=_schema(
            {
                "path": _str("Path of the file to modify."),
                "old_text": _str("Exact existing text to replace; must already appear in the conversation."),
                "new_text": _str("Replacement text."),
            },
            ["path", "old_text", "new_text"],
        ),
        category="filesystem",
        split="train_eval",
    ),
    ToolSpec(
        name="delete_file",
        description="Delete a file from the working tree. Use only when the user clearly names the file to remove.",
        parameters=_schema(
            {
                "path": _str("Path of the file to delete."),
                "recursive": _bool("Allow deleting directories recursively when true."),
            },
            ["path"],
        ),
        category="filesystem",
        split="train_eval",
    ),
    ToolSpec(
        name="list_directory",
        description="List files and folders in a directory to understand project layout.",
        parameters=_schema(
            {
                "path": _str("Directory path to list."),
                "recursive": _bool("Recurse into subdirectories when true."),
                "include_hidden": _bool("Include dotfiles when true."),
            }
        ),
        category="filesystem",
        split="train_eval",
    ),
    ToolSpec(
        name="stat_file",
        description="Return metadata (size, timestamps, type) for a path without reading its contents.",
        parameters=_schema({"path": _str("Path to inspect.")}, ["path"]),
        category="filesystem",
        split="train_eval",
    ),
    # --- Search & Symbols (3) ---
    ToolSpec(
        name="search_code",
        description="Search text or regex patterns across source files and return matching file:line snippets.",
        parameters=_schema(
            {
                "query": _str("Text or pattern to search for."),
                "folder": _str("Directory to search in."),
                "mode": {
                    "type": "string",
                    "description": "Match mode: literal text or regular expression.",
                    "enum": ["literal", "regex"],
                },
                "case_sensitive": _bool("Match case when true."),
            },
            ["query"],
        ),
        category="search",
        split="train_eval",
    ),
    ToolSpec(
        name="find_files",
        description="Find files by glob pattern (for example 'test_*.py') within a folder.",
        parameters=_schema(
            {
                "pattern": _str("Glob pattern such as '*.py' or 'test_*.py'."),
                "folder": _str("Root directory for the search."),
                "max_results": _int("Maximum number of matches to return.", minimum=1),
            },
            ["pattern"],
        ),
        category="search",
        split="train_eval",
    ),
    ToolSpec(
        name="get_symbol_definition",
        description="Locate the definition of a named function, class, or variable in a language-aware index.",
        parameters=_schema(
            {
                "symbol": _str("Symbol name to locate."),
                "language": {
                    "type": "string",
                    "description": "Programming language of the symbol.",
                    "enum": ["python", "javascript", "typescript", "go", "rust"],
                },
            },
            ["symbol", "language"],
        ),
        category="search",
        split="train_eval",
    ),
    # --- Git (4) ---
    ToolSpec(
        name="git_status",
        description="Show the working tree status: staged, unstaged, and untracked files.",
        parameters=_schema(
            {
                "path": _str("Optional repository sub-path to scope the status."),
                "short": _bool("Use short porcelain-style output when true."),
            }
        ),
        category="git",
        split="train_eval",
    ),
    ToolSpec(
        name="git_diff",
        description="Show changes between commits, the working tree, and the index.",
        parameters=_schema(
            {
                "path": _str("Optional file or directory to diff."),
                "staged": _bool("Diff staged changes when true; working tree otherwise."),
                "base": _str("Optional base revision or branch to diff against."),
            }
        ),
        category="git",
        split="train_eval",
    ),
    ToolSpec(
        name="git_log",
        description="List recent commits with hashes, authors, dates, and messages.",
        parameters=_schema(
            {
                "limit": _int("Number of commits to return.", minimum=1),
                "path": _str("Optional file or directory whose history to show."),
                "author": _str("Optional author filter."),
            }
        ),
        category="git",
        split="train_eval",
    ),
    ToolSpec(
        name="git_checkout_branch",
        description="Switch to an existing branch or create a new branch and check it out.",
        parameters=_schema(
            {
                "branch": _str("Branch name to check out."),
                "create": _bool("Create the branch before checking it out when true."),
            },
            ["branch"],
        ),
        category="git",
        split="train_eval",
    ),
    # --- Execution & Quality (3) ---
    ToolSpec(
        name="run_tests",
        description="Execute a test command (for example pytest) and return exit status, stdout, and stderr.",
        parameters=_schema(
            {
                "command": _str("Test command to execute."),
                "timeout_seconds": _int("Maximum runtime in seconds.", minimum=1),
            },
            ["command"],
        ),
        category="execution",
        split="train_eval",
    ),
    ToolSpec(
        name="run_command",
        description="Run an arbitrary shell command in the workspace for inspection or tooling.",
        parameters=_schema(
            {
                "command": _str("Shell command to execute."),
                "cwd": _str("Working directory for the command."),
                "timeout_seconds": _int("Maximum runtime in seconds.", minimum=1),
                "env": {"type": "object", "description": "Extra environment variables to set."},
            },
            ["command"],
        ),
        category="execution",
        split="train_eval",
    ),
    ToolSpec(
        name="check_linter",
        description="Run the configured linter or formatter check on a target path and report diagnostics.",
        parameters=_schema(
            {
                "target": _str("File or directory to lint."),
                "fix": _bool("Apply automatic fixes when true."),
            },
            ["target"],
        ),
        category="execution",
        split="train_eval",
    ),
    # --- Data & Config (4) ---
    ToolSpec(
        name="query_sqlite",
        description="Run a read-only SQL query against a local SQLite database file.",
        parameters=_schema(
            {
                "database": _str("Path to the SQLite database file."),
                "sql": _str("SQL query to execute."),
                "max_rows": _int("Maximum rows to return.", minimum=1),
            },
            ["database", "sql"],
        ),
        category="data",
        split="train_eval",
    ),
    ToolSpec(
        name="validate_json_schema",
        description="Validate a JSON document file against a JSON Schema file and return errors.",
        parameters=_schema(
            {
                "document_path": _str("Path to the JSON document."),
                "schema_path": _str("Path to the JSON Schema file."),
            },
            ["document_path", "schema_path"],
        ),
        category="data",
        split="train_eval",
    ),
    ToolSpec(
        name="parse_env_file",
        description="Parse a .env file and return its keys, optionally masking secret values.",
        parameters=_schema(
            {
                "path": _str("Path to the .env file."),
                "mask_secrets": _bool("Mask values whose keys look secret when true."),
            },
            ["path"],
        ),
        category="data",
        split="train_eval",
    ),
    ToolSpec(
        name="inspect_logs",
        description="Read application log files, optionally filtering by severity and tailing recent lines.",
        parameters=_schema(
            {
                "path": _str("Path to the log file."),
                "level": {
                    "type": "string",
                    "description": "Minimum severity to include.",
                    "enum": ["debug", "info", "warning", "error"],
                },
                "tail": _int("Number of trailing lines to inspect.", minimum=1),
            },
            ["path"],
        ),
        category="data",
        split="train_eval",
    ),
]

UNSEEN_TOOLS: list[ToolSpec] = [
    ToolSpec(
        name="http_request",
        description="Send an HTTP request to a URL and return status, headers, and body.",
        parameters=_schema(
            {
                "url": _str("Absolute URL to request."),
                "method": {
                    "type": "string",
                    "description": "HTTP method to use.",
                    "enum": ["GET", "POST", "PUT", "PATCH", "DELETE"],
                },
                "headers": {"type": "object", "description": "Optional HTTP headers."},
                "body": _str("Optional request body."),
                "timeout_seconds": _int("Request timeout in seconds.", minimum=1),
            },
            ["url"],
        ),
        category="network_containers",
        split="unseen_holdout",
    ),
    ToolSpec(
        name="docker_ps",
        description="List Docker containers with their status, image, and ports.",
        parameters=_schema(
            {
                "all": _bool("Include stopped containers when true."),
                "filter": _str("Optional container name or status filter."),
            }
        ),
        category="network_containers",
        split="unseen_holdout",
    ),
    ToolSpec(
        name="docker_logs",
        description="Fetch recent log lines from a running Docker container.",
        parameters=_schema(
            {
                "container": _str("Container name or ID."),
                "tail": _int("Number of trailing log lines.", minimum=1),
                "follow": _bool("Stream logs until interrupted when true."),
            },
            ["container"],
        ),
        category="network_containers",
        split="unseen_holdout",
    ),
    ToolSpec(
        name="create_github_issue",
        description="Create a GitHub issue in a repository with a title, body, and optional labels.",
        parameters=_schema(
            {
                "repo": _str("Repository in owner/name form."),
                "title": _str("Issue title."),
                "body": _str("Issue description in Markdown."),
                "labels": {
                    "type": "array",
                    "description": "Labels to attach to the issue.",
                    "items": {"type": "string"},
                },
            },
            ["repo", "title"],
        ),
        category="network_containers",
        split="unseen_holdout",
    ),
    ToolSpec(
        name="inspect_package_deps",
        description="Inspect a dependency manifest and report declared packages and versions.",
        parameters=_schema(
            {
                "manifest_path": _str("Path to the dependency manifest."),
                "ecosystem": {
                    "type": "string",
                    "description": "Package ecosystem of the manifest.",
                    "enum": ["pip", "npm", "cargo", "go"],
                },
                "include_transitive": _bool("Include transitive dependencies when true."),
            },
            ["manifest_path"],
        ),
        category="data",
        split="unseen_holdout",
    ),
    ToolSpec(
        name="apply_patch",
        description="Apply a unified diff patch to one or more files in the workspace.",
        parameters=_schema(
            {
                "patch": _str("Unified diff patch text."),
                "dry_run": _bool("Validate the patch without writing changes when true."),
            },
            ["patch"],
        ),
        category="filesystem",
        split="unseen_holdout",
    ),
]

TOOLS: list[ToolSpec] = [*TRAIN_TOOLS, *UNSEEN_TOOLS]

TOOLS_BY_NAME: dict[str, ToolSpec] = {tool.name: tool for tool in TOOLS}

TRAIN_TOOL_NAMES: list[str] = [tool.name for tool in TRAIN_TOOLS]
UNSEEN_TOOL_NAMES: list[str] = [tool.name for tool in UNSEEN_TOOLS]

# Explicit groups of tools that look similar and are easy to confuse.
DISTRACTOR_GROUPS: list[frozenset[str]] = [
    frozenset({"edit_file", "write_file", "delete_file"}),
    frozenset({"read_file", "search_code", "list_directory"}),
    frozenset({"run_tests", "run_command", "check_linter"}),
    frozenset({"git_diff", "git_status", "git_log"}),
    frozenset({"find_files", "list_directory", "search_code"}),
    frozenset({"get_symbol_definition", "search_code", "find_files"}),
    frozenset({"stat_file", "read_file", "list_directory"}),
    frozenset({"git_checkout_branch", "git_status", "git_diff"}),
    frozenset({"query_sqlite", "validate_json_schema", "inspect_logs"}),
    frozenset({"parse_env_file", "read_file", "validate_json_schema"}),
    # Groups that couple unseen tools with train_eval distractors.
    frozenset({"apply_patch", "edit_file", "write_file"}),
    frozenset({"docker_ps", "docker_logs", "run_command"}),
    frozenset({"http_request", "run_command", "create_github_issue"}),
    frozenset({"inspect_package_deps", "list_directory", "parse_env_file"}),
    frozenset({"create_github_issue", "http_request", "git_status"}),
]


def get_tool(name: str) -> ToolSpec:
    """Return the ToolSpec for ``name`` or raise ``KeyError``."""
    return TOOLS_BY_NAME[name]


def tools_for_split(split: Split) -> list[ToolSpec]:
    return [tool for tool in TOOLS if tool.split == split]


def _sample_pool_names(split: Split) -> set[str]:
    split_names = {tool.name for tool in TOOLS if tool.split == split}
    if split == "train_eval":
        return split_names
    # Unseen holdout tools plus their train_eval distractors.
    pool = set(split_names)
    for group in DISTRACTOR_GROUPS:
        if group & split_names:
            pool |= set(group) & set(TOOLS_BY_NAME)
    return pool


def sample_tools(
    target_tool: str | None,
    split: Split,
    rng: random.Random,
    k: int = 5,
) -> list[ToolSpec]:
    """Sample a deterministic 4-7 tool list for ``split`` including close distractors.

    For ``train_eval`` only train_eval tools are ever returned. For
    ``unseen_holdout`` the pool is the unseen tools plus train_eval distractors
    from their confusable groups, and the target (when given) must be unseen.
    """
    if split not in {"train_eval", "unseen_holdout"}:
        raise ValueError(f"unknown split: {split!r}")
    k = max(4, min(7, k))
    pool_names = _sample_pool_names(split)
    target = get_tool(target_tool) if target_tool is not None else None
    if target is not None:
        if target.split != split:
            raise ValueError(
                f"target tool {target.name!r} is not part of split {split!r}"
            )

    chosen: list[str] = []
    if target is not None:
        chosen.append(target.name)

    preferred: list[str] = []
    if target is not None:
        for group in DISTRACTOR_GROUPS:
            if target.name in group:
                preferred.extend(
                    sorted(name for name in group if name != target.name and name in pool_names)
                )
        preferred.extend(
            sorted(
                tool.name
                for tool in TOOLS
                if tool.name in pool_names
                and tool.category == target.category
                and tool.name != target.name
            )
        )
    # De-duplicate while preserving deterministic order.
    seen: set[str] = set()
    ordered_preferred: list[str] = []
    for name in preferred:
        if name not in seen and name not in chosen:
            seen.add(name)
            ordered_preferred.append(name)

    for name in ordered_preferred:
        if len(chosen) >= k:
            break
        chosen.append(name)

    remaining = sorted(pool_names - set(chosen))
    rng.shuffle(remaining)
    chosen.extend(remaining[: max(0, k - len(chosen))])

    split_names = {tool.name for tool in TOOLS if tool.split == split}
    if split == "unseen_holdout" and not (set(chosen) & split_names):
        # Zero-shot eval rows must always include at least one holdout tool.
        unseen_names = sorted(split_names - set(chosen))
        if unseen_names and chosen:
            chosen[-1] = unseen_names[rng.randrange(len(unseen_names))]

    catalog_order = {tool.name: index for index, tool in enumerate(TOOLS)}
    ordered = sorted(chosen, key=lambda name: catalog_order[name])
    return [TOOLS_BY_NAME[name] for name in ordered]


def _check_value(prop_name: str, schema: dict[str, Any], value: Any) -> tuple[bool, str | None]:
    prop_type = schema.get("type")
    if "enum" in schema and value not in schema["enum"]:
        return False, f"argument {prop_name!r} must be one of {schema['enum']}"

    if prop_type == "string":
        if not isinstance(value, str):
            return False, f"argument {prop_name!r} must be a string"
    elif prop_type == "integer":
        if isinstance(value, bool) or not isinstance(value, int):
            return False, f"argument {prop_name!r} must be an integer"
    elif prop_type == "number":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False, f"argument {prop_name!r} must be a number"
    elif prop_type == "boolean":
        if not isinstance(value, bool):
            return False, f"argument {prop_name!r} must be a boolean"
    elif prop_type == "array":
        if not isinstance(value, list):
            return False, f"argument {prop_name!r} must be an array"
        item_schema = schema.get("items", {})
        for index, item in enumerate(value):
            ok, message = _check_value(f"{prop_name}[{index}]", item_schema, item)
            if not ok:
                return False, message
    elif prop_type == "object":
        if not isinstance(value, dict):
            return False, f"argument {prop_name!r} must be an object"
    else:
        return False, f"argument {prop_name!r} has unsupported schema type {prop_type!r}"

    if prop_type in {"integer", "number"}:
        if "minimum" in schema and value < schema["minimum"]:
            return False, f"argument {prop_name!r} must be >= {schema['minimum']}"
        if "maximum" in schema and value > schema["maximum"]:
            return False, f"argument {prop_name!r} must be <= {schema['maximum']}"
    return True, None


def validate_tool_arguments(tool: ToolSpec, arguments: Any) -> tuple[bool, str | None]:
    """Validate arguments against ``tool``'s JSON Schema.

    Checks required keys are present and non-empty, no unknown keys are passed,
    and every value matches its declared JSON type, enum, and bounds.
    """
    if not isinstance(arguments, dict):
        return False, "arguments must be a JSON object"

    properties: dict[str, dict[str, Any]] = tool.parameters["properties"]
    required: list[str] = tool.parameters["required"]

    for key in required:
        if key not in arguments:
            return False, f"missing required argument: {key}"
        value = arguments[key]
        if isinstance(value, str) and not value.strip():
            return False, f"required string argument {key!r} must not be empty"
        if isinstance(value, (list, dict)) and not value:
            return False, f"required argument {key!r} must not be empty"

    unknown = set(arguments) - set(properties)
    if unknown:
        return False, f"unknown arguments: {sorted(unknown)}"

    for key, value in arguments.items():
        ok, message = _check_value(key, properties[key], value)
        if not ok:
            return False, message

    return True, None


def validate_tool_specs(tools: list[ToolSpec]) -> tuple[bool, str | None]:
    """Ensure a sampled tool list has unique names and 4-7 entries."""
    if not 4 <= len(tools) <= 7:
        return False, "tool list must contain 4-7 tools"
    names = [tool.name for tool in tools]
    if len(names) != len(set(names)):
        return False, "tool names must be unique"
    return True, None
