"""Shared system prompt renderer and assistant JSON parser for v2."""

from __future__ import annotations

import json
from typing import Any

from tools_catalog import ToolSpec, get_tool, validate_tool_arguments

ASSISTANT_KEYS = {"thought", "tool_call", "response"}


def coerce_tools(tools: list[ToolSpec | dict[str, Any]]) -> list[ToolSpec]:
    specs: list[ToolSpec] = []
    for tool in tools:
        if isinstance(tool, ToolSpec):
            specs.append(tool)
        elif isinstance(tool, dict):
            specs.append(ToolSpec.model_validate(tool))
        else:
            raise TypeError(f"unsupported tool definition: {type(tool)!r}")
    return specs


def _compact_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def render_system_prompt(tools: list[ToolSpec | dict[str, Any]]) -> str:
    """Render a deterministic system prompt containing the given tool definitions."""
    specs = coerce_tools(tools)
    if not specs:
        raise ValueError("at least one tool definition is required")

    lines = [
        "You are a precise local coding agent that selects tools from the definitions below.",
        "",
        "Available tools:",
    ]
    for spec in specs:
        lines.append(f"- {spec.name}: {spec.description}")
        lines.append(f"  parameters: {_compact_json(spec.parameters)}")

    lines.extend(
        [
            "",
            "Respond ONLY with a single raw JSON object (no markdown fences, no extra text) "
            "containing exactly these three keys:",
            '  "thought": concise reasoning grounded in the tool schemas above and the conversation state.',
            '  "tool_call": either {"name": "<tool_name>", "arguments": {...}} using one of the available tool names, or null.',
            '  "response": null when "tool_call" is an object, or a concise helpful string when "tool_call" is null.',
            "",
            "Rules:",
            '- Set "tool_call" to null when no tool is needed, when the required tool is not available, or when the request is ambiguous; put a helpful answer in "response".',
            '- Never call "edit_file" unless the target file\'s existing snippet is already visible in the conversation; otherwise inspect first with "read_file" or "search_code".',
            "- Arguments must satisfy the tool's JSON Schema exactly: include every required key and no unknown keys.",
        ]
    )
    return "\n".join(lines)


def parse_and_validate_assistant_json(
    raw: str,
    available_tools: list[ToolSpec | dict[str, Any]],
) -> dict[str, Any]:
    """Strictly parse and validate a v2 assistant JSON response.

    Raises ``ValueError`` if the output is not raw JSON, violates the 3-key
    contract, breaks tool_call/response mutual exclusivity, references an
    unavailable tool, or contains invalid arguments.
    """
    if not isinstance(raw, str):
        raise ValueError("assistant output must be a string")
    text = raw.strip()
    if not text:
        raise ValueError("assistant output is empty")
    if text.startswith("```") or text.endswith("```"):
        raise ValueError("markdown fences are not allowed")

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON: {exc.msg}") from exc

    if not isinstance(parsed, dict):
        raise ValueError("assistant output must be a JSON object")
    if set(parsed) != ASSISTANT_KEYS:
        raise ValueError(
            f"expected exactly keys {sorted(ASSISTANT_KEYS)}, got {sorted(parsed)}"
        )

    thought = parsed["thought"]
    tool_call = parsed["tool_call"]
    response = parsed["response"]

    if not isinstance(thought, str) or not thought.strip():
        raise ValueError("thought must be a non-empty string")

    if tool_call is None:
        if not isinstance(response, str) or not response.strip():
            raise ValueError("response must be a non-empty string when tool_call is null")
    else:
        if response is not None:
            raise ValueError("response must be null when tool_call is an object")
        if not isinstance(tool_call, dict):
            raise ValueError("tool_call must be an object or null")
        if set(tool_call) != {"name", "arguments"}:
            raise ValueError('tool_call must have exactly "name" and "arguments"')
        name = tool_call.get("name")
        if not isinstance(name, str):
            raise ValueError("tool_call name must be a string")
        specs = {spec.name: spec for spec in coerce_tools(available_tools)}
        if name not in specs:
            raise ValueError(f"tool {name!r} is not in the available tools")
        arguments = tool_call.get("arguments")
        ok, message = validate_tool_arguments(specs[name], arguments)
        if not ok:
            raise ValueError(f"invalid arguments for {name}: {message}")

    return parsed


def expected_tool_spec(name: str) -> ToolSpec:
    return get_tool(name)
