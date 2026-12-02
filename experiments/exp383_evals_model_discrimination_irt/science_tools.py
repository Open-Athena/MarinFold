"""Explicit science-pilot tool transports; no final-answer normalization or repair."""

import json
import re
import shlex
from typing import Any

FENCES = re.compile(r"(?ms)^[ \t]*```([A-Za-z0-9_-]*)[ \t]*\n(.*?)^[ \t]*```[ \t]*(?=\n|\Z)")
EXECUTABLE = {"bash", "sh", "shell", "python", "python3"}
RUNTIME = """You are executing a computational task in a Linux shell sandbox.
Python 3 and its STANDARD LIBRARY are available. Do not assume pandas, numpy,
scipy, R, jq or bc are installed. Internet access and package installation are
unavailable. Use Python's csv/json/math/statistics/itertools modules as needed.
Commands run in the task's working directory; use pwd and find to locate inputs
rather than guessing absolute paths. Files persist between tool calls.
Use the shell to inspect data and compute, then return the task's required final
answer. Final JSON must be a bare JSON value unless the task explicitly says
otherwise. Do not claim a command has run before receiving its tool result.
You have up to 16 responses, 8192 completion tokens per response and 16384 total
completion tokens including reasoning. Preserve the input files.
"""
TEXT_INSTRUCTION = """To invoke the shell, include a fenced bash/sh block containing commands, or a
fenced python/python3 block containing Python code. Short explanatory prose is
allowed. Multiple executable blocks are executed in order as one shell call;
if one fails, the remaining blocks are not run. Code goes to a real tool, NOT
the grader. A response without executable blocks is your final answer. Never mix
executable blocks and a final JSON answer in one response.
"""


class ToolProtocolError(ValueError):
    """A response cannot be unambiguously dispatched as a tool request."""


def commands_from_text(content: str) -> str | None:
    """Extract closed executable fences, preserving order and shell working state."""
    try:
        json.loads(content)
    except json.JSONDecodeError:
        pass
    else:
        return None
    blocks = list(FENCES.finditer(content))
    executable = [b for b in blocks if b[1].lower() in EXECUTABLE]
    if not executable:
        return None
    if len(executable) != len(blocks) or len(blocks) > 8:
        raise ToolProtocolError("Mixed final/non-executable fences or too many blocks")
    commands = ["set -e"]
    for block in executable:
        language, code = block[1].lower(), block[2]
        if "```" in code:
            raise ToolProtocolError("Nested code fences are ambiguous")
        commands.append("python3 -c " + shlex.quote(code) if language in {"python", "python3"} else code)
    return "\n".join(commands)


def shell_name(options: dict) -> str:
    tools = options.get("tools", [])
    if len(tools) != 1 or "command" not in tools[0]["function"]["parameters"].get("properties", {}):
        raise ToolProtocolError("Expected one command-based shell")
    return tools[0]["function"]["name"]


def translated_message(content: str, options: dict, call_id: str) -> tuple[dict, str]:
    """Return a native shell action or an UNMODIFIED final response."""
    command = commands_from_text(content)
    if command is None:
        return {"role": "assistant", "content": content}, "stop"
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": shell_name(options), "arguments": json.dumps({"command": command})},
            }
        ],
    }, "tool_calls"


def wire_messages(messages: tuple[dict, ...], transport: str) -> list[dict]:
    """Keep native tool messages intact, or translate their explicit text equivalent."""
    header = RUNTIME + (TEXT_INSTRUCTION if transport == "text" else "Use the provided shell function for commands.\n")
    result: list[dict[str, Any]] = [{"role": "user", "content": header}]
    for original in messages:
        m = dict(original)
        if transport == "native":
            result.append(m)
        elif m.get("tool_calls"):
            snippets = []
            for call in m["tool_calls"]:
                args = json.loads(call["function"]["arguments"])
                snippets.append("```bash\n" + args["command"] + "\n```")
            result.append({"role": "assistant", "content": "\n\n".join(snippets)})
        elif m["role"] == "tool":
            result.append({"role": "user", "content": "Shell result:\n" + m["content"]})
        else:
            if not isinstance(m.get("content"), str):
                raise ToolProtocolError("Only text content supported")
            result.append({"role": "assistant" if m["role"] == "assistant" else "user", "content": m["content"]})
    return result


def native_message(message: dict, finish: str) -> tuple[dict, str]:
    """Validate tool envelope without rewriting commands, arguments or final content."""
    calls = message.get("tool_calls")
    if calls:
        if not isinstance(calls, list) or not 1 <= len(calls) <= 8:
            raise ToolProtocolError("Invalid native tool-call list")
        for call in calls:
            if (
                not isinstance(call, dict)
                or call.get("type") != "function"
                or not isinstance(call.get("id"), str)
                or not isinstance(call.get("function"), dict)
                or not isinstance(call["function"].get("name"), str)
                or not isinstance(call["function"].get("arguments"), str)
            ):
                raise ToolProtocolError("Invalid native function-call envelope")
            try:
                json.loads(call["function"]["arguments"])
            except json.JSONDecodeError as error:
                raise ToolProtocolError("Malformed native function arguments") from error
        return {"role": "assistant", "content": message.get("content") or "", "tool_calls": calls}, "tool_calls"
    if finish != "stop" or not isinstance(message.get("content"), str):
        raise ToolProtocolError("No usable final response")
    return {"role": "assistant", "content": message["content"]}, "stop"
