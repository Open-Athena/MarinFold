import json
import subprocess
from pathlib import Path

import pytest

from science_tools import ToolProtocolError, commands_from_text, native_message, translated_message, wire_messages


def tools() -> dict:
    return {"tools": [{"function": {"name": "shell", "parameters": {"properties": {"command": {"type": "string"}}}}}]}


def test_prose_multiple_blocks_python_and_cwd_execute_in_order(tmp_path: Path) -> None:
    # Authored test program, not a model response or private task implementation.
    text = "First inspect.\n```bash\nmkdir child\ncd child\nprintf 'input' > data.txt\n```\nThen calculate:\n```python\nfrom pathlib import Path\nassert Path('data.txt').read_text() == 'input'\nprint(6 * 7)\n```"
    command = commands_from_text(text)
    result = subprocess.run(["bash", "-c", command], cwd=tmp_path, capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "42" and (tmp_path / "child/data.txt").read_text() == "input"


def test_failed_block_returns_before_later_commands(tmp_path: Path) -> None:
    text = '```bash\nexit 7\n```\n```python\nfrom pathlib import Path\nPath("should-not-exist").touch()\n```'
    result = subprocess.run(["bash", "-c", commands_from_text(text)], cwd=tmp_path, capture_output=True, check=False)
    assert result.returncode == 7 and not (tmp_path / "should-not-exist").exists()


@pytest.mark.parametrize("text", ['{"answer":42}', json.dumps({"value": "\n```python\nprint(1)\n```"})])
def test_final_answers_remain_byte_for_byte_unmodified(text: str) -> None:
    message, reason = translated_message(text, tools(), "test")
    assert reason == "stop" and message["content"] == text


def test_explicit_json_submission_channel_preserves_values() -> None:
    text = 'Computed result:\n```json\n{"answer":42,"value":0.125}\n```'
    message, reason = translated_message(text, tools(), "submit")
    assert reason == "stop" and json.loads(message["content"]) == {"answer": 42, "value": 0.125}
    native = {
        "tool_calls": [
            {
                "id": "s1",
                "type": "function",
                "function": {
                    "name": "submit_answer",
                    "arguments": json.dumps({"answer": {"answer": 42, "value": 0.125}}),
                },
            }
        ]
    }
    message, reason = native_message(native, "tool_calls")
    assert reason == "stop" and json.loads(message["content"]) == {"answer": 42, "value": 0.125}


def test_mixed_final_and_executable_blocks_are_ambiguous() -> None:
    with pytest.raises(ToolProtocolError):
        commands_from_text('```bash\npwd\n```\n```json\n{"answer":42}\n```')


def test_native_null_content_tool_call_and_wire_history_preserved() -> None:
    call = {"id": "one", "type": "function", "function": {"name": "shell", "arguments": '{"command":"pwd"}'}}
    message, reason = native_message({"content": None, "tool_calls": [call]}, "tool_calls")
    assert reason == "tool_calls" and message["tool_calls"] == [call]
    history = wire_messages((message, {"role": "tool", "tool_call_id": "one", "content": "/app"}), "native")
    assert history[-2]["tool_calls"] == [call] and history[-1]["tool_call_id"] == "one"


def test_closed_fences_do_not_swallow_next_opening_marker() -> None:
    command = commands_from_text("```bash\nprintf one\n```\n```sh\nprintf two\n```")
    assert "```" not in command
    assert subprocess.check_output(["bash", "-c", command], text=True) == "onetwo"
