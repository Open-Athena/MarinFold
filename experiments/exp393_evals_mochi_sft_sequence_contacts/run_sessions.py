"""Run fixed Mochi sessions with an unchanged task prompt and isolated local tools.

Only the per-session empty working directory is mounted into the networkless
container. The API client runs outside it; no reference data or credentials are
visible to model-generated code. Requests and tool transcripts are append-only.
Transport errors terminate and preserve the attempt, without automatic retries.
"""

import argparse
import csv
import hashlib
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path

import httpx
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from prepare import ROOT, sha256, write_csv

MODEL = "hero-sft-step400407"
EXPORT = "hero-sft-fullab-step393k-v2/step-400407/2af3f828aa-cpu-a1"
SYSTEM = (
    "You are a helpful assistant. Use the available Bash, Read and Write tools "
    "to complete the user's task. The working directory is /work. Python 3 and "
    "NumPy are installed. Network access is disabled. Relative paths are relative "
    "to /work. Finish with a final message when the requested files are ready."
)
TOOLS = [
    {"type": "function", "function": {"name": "Bash", "description": "Run a shell command in /work. Python is available.",
     "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"], "additionalProperties": False}}},
    {"type": "function", "function": {"name": "Write", "description": "Write UTF-8 content to a file; create parent directories.",
     "parameters": {"type": "object", "properties": {"file_path": {"type": "string"}, "content": {"type": "string"}},
                    "required": ["file_path", "content"], "additionalProperties": False}}},
    {"type": "function", "function": {"name": "Read", "description": "Read a UTF-8 file in the working directory.",
     "parameters": {"type": "object", "properties": {"file_path": {"type": "string"}}, "required": ["file_path"], "additionalProperties": False}}},
]
READ_WRITE = """import json,sys
from pathlib import Path
a=json.load(sys.stdin)
p=Path(a['file_path'])
if not p.is_absolute(): p=Path('/work')/p
p=p.resolve()
if not p.is_relative_to('/work'): raise ValueError('Path must stay within /work')
if 'content' in a:
 p.parent.mkdir(parents=True,exist_ok=True)
 p.write_text(a['content'])
 print('Wrote',p)
else: print(p.read_text())
"""


def append_json(path: Path, record: dict) -> None:
    """Persist a trace event immediately."""
    with path.open("a") as handle:
        handle.write(json.dumps(record) + "\n")
        handle.flush()


def verify_identity(client: httpx.Client) -> dict:
    """Refuse a server that advertises a different export or insufficient context."""
    response = client.get("models")
    response.raise_for_status()
    identity = response.json()
    model = next(record for record in identity["data"] if record["id"] == MODEL)
    if not model["root"].endswith(EXPORT) or model["max_model_len"] < 150000:
        raise ValueError("Unexpected Mochi checkpoint identity or context limit")
    return identity


def parse_completion(text: str, turn: int) -> dict:
    """Parse Mochi's native thinking and Hermes tool calls outside thinking spans."""
    result = {"role": "assistant", "content": "", "reasoning_content": ""}
    reasoning = re.search(r"<\|start_think\|>(.*?)<\|end_think\|>", text, re.DOTALL)
    if reasoning:
        result["reasoning_content"] = reasoning.group(1)
        text = text[:reasoning.start()] + text[reasoning.end():]
    elif "<|start_think|>" in text:
        raise ValueError("Unterminated thinking span")
    calls = []
    for match in re.finditer(r"<tool_call>\s*(.*?)\s*</tool_call>", text, re.DOTALL):
        function = json.loads(match.group(1))
        if not isinstance(function["arguments"], dict):
            raise TypeError("Tool arguments must be an object")
        calls.append({"id": f"call_{turn}_{len(calls)}", "type": "function",
                      "function": {"name": function["name"], "arguments": json.dumps(function["arguments"])}})
    if "<tool_call>" in text and not calls:
        raise ValueError("Malformed tool call")
    content = re.sub(r"<tool_call>.*?</tool_call>", "", text, flags=re.DOTALL)
    for token in ("<|eot_id|>", "<|eom_id|>", "<|end_of_text|>"):
        content = content.replace(token, "")
    result["content"] = content.strip()
    if calls:
        result["tool_calls"] = calls
    return result


def execute_tool(container: str, call: dict) -> str:
    """Execute model-generated code only inside the isolated container."""
    function = call["function"]
    try:
        arguments = json.loads(function["arguments"])
    except json.JSONDecodeError as error:
        return f"Invalid JSON tool arguments: {error}"
    if function["name"] == "Bash":
        if not isinstance(arguments.get("command"), str):
            return "Bash requires a string command"
        command = ["bash", "-lc", arguments["command"]]
        stdin = None
    elif function["name"] in {"Read", "Write"}:
        command = ["python", "-c", READ_WRITE]
        stdin = json.dumps(arguments)
    else:
        return f"Unknown tool: {function['name']}"
    try:
        result = subprocess.run(["docker", "exec", "-i", container, "timeout", "120", *command],
                                input=stdin, capture_output=True, text=True, timeout=135, check=False)
    except subprocess.TimeoutExpired:
        return "Tool execution exceeded 135 seconds."
    output = f"exit_code={result.returncode}\n{result.stdout}\n{result.stderr}"
    return output[:30000] + ("\n[output truncated at 30000 characters]" if len(output) > 30000 else "")


def protocol(image_id: str) -> dict:
    """Return the preregistered execution settings shared by all sessions."""
    return {"model": MODEL, "export": EXPORT, "runs_per_target": 3, "temperature": 1.0, "top_p": 0.95,
            "top_k": -1, "max_tokens_per_turn": 65536, "max_completion_tokens_per_session": 131072,
            "max_turns": 64, "request_timeout_seconds": 7200, "tool_timeout_seconds": 120,
            "thinking": True, "interleaved_thinking": True, "system_prompt": SYSTEM, "tools": TOOLS,
            "docker_image": image_id, "docker_network": "none", "prompt": "var_core",
            "prompt_sha256": sha256((ROOT / "prompts/var_core.txt").read_bytes()),
            "targets_sha256": sha256((ROOT / "data/targets.csv").read_bytes()),
            "runner_sha256": sha256(Path(__file__).read_bytes()),
            "tokenizer": "marin-community/marin-tokenizer-tools",
            "tokenizer_revision": "3f6879acdaf3dae7874b2d48c7d11b9d8c6faf09",
            "seed_rule": "393000 + 100*target_index + run; turn seed = session seed + turn",
            "retry_policy": "No automatic retries; retain any failed or incomplete session without quality retries."}


def run_one(row: dict, index: int, run: int, endpoint: str, config: dict, output: Path,
            tokenizer: PreTrainedTokenizerBase, smoke: bool = False) -> dict:
    """Run one session and persist its outcome, even when inference fails."""
    anon = row["anon_id"]
    directory = output / f"{row['target']}_run{run}"
    if directory.exists():
        raise FileExistsError(f"Refusing to overwrite a session: {directory}")
    directory.mkdir(parents=True)
    work = directory / "work"
    work.mkdir()
    prompt = (ROOT / "prompts/var_core.txt").read_text().replace("{ID}", anon).replace(
        "{SEQUENCE}", row["sequence"]).replace("{N}", str(round(1.9 * len(row["sequence"]))))
    if smoke:
        prompt = "Use Python through Bash to write the string 'smoke ok' to /work/check.txt. Read it with Read, then finish."
    (directory / "prompt.txt").write_text(prompt)
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
    session_seed = 393000 + 100 * index + run
    # The visible hostname contains no protein accession, run metadata or host path.
    container = "exp393-" + hashlib.sha256(str(directory).encode()).hexdigest()[:16]
    metadata = {"stem": row["target"], "n_residues": len(row["sequence"]),
                "n_pairs": round(1.9 * len(row["sequence"])), "mode": f"var_core/run{run}",
                "model_nickname": MODEL, "runner_tag": "local-docker+iris-api", "gpu_name": "",
                "gpu_total_memory_gb": "", "gpu_compute_capability": "", "hostname": socket.gethostname(),
                "platform": platform.platform(), "torch_version": "", "model_load_seconds": 0.0,
                "timestamp_utc": datetime.now(UTC).isoformat(), "run": run,
                "anon_id": anon, "seed": session_seed, "status": "started", "turns": 0,
                "completion_tokens": 0, "prompt_tokens": 0, "elapsed_seconds": 0.0,
                "tool_seconds": 0.0, "finish_reason": "", "error_type": ""}
    start = time.perf_counter()
    started = False
    try:
        subprocess.run(["docker", "run", "-d", "--name", container, "--hostname", anon,
                        "--network", "none", "--read-only", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
                        "--pids-limit", "128", "--memory", "1g", "--cpus", "1",
                        "--user", f"{os.getuid()}:{os.getgid()}", "--tmpfs", "/tmp:rw,nosuid,size=128m",
                        "--mount", f"type=bind,src={work.resolve()},dst=/work", config["docker_image"],
                        "sleep", "infinity"], capture_output=True, text=True, check=True)
        started = True
        with httpx.Client(base_url=endpoint.rstrip("/") + "/", timeout=7200, follow_redirects=False) as client:
            identity = verify_identity(client)
            (directory / "identity.json").write_text(json.dumps(identity, indent=2) + "\n")
            for turn in range(config["max_turns"]):
                remaining = config["max_completion_tokens_per_session"] - metadata["completion_tokens"]
                if remaining <= 0:
                    metadata["status"] = "token_budget"
                    break
                rendered = tokenizer.apply_chat_template(messages, tools=TOOLS, tokenize=False,
                                                         add_generation_prompt=True, enable_thinking=True)
                token_ids = tokenizer.encode(rendered, add_special_tokens=False)
                if token_ids[0] != tokenizer.bos_token_id or token_ids.count(tokenizer.bos_token_id) != 1:
                    raise ValueError("Expected exactly one BOS token")
                stop_ids = [tokenizer.convert_tokens_to_ids(token) for token in
                            ("<|end_of_text|>", "<|eom_id|>", "<|eot_id|>")]
                request = {"model": MODEL, "prompt": token_ids,
                           "temperature": config["temperature"], "top_p": config["top_p"], "top_k": config["top_k"],
                           "max_tokens": min(config["max_tokens_per_turn"], remaining), "seed": session_seed + turn,
                           "stop_token_ids": stop_ids, "skip_special_tokens": False}
                append_json(directory / "trace.jsonl", {"event": "request", "turn": turn, "body": request,
                                                        "rendered_prompt": rendered})
                inference_start = time.perf_counter()
                try:
                    response = client.post("completions", json=request,
                                           headers={"X-Session-ID": container})
                finally:
                    metadata["elapsed_seconds"] += time.perf_counter() - inference_start
                if not response.is_success:
                    # Persist the response body, never an exception containing a credential-bearing URL.
                    append_json(directory / "trace.jsonl", {"event": "http_error", "status": response.status_code,
                                                            "body": response.text})
                    metadata["status"] = "http_error"
                    metadata["error_type"] = str(response.status_code)
                    break
                result = response.json()
                append_json(directory / "trace.jsonl", {"event": "response", "turn": turn, "body": result})
                choice = result["choices"][0]
                metadata["turns"] += 1
                metadata["completion_tokens"] += result["usage"]["completion_tokens"]
                metadata["prompt_tokens"] += result["usage"]["prompt_tokens"]
                metadata["finish_reason"] = choice["finish_reason"]
                if choice["finish_reason"] == "length":
                    metadata["status"] = "truncated"
                    break
                message = parse_completion(choice["text"], turn)
                messages.append(message)
                calls = message.get("tool_calls") or []
                if not calls:
                    (directory / "final_message.md").write_text(message.get("content") or "")
                    metadata["status"] = "completed"
                    break
                for call in calls:
                    tool_start = time.perf_counter()
                    content = execute_tool(container, call)
                    metadata["tool_seconds"] += time.perf_counter() - tool_start
                    tool_result = {"role": "tool", "tool_call_id": call["id"], "content": content}
                    messages.append(tool_result)
                    append_json(directory / "trace.jsonl", {"event": "tool_result", "turn": turn, "body": tool_result})
            else:
                metadata["status"] = "turn_budget"
    except (httpx.HTTPError, subprocess.SubprocessError, OSError, ValueError, TypeError, KeyError) as error:
        # Each independent session must leave an accounted-for failure; other
        # sessions continue. The CLI returns nonzero when any session failed.
        metadata["status"] = "infrastructure_error"
        metadata["error_type"] = type(error).__name__
    finally:
        if started:
            subprocess.run(["docker", "rm", "-f", container], capture_output=True, check=True)
        for suffix, destination in [("contacts.txt", "contacts.txt"), ("script.py", "script.py")]:
            expected = work / anon / f"{anon}_{suffix}"
            if expected.is_file() and not expected.is_symlink():
                shutil.copyfile(expected, directory / destination)
        metadata["contacts_present"] = (directory / "contacts.txt").is_file()
        metadata["script_present"] = (directory / "script.py").is_file()
        if metadata["status"] == "completed" and not metadata["contacts_present"] and not smoke:
            metadata["status"] = "missing_contacts"
        metadata["total_seconds"] = time.perf_counter() - start
        (directory / "outcome.json").write_text(json.dumps(metadata, indent=2) + "\n")
        (directory / "messages.json").write_text(json.dumps(messages, indent=2) + "\n")
    print(f"{row['target']} run{run}: {metadata['status']} turns={metadata['turns']} tokens={metadata['completion_tokens']}", flush=True)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/mochi")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--image", default="exp393-python")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    endpoint = args.endpoint_file.read_text().strip()
    image = subprocess.check_output(["docker", "image", "inspect", args.image, "--format", "{{.Id}}"], text=True).strip()
    config = protocol(image)
    tokenizer = AutoTokenizer.from_pretrained(ROOT / "artifacts/tokenizer", local_files_only=True)
    config["transport"] = "completions with local pinned chat template and native Hermes parsing"
    config["tokenizer_files"] = {p.name: sha256(p.read_bytes()) for p in sorted((ROOT / "artifacts/tokenizer").glob("*")) if p.is_file()}
    args.output.mkdir(parents=True, exist_ok=True)
    config_path = args.output / "protocol.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Existing protocol differs; refusing to change a run")
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    rows = list(csv.DictReader((ROOT / "data/targets.csv").open()))
    jobs = [(row, i, k) for i, row in enumerate(rows) for k in range(3)]
    if args.smoke:
        jobs = [({"target": "smoke", "anon_id": "work", "sequence": "A"}, 0, 0)]
    jobs = [(row, i, k) for row, i, k in jobs if not (args.output / f"{row['target']}_run{k}" / "outcome.json").exists()]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_one, row, i, k, endpoint, config, args.output, tokenizer, args.smoke) for row, i, k in jobs]
        for future in as_completed(futures):
            future.result()
            outcomes = [json.loads(path.read_text()) for path in sorted(args.output.glob("*/outcome.json"))]
            write_csv(args.output / "timings.csv", outcomes)
    outcomes = [json.loads(path.read_text()) for path in sorted(args.output.glob("*/outcome.json"))]
    if any(row["status"] != "completed" for row in outcomes):
        raise SystemExit("One or more sessions failed; see outcomes and traces. No quality retries were performed.")


if __name__ == "__main__":
    main()
