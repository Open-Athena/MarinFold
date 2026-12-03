"""Read-only gamma intake for 100 new source-balanced science items.

No generated code executes here. Native task/resource/control semantics and
accepted final-version evidence are checked as data; live execution qualification
is a separate credential-free sandbox step. All original identifiers stay private.
"""

import argparse
import base64
import csv
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import s3fs
from taskcompendium.runtime.shell import ShellToolConfig, resolve_shell_tool
from taskforge.model.workpiece import WORKPIECE

from prepare import canonical, sha, write_once

GAMMA_ROOT = (
    "marin-us-east-02a/marin4sc/taskforge/source-corpora/open-biology/science-taskforge-all386-private-20261202-v1"
)


def provenance(workspace: list[dict]) -> dict:
    """Decode provenance, never treating author code or metadata as executable."""
    matches = [r for r in workspace if r["path"].endswith("/provenance.json")]
    if len(matches) != 1:
        raise ValueError("Require unique source provenance")
    return json.loads(base64.b64decode(matches[0]["source"]["content_base64"], validate=True))


def old_families(old: Path, bank: Path) -> set[str]:
    with (bank / "native-outcomes.csv").open() as f:
        rows = list(csv.DictReader(f))
    result = set()
    for r in json.loads((old / "cohort.json").read_bytes()):
        original = rows[r["source_ordinal"]]
        workspace = json.loads(
            (bank / "inputs" / original["bank"] / (original["candidate_id"] + ".workspace.json")).read_bytes()
        )
        result.add(provenance(workspace)["cell"]["source"]["family"])
    return result


def eligible(workpiece) -> str | None:
    """Conservative interface/evidence gate, not scientific/rights clearance."""
    if workpiece.terminal != "accepted" or workpiece.submission is None:
        return "not_accepted"
    if workpiece.decisions[-1].kind != "accept" or workpiece.decisions[-1].revert:
        return "reverted_or_not_accepted"
    if not workpiece.evidence or workpiece.submission.digest != workpiece.evidence[-1].task_digest:
        return "accepted_version_evidence_mismatch"
    evidence = workpiece.evidence[-1]
    if evidence.lowering_error is not None:
        return "lowering_error"
    if not evidence.controls or any(not c.met for c in evidence.controls):
        return "control_failure"
    if (
        not evidence.solver
        or any(
            t.cause is not None or t.grade is None or str(t.grade.status) not in ("graded", "submission_failure")
            for t in evidence.solver
        )
        or not any(str(t.grade.status) == "graded" for t in evidence.solver)
    ):
        return "unscored_screening_trial"
    # Prior screening submission failures are NOT science failures or labels for
    # this study. They do not invalidate an otherwise controlled accepted task.
    task = workpiece.submission.task
    if task.grader.placement.kind != "grader_machine":
        return "requires_separate_private_verifier"
    if "shell" not in task.environment_requirements.capabilities:
        return "missing_shell"
    if task.final_tools or len(task.interaction_tools) > 1 or task.environment_requirements.environment_variables:
        return "unsupported_interface"
    if any(b.kind != "shell" or b.command_parameter != "command" for b in task.tool_bindings.values()):
        return "unsupported_tool_binding"
    if resolve_shell_tool(task, ShellToolConfig()) is None:
        return "unresolved_shell"
    if not any(c.kind == "positive" for c in workpiece.submission.controls) or not any(
        c.kind == "negative" for c in workpiece.submission.controls
    ):
        return "missing_controls"
    if task.answer_format.kind != "json_value":
        return "non_json_answer"
    if not task.resources.worker:
        return "missing_worker_inputs"
    # Files in the actor are frozen inputs, never reference/grader artifacts.
    if any(
        "grader" in Path(r.path).name.lower() or "reference" in Path(r.path).name.lower() for r in task.resources.worker
    ):
        return "worker_reference_filename_requires_review"
    return None


def prepare(args: argparse.Namespace) -> None:
    """Snapshot terminal workpieces and select one deterministic item per new source."""
    args.root.mkdir(parents=True, exist_ok=False)
    args.root.chmod(0o700)
    exclusions = old_families(args.old, args.old_bank)
    control_exclusions = (
        {}
        if args.control_exclusions is None
        else {r["workpiece_sha256"]: r["reason"] for r in json.loads(args.control_exclusions.read_bytes())}
    )
    if any(reason != "failed_live_artifact_compatibility" for reason in control_exclusions.values()):
        raise ValueError("Live exclusions need explicit technical review, never outcome filtering")
    if args.snapshots is None:
        state = json.loads(args.gamma_state.read_bytes())
        snapshots = [args.gamma_local / "tranche64-completion.json"]
        snapshots.extend(Path(v["file"]) for v in state["batch_progress"].values())
    else:
        snapshots = sorted(args.snapshots.glob("*.json"))
        if not snapshots:
            raise ValueError("Empty frozen inventory snapshots")
    accepted = {}
    rowmap = {}
    for p in args.gamma_local.glob("*rows.json"):
        data = json.loads(p.read_bytes())
        if not isinstance(data, list):
            continue
        for row in data:
            if "input" in row and isinstance(row["input"], dict):
                x = row["input"]
                rowmap[(x["bank"], x["candidate_id"])] = row
    for index, p in enumerate(snapshots):
        data = json.loads(p.read_bytes())
        write_once(args.root / "source_snapshots" / f"{index}.json", p.read_bytes())
        for r in data.get("outcomes", []):
            if r["terminal"] != "accepted":
                continue
            d = r["decision"] if "decision" in r else r["last_decision"]
            if d.get("revert") is False:
                accepted[(r["bank"], r["candidate_id"])] = r
    fs = s3fs.S3FileSystem(
        key=os.environ["CW_KEY_ID"],
        secret=os.environ["CW_KEY_SECRET"],
        client_kwargs={"endpoint_url": "https://cwobject.com"},
        config_kwargs={"s3": {"addressing_style": "virtual"}},
    )

    cache_index = (
        {}
        if args.cached_pool is None
        else {(r["bank"], r["candidate_id"]): r for r in json.loads((args.cached_pool / "inventory.json").read_bytes())}
    )

    def hydrate(key: tuple[str, str]) -> dict:
        bank, cid = key
        out = args.root / "pool" / bank / cid
        out.mkdir(parents=True)
        workspace_raw = (
            fs.cat_file(rowmap[key]["input"]["workspace"])
            if args.cached_pool is None
            else (args.cached_pool / "pool" / bank / cid / "workspace.json").read_bytes()
        )
        workspace = json.loads(workspace_raw)
        if sha(workspace_raw) != rowmap[key]["input"]["workspace_sha256"]:
            raise ValueError("Workspace checksum mismatch")
        write_once(out / "workspace.json", workspace_raw)
        prov = provenance(workspace)
        source = prov["cell"]["source"]
        raw = (
            fs.cat_file(f"{GAMMA_ROOT}/results/{bank}/{cid}/workpiece.json")
            if args.cached_pool is None
            else (args.cached_pool / "pool" / bank / cid / "workpiece.json").read_bytes()
        )
        if args.cached_pool is not None and sha(raw) != cache_index[key]["workpiece_sha256"]:
            raise ValueError("Cached final workpiece checksum mismatch")
        write_once(out / "workpiece.json", raw)
        wp = WORKPIECE.validate_json(raw)
        reason = eligible(wp)
        if sha(raw) in control_exclusions:
            reason = control_exclusions[sha(raw)]
        if source["family"] in exclusions:
            reason = "overlaps_existing_source_family"
        if source.get("private_generation_approved") is not True:
            reason = "private_scope_not_confirmed"
        return {
            "bank": bank,
            "candidate_id": cid,
            "source_family": source["family"],
            "source_id": source["id"],
            "workpiece_path": str((out / "workpiece.json").resolve()),
            "workpiece_sha256": sha(raw),
            "workspace_sha256": sha(workspace_raw),
            "reason": reason,
            "native_band": accepted[key].get("decision", accepted[key].get("last_decision"))["band"],
        }

    ordered = sorted(accepted, key=lambda k: sha(canonical([args.seed, *k])))
    with ThreadPoolExecutor(max_workers=8) as pool:
        inventory = list(pool.map(hydrate, ordered))
    write_once(args.root / "inventory.json", canonical(inventory))
    selected = []
    seen = set()
    for r in inventory:
        if r["reason"] is not None or r["source_family"] in seen:
            continue
        seen.add(r["source_family"])
        selected.append(r)
        if len(selected) == args.items:
            break
    if len(selected) != args.items:
        raise ValueError("Not enough eligible new source families; no silent target reduction")
    cohort = []
    for i, r in enumerate(selected):
        wp = WORKPIECE.validate_json(Path(r["workpiece_path"]).read_bytes())
        task = wp.submission.task
        target = args.root / "accepted" / f"{i:03d}.json"
        raw = Path(r["workpiece_path"]).read_bytes()
        write_once(target, raw)
        cohort.append(
            {
                **r,
                "item": i,
                "source_group": 7 + i,
                "source_ordinal": i,
                "workpiece_path": str(target.resolve()),
                "task_sha256": sha(task.model_dump_json().encode()),
                "old_rewards": [t.grade.reward for t in wp.evidence[-1].solver],
                "screening_statuses": [str(t.grade.status) for t in wp.evidence[-1].solver],
            }
        )
        write_once(args.root / "tasks" / f"{i:03d}.json", task.model_dump_json().encode())
    write_once(args.root / "cohort.json", canonical(cohort))
    write_once(
        args.root / "selection.json",
        canonical(
            {
                "new_items": len(cohort),
                "distinct_source_record_families": len(seen),
                "existing_source_families_excluded": len(exclusions),
                "provisional_pool": len(inventory),
                "eligible_candidates": sum(r["reason"] is None for r in inventory),
                "seed": args.seed,
                "selection": "hash-ordered source-balanced one per new record family, no new respondent outcomes used",
                "study_level_independence": "not established beyond explicit source-record grouping",
                "native_bands_are_not_difficulty_truth": True,
                "live_exclusions_sha256": None
                if args.control_exclusions is None
                else sha(args.control_exclusions.read_bytes()),
                "prior_submission_failures_are_not_science_failures_or_calibration_labels": True,
                "separate_private_verifier_required": True,
                "new_paid_calls": 0,
                "scientific_rights_training_clearance": False,
            }
        ),
    )
    print(
        json.dumps(
            {
                "items": len(cohort),
                "new_source_record_groups": len(seen),
                "eligible_pool": sum(r["reason"] is None for r in inventory),
                "new_paid_calls": 0,
            }
        )
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--old", type=Path, required=True)
    p.add_argument("--old-bank", type=Path, required=True)
    p.add_argument("--gamma-state", type=Path, required=True)
    p.add_argument("--gamma-local", type=Path, required=True)
    p.add_argument("--control-exclusions", type=Path)
    p.add_argument("--snapshots", type=Path)
    p.add_argument("--cached-pool", type=Path)
    p.add_argument("--items", type=int, default=100)
    p.add_argument("--seed", type=int, default=3830319)
    args = p.parse_args()
    if args.items != 100:
        raise ValueError("User authorized exactly100 additional items")
    prepare(args)


if __name__ == "__main__":
    main()
