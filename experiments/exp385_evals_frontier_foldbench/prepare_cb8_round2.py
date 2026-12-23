"""Freeze a larger conventional-contact round on the remaining hash-ordered targets."""

import subprocess

from protocol import (
    MODEL_SPECS,
    REPO,
    ROOT,
    digest,
    make_variant_request,
    read_json,
    write_json,
)


def main() -> None:
    """Carry the completed Cβ8 pilot's exact prompt/model/ceiling into disjoint targets."""
    path = ROOT / "data/cb8_round2_protocol.json"
    if path.exists():
        raise FileExistsError(path)
    targets = read_json(ROOT / "data/targets.json")
    pilot = [t for t in targets if t["stage"] == "pilot"]
    for target in pilot:
        for model in MODEL_SPECS:
            result = read_json(ROOT / "artifacts/cb8" / target["stem"] / model.replace("/", "--") / "result.json")
            if result["status"] not in {"valid", "invalid_output"} or result.get("error") == "in_band_api_error":
                raise ValueError("Cβ8 pilot has unresolved service failures")
    protocol = read_json(ROOT / "data/cb8_protocol.json")
    pins = read_json(REPO / "experiments/exp311_evals_helico_exp277_contact_count_sweep/data/input_manifest.json")["files_sha256"]
    selected = [t for t in targets if t["stage"] == "round2" and f"{t['stem']}.cif.gz" in pins]
    excluded = [t["stem"] for t in targets if t["stage"] == "round2" and f"{t['stem']}.cif.gz" not in pins]
    protocol = {**protocol, "stage": "cb8_round2", "cb8_round2_cap_usd": 100,
                "git_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                "selection": "Exploratory selection of the conventional-contact setting after the original eight-target pilots; remaining targets retain their previously frozen hash order",
                "shared_budget": {"cap_usd": 100, "stages": ["round2", "cb8", "structure", "cb8_round2"]},
                "target_stems": [t["stem"] for t in selected],
                "excluded_before_inference": {stem: "No verified exp311 reference bundle" for stem in excluded},
                "request_sha256": {t["stem"]: {m: digest(make_variant_request(t["input_seq"], m, "cb8", protocol["max_tokens"]))
                                                 for m in MODEL_SPECS} for t in selected}}
    del protocol["cb8_cap_usd"]
    write_json(path, protocol)


if __name__ == "__main__":
    main()
