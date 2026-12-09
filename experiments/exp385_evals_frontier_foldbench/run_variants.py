"""Run both eight-protein pilots concurrently only if their full worst-case cost fits."""

import argparse
import asyncio
import fcntl
from pathlib import Path

import httpx

from protocol import MODEL_SPECS, ROOT, make_variant_request, read_json, reserve_cost
from run import budget_usage, load_key, recover_gateway_rejections, run_stage


def remaining_reservation() -> float:
    """Bound all remaining pilot calls, making cross-arm concurrent dispatch safe."""
    models = read_json(ROOT / "data/models.json")
    total = 0.0
    for stage in ("cb8", "structure"):
        frozen = read_json(ROOT / f"data/{stage}_protocol.json")
        for target in read_json(ROOT / "data/targets.json"):
            if target["stage"] != "pilot":
                continue
            for model in MODEL_SPECS:
                directory = ROOT / "artifacts" / stage / target["stem"] / model.replace("/", "--")
                if (directory / "intent.json").exists():
                    continue
                request = make_variant_request(target["input_seq"], model, stage, frozen["max_tokens"])
                total += reserve_cost(request, models[model]["pricing"])
    return total


async def run(key: str, concurrency: int) -> None:
    """Pre-reserve the entire two-arm workload before allowing either arm to dispatch."""
    needed = remaining_reservation()
    used = budget_usage("cb8")
    if used + needed > 100:
        raise ValueError(f"Full pilots cannot be reserved concurrently: {used + needed:.4f} > 100; run stages sequentially")
    async with httpx.AsyncClient(headers={"Authorization": f"Bearer {key}"}) as client:
        response = await client.get("https://openrouter.ai/api/v1/credits")
        response.raise_for_status()
        data = response.json()["data"]
        if float(data["total_credits"]) - float(data["total_usage"]) < needed:
            raise ValueError("Account cannot reserve both entire pilots")
    print(f"Both pilots: ${used:.4f} already charged/reserved; ${needed:.4f} maximum additional cost", flush=True)
    await asyncio.gather(*(run_stage(stage, key, concurrency, None) for stage in ("cb8", "structure")))


def main() -> None:
    """Use the same exclusive runner lock and shared $100 post-pilot budget."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key-file", type=Path)
    parser.add_argument("--concurrency-per-arm", type=int, default=8)
    parser.add_argument("--retry-gateway-rejections", action="store_true")
    args = parser.parse_args()
    with (ROOT / "artifacts/runner.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.retry_gateway_rejections:
            for stage in ("cb8", "structure"):
                recover_gateway_rejections(stage)
        asyncio.run(run(load_key(args.key_file), args.concurrency_per_arm))


if __name__ == "__main__":
    main()
