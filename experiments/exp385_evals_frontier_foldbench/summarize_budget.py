"""Reconcile known API charges, unresolved liabilities and shared authorized caps."""

from protocol import ROOT, read_json, write_json

STAGES = ("pilot", "round2", "cb8", "structure", "cb8_round2")


def main() -> None:
    """Save accounting that never mistakes a missing bill for a free prediction."""
    stages = {}
    for stage in STAGES:
        paths = [*(ROOT / "artifacts" / stage).glob("*/*/intent.json"),
                 *(ROOT / "artifacts/service_failures" / stage).glob("*/*/intent.json")]
        charged, reserved, outstanding, unknown = 0.0, 0.0, 0, []
        for path in paths:
            result_path = path.with_name("result.json")
            result = read_json(result_path) if result_path.exists() else None
            if result is None or result.get("cost_usd") is None:
                reserved += read_json(path)["reservation_usd"]
                unknown.append(str(path.relative_to(ROOT)))
                outstanding += result is None
            else:
                charged += result["cost_usd"]
        rejected = len(list((ROOT / "artifacts/gateway_rejections" / stage).glob("*/*/result.json")))
        stages[stage] = {"known_charged_usd": charged, "unknown_or_outstanding_reserved_usd": reserved,
                         "committed_upper_bound_usd": charged + reserved, "n_physical_requests": len(paths) + rejected,
                         "n_zero_charge_gateway_rejections": rejected,
                         "n_outstanding_requests": outstanding, "unknown_cost_records": unknown}
    followup = {field: sum(stages[s][field] for s in STAGES if s != "pilot")
                for field in ("known_charged_usd", "unknown_or_outstanding_reserved_usd", "committed_upper_bound_usd",
                              "n_physical_requests", "n_outstanding_requests")}
    followup["cap_usd"] = 100
    followup["uncommitted_budget_usd"] = 100 - followup["committed_upper_bound_usd"]
    if followup["committed_upper_bound_usd"] > 100 or stages["pilot"]["committed_upper_bound_usd"] > 25:
        raise ValueError("Committed API liability exceeds an authorized stage cap")
    write_json(ROOT / "data/budget_summary.json", {"stages": stages, "followup": followup,
               "pilot_cap_usd": 25,
               "known_total_charged_usd": sum(s["known_charged_usd"] for s in stages.values()),
               "zero_charge_gateway_rejections": len(list((ROOT / "artifacts/gateway_rejections").glob("*/*/*/result.json"))),
               "policy": "Pilot cap $25; all four follow-up stages share $100; unknown cost retains full original reservation"})
    print(followup)


if __name__ == "__main__":
    main()
