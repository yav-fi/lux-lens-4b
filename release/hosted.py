"""Authorized fresh hosted replay using the frozen method and both recovery fixes."""

import argparse
import asyncio
import fcntl
import json
from copy import deepcopy
from pathlib import Path

from lux_frontier.v2.grading import digest, load_envelope
from research.v31 import evaluation as ev
from research.v31 import experiment as original
from research.v31.recovery import export as portable
from research.v31.recovery import resume as recovery
from research.v31.release.readout import rebuilt_bundle
from research.v31.report_recovery.finalize import confirmation_report

ARMS = recovery.ARMS


async def select(service, budget, plan, states, contract, calibration, clearance):
    path = original.REMOTE / "selection.json"
    if path.exists():
        selection = load_envelope(path, "selection")
        step = selection["step"]
        if (
            selection["freeze"] != digest(plan)
            or step not in plan["steps"]
            or selection["checkpoints"]
            != {a: states[a][str(step)]["sampler"] for a in ARMS}
        ):
            raise ValueError("saved selection differs from the authorized replay")
        return selection

    scores = {}
    for step in plan["steps"]:
        checkpoints = {a: states[a][str(step)]["sampler"] for a in ARMS}
        scores[step] = {
            name: ev.means(
                await recovery.remaining(
                    service,
                    budget,
                    (f"{name}-{step}", records, checkpoints, contract, samples, forced),
                )
            )
            for name, records, samples, forced in (
                ("calibration", calibration, ev.CALIBRATION_SAMPLES, False),
                ("clearance", clearance, 0, True),
            )
        }
    step, eligible = original.select_checkpoint(scores)
    selection = {
        "freeze": digest(plan),
        "step": step,
        "eligible": eligible,
        "scores": {str(k): v for k, v in scores.items()},
        "checkpoints": {a: states[a][str(step)]["sampler"] for a in ARMS},
    }
    original.freeze.write_once(path, selection, "selection")
    return selection


async def execute(bundle, service, budget, capacity):
    (
        plan,
        roster,
        batches,
        contract,
        legacy,
        clearance,
        baseline,
        calibration,
        confirm,
    ) = bundle
    path = original.REMOTE / "results.json"
    if path.exists():
        result = load_envelope(path, "report")
        if result["plan"] != plan:
            raise ValueError("completed replay differs from the authorized freeze")
        return result

    states = {
        arm: await original.train(
            service, arm, batches, roster["tiers"], budget, contract
        )
        for arm in ARMS
    }
    selection = await select(
        service, budget, plan, states, contract, calibration, clearance
    )
    step = selection["step"]
    items = {arm: states[arm][str(step)] for arm in ARMS}
    rest = service.create_rest_client()
    for item in items.values():
        for checkpoint in (item["optimizer"], item["sampler"]):
            info = await rest.get_weights_info_by_tinker_path(checkpoint)
            if (info.base_model, info.lora_rank, info.is_lora) != (
                plan["model"],
                plan["rank"],
                True,
            ):
                raise ValueError(
                    "provider checkpoint differs from the frozen base or rank"
                )

    pending_exports = sum(
        not (portable.export_root(arm, step) / "external.json").exists() for arm in ARMS
    )
    if pending_exports:
        usage = await capacity()
        # Apply the recovery's free-tier limits before requesting new exports.
        if usage.effective_rate_usd_per_gigabyte_month == 0 and (
            sum(row.checkpoint_count for row in usage.data) + pending_exports > 100
            or sum(row.size_bytes for row in usage.data) + pending_exports * 150_000_000
            > 100_000_000_000
        ):
            raise ValueError(
                "checkpoint storage has insufficient space for the selected exports"
            )
    exports = {
        arm: await portable.export(service, arm, step, items[arm]) for arm in ARMS
    }

    legacy_spec, confirmation_spec = recovery.pending(bundle, selection)
    legacy_rows = await recovery.remaining(service, budget, legacy_spec) + baseline
    confirmation_rows = await recovery.remaining(service, budget, confirmation_spec)
    historical_evidence = load_envelope(Path("outputs/v30/evidence.json"), "evidence")
    fresh = {r["task"]["task_id"]: deepcopy(r["task"]) for r in legacy}
    for key, task in fresh.items():
        for candidate, bits in historical_evidence["development_draws"][key][
            "passes"
        ].items():
            task["outcomes"][candidate]["simulations"]["development"] = {
                "passed": sum(bits),
                "tested": len(bits),
            }
    report = {
        "plan": plan,
        "selection": selection,
        "exports": exports,
        "legacy": ev.legacy_report(legacy_rows),
        "legacy_fresh": ev.legacy_report(
            [ev.score_row(r, fresh[r["task"]]) for r in legacy_rows]
        ),
        "confirmation": confirmation_report(confirmation_rows, confirm),
        "reserved_token_usd": budget.reserved,
    }
    original.freeze.write_once(path, report, "report")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authorize", required=True, metavar="FROZEN_PLAN_SHA256")
    args = parser.parse_args()
    plan = load_envelope(original.FREEZE, "plan")
    if args.authorize != digest(plan):
        parser.error("authorization does not match the original frozen plan")
    marker = original.REMOTE / "authorized-replay.json"
    if not marker.exists() and (
        original.REMOTE.exists() or (original.ROOT / "permanent").exists()
    ):
        parser.error(
            "use a clean replay workspace without archived remote receipts or adapters"
        )
    bundle = rebuilt_bundle()
    if (
        plan["token_cap_usd"] != original.CAP
        or plan["total_uncached_usd"] > original.CAP
    ):
        parser.error("the frozen quote or token cap is invalid")
    if not marker.exists():
        original.REMOTE.mkdir(parents=True, exist_ok=False)
    with (original.REMOTE / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        original.freeze.write_once(marker, {"freeze": args.authorize}, "replay")
        budget = original.Budget(original.REMOTE / "reservations.jsonl")
        if budget.reserved > original.CAP:
            raise ValueError("replay ledger exceeds its authorized token cap")

        async def capacity():
            return await original.tinker.AdminClient().get_current_checkpoint_storage_usage()

        result = asyncio.run(
            execute(bundle, original.tinker.ServiceClient(), budget, capacity)
        )
        print(json.dumps(result["confirmation"]["targets"], indent=2))


if __name__ == "__main__":
    main()
