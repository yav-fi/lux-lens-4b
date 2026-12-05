"""Recover V3.1 after export without rebuilding training or selection."""

import argparse
import asyncio
import fcntl
import json
import math
from pathlib import Path

from lux_frontier.v2.grading import digest, grade, load_envelope
from research.v31 import evaluation as ev
from research.v31 import experiment as original
from research.v31.recovery import export as portable

ARMS = ("nominal", "yield")
SEAL = original.REMOTE / "export-recovery.json"


def training_receipts(bundle):
    plan, roster, batches, *_ = bundle
    paths = []
    states = {}
    for arm in ARMS:
        directory = original.REMOTE / arm
        progress = directory / "progress.json"
        state = original.saved_state(progress)
        milestones = state["milestones"]
        if (
            state["step"] != original.freeze.UPDATES
            or set(milestones) != set(map(str, plan["steps"]))
            or state["optimizer"] != milestones[str(state["step"])]["optimizer"]
        ):
            raise ValueError(f"{arm} training recovery is incomplete")
        paths.append(progress)
        run_ids = set()
        for step, saved in milestones.items():
            for field, kind in (("optimizer", "training"), ("sampler", "sampler")):
                parsed = original.tinker.ParsedCheckpointTinkerPath.from_tinker_path(
                    saved[field]
                )
                if parsed.checkpoint_type != kind or not parsed.checkpoint_id.endswith(
                    f"/v31-{arm}-{int(step):03d}"
                ):
                    raise ValueError("invalid milestone path")
                run_ids.add(parsed.training_run_id)
        if len(run_ids) != 1:
            raise ValueError("milestones mix training runs")
        for step, batch in enumerate(batches, 1):
            path = directory / f"update-{step:03d}.json"
            record = json.loads(path.read_text())
            metrics = record["metrics"]
            if len(record["groups"]) != len(batch.examples) or not all(
                math.isfinite(v) for v in metrics.values()
            ):
                raise ValueError(f"invalid completed training update {arm}/{step}")
            if (
                metrics["v31_syntax_bound"]
                > original.model.FORMAT_GRADIENT_CAP * metrics["v31_grpo_logit_norm"]
                + 1e-9
            ):
                raise ValueError(
                    "saved training syntax gradient exceeds the frozen cap"
                )
            for row, example in zip(record["groups"], batch.examples, strict=True):
                task = example.task["task_id"]
                if (
                    row["task"] != task
                    or row["action_ids"] != list(example.original_ids)
                    or row["seed"]
                    != ev.seed_for("v31-group", plan["model_seed"], step, task)
                    or row["qualified"] != (task in roster["tiers"])
                    or len(row["actions"]) != plan["group"]
                    or any(not 0 <= a < 8 for a in row["actions"])
                    or row["counts"] != [row["actions"].count(i) for i in range(8)]
                ):
                    raise ValueError(
                        f"training receipt differs from frozen batch {arm}/{step}"
                    )
            paths.append(path)
        states[arm] = milestones
    return states, paths


def evaluation_receipts(
    name, records, checkpoints, contract, *, samples, forced, strict=False
):
    directory = original.REMOTE / "evaluation" / name
    kept, paths, missing = [], [], []
    for record in records:
        task, order, prompt = record["task"], record["order"], record["prompt"]
        for arm, checkpoint in checkpoints.items():
            identity = {
                "arm": arm,
                "checkpoint": checkpoint,
                "task": task["task_id"],
                "order": order,
                "prompt": digest(prompt),
                "samples": samples,
                "forced": forced,
            }
            path = directory / (digest(identity) + ".json")
            if not path.exists():
                missing.append(ev.row_quote(prompt, contract.tails, samples, forced))
                continue
            receipt = load_envelope(path, "evaluation")
            row = receipt["result"]
            context = {
                "task": task["task_id"],
                "arm": arm,
                "order": order,
                "lineage": record["lineage"],
                "stratum": record["stratum"],
                "representative": record["representative"],
                "target_pair": record.get("target_pair"),
                "coarse": record.get("coarse", record["lineage"]),
            }
            if (
                receipt["identity"] != identity
                or any(row[k] != v for k, v in context.items())
                or len(row.get("responses", [])) != samples
                or len(row.get("forced_logps", [])) != (8 if forced else 0)
            ):
                raise ValueError(f"invalid evaluation receipt {path}")
            if any(not math.isfinite(p) or p > 0 for p in row.get("forced_logps", [])):
                raise ValueError(f"invalid forced log probabilities in {path}")
            for i, response in enumerate(row.get("responses", [])):
                namespace = (
                    "v28-full-development" if name == "legacy" else name.split("-")[0]
                )
                graded = grade(
                    task,
                    response["text"],
                    phase="development",
                    clean=response["error"] != "unclean_completion",
                )
                if (
                    response["index"] != i
                    or response["seed"]
                    != ev.seed_for(namespace, task["task_id"], order, i)
                    or any(response[k] != v for k, v in vars(graded).items())
                ):
                    raise ValueError(f"invalid completion receipt {path}")
            if ev.score_row(row, task) != row:
                raise ValueError(
                    f"saved evaluation scores differ from offline scoring in {path}"
                )
            paths.append(path)
            kept.append(row)
    if strict and (missing or set(directory.glob("*.json")) != set(paths)):
        raise ValueError(f"{name} does not contain exactly the frozen evaluation rows")
    return kept, paths, missing


def audit(bundle):
    plan, _, _, contract, _, clearance, _, calibration, _ = bundle
    if load_envelope(original.FREEZE, "plan") != plan:
        raise ValueError("original frozen experiment failed reconstruction")
    states, paths = training_receipts(bundle)
    selection_path = original.REMOTE / "selection.json"
    selection = load_envelope(selection_path, "selection")
    scores = {}
    counts = {}
    for step in plan["steps"]:
        checkpoints = {arm: states[arm][str(step)]["sampler"] for arm in ARMS}
        scores[step] = {}
        for name, records, samples, forced in (
            ("calibration", calibration, ev.CALIBRATION_SAMPLES, False),
            ("clearance", clearance, 0, True),
        ):
            cohort = f"{name}-{step}"
            rows, receipts, _ = evaluation_receipts(
                cohort,
                records,
                checkpoints,
                contract,
                samples=samples,
                forced=forced,
                strict=True,
            )
            scores[step][name] = ev.means(rows)
            counts[cohort] = len(rows)
            paths.extend(receipts)
    step, eligible = original.select_checkpoint(scores)
    if selection != {
        "freeze": digest(plan),
        "step": step,
        "eligible": eligible,
        "scores": {str(k): v for k, v in scores.items()},
        "checkpoints": {arm: states[arm][str(step)]["sampler"] for arm in ARMS},
    }:
        raise ValueError("saved checkpoint selection differs from the frozen rule")
    paths.append(selection_path)
    return selection, {arm: states[arm][str(step)] for arm in ARMS}, counts, paths


def pending(bundle, selection):
    _, _, _, contract, legacy, _, _, _, confirmation = bundle
    checkpoints = selection["checkpoints"]
    return (
        ("legacy", legacy, checkpoints, contract, ev.LEGACY_SAMPLES, False),
        (
            "confirmation",
            confirmation,
            {"untouched": original.MODEL, **checkpoints},
            contract,
            ev.CONFIRMATION_SAMPLES,
            True,
        ),
    )


async def remaining(service, budget, spec):
    name, records, checkpoints, contract, samples, forced = spec
    rows, _, missing = evaluation_receipts(
        name, records, checkpoints, contract, samples=samples, forced=forced
    )
    if not missing:
        return rows
    return await ev.collect(
        service,
        budget,
        name,
        records,
        checkpoints,
        contract,
        samples=samples,
        forced=forced,
    )


async def resume(bundle, selection, items, budget):
    plan, _, _, _, legacy, _, baseline, _, confirm = bundle
    service = original.tinker.ServiceClient()
    rest = service.create_rest_client()
    for item in items.values():
        for path in item.values():
            info = await rest.get_weights_info_by_tinker_path(path)
            if (info.base_model, info.lora_rank, info.is_lora) != (
                plan["model"],
                plan["rank"],
                True,
            ):
                raise ValueError(
                    "provider checkpoint metadata differs from the frozen base or rank"
                )
    if not (
        portable.export_root("yield", selection["step"]) / "external.json"
    ).exists():
        capacity = (
            await original.tinker.AdminClient().get_current_checkpoint_storage_usage()
        )
        if capacity.effective_rate_usd_per_gigabyte_month == 0 and (
            sum(row.checkpoint_count for row in capacity.data) + 1 > 100
            or sum(row.size_bytes for row in capacity.data)
            + (portable.export_root("nominal", selection["step"]) / portable.WEIGHTS)
            .stat()
            .st_size
            + 1024 * 1024
            > 100_000_000_000
        ):
            raise ValueError(
                "Tinker free checkpoint storage has no room for the selected yield export"
            )
    exports = {
        arm: await portable.export(service, arm, selection["step"], items[arm])
        for arm in ARMS
    }
    legacy_spec, confirmation_spec = pending(bundle, selection)
    rows = await remaining(service, budget, legacy_spec)
    archived = ev.legacy_report(rows + baseline)
    legacy_evidence = load_envelope(Path("outputs/v30/evidence.json"), "evidence")
    fresh = {r["task"]["task_id"]: r["task"] for r in legacy}
    for key, task in fresh.items():
        for i, bits in legacy_evidence["development_draws"][key]["passes"].items():
            task["outcomes"][i]["simulations"]["development"] = {
                "passed": sum(bits),
                "tested": len(bits),
            }
    fresh_stats = ev.legacy_report(
        [ev.score_row(r, fresh[r["task"]]) for r in rows + baseline]
    )
    confirmation_rows = await remaining(service, budget, confirmation_spec)
    report = {
        "plan": plan,
        "selection": selection,
        "exports": exports,
        "legacy": archived,
        "legacy_fresh": fresh_stats,
        "confirmation": ev.independent_report(confirmation_rows, confirm),
        "reserved_token_usd": budget.reserved,
    }
    original.freeze.write_once(original.REMOTE / "results.json", report, "report")
    print(json.dumps(report["confirmation"]["targets"], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "check", "resume"))
    parser.add_argument("--authorization")
    args = parser.parse_args()
    if args.action == "resume" and not args.authorization:
        parser.error("remote recovery requires approval of the exact recovery hash")
    with (original.REMOTE / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bundle = original.prepare()
        selection, items, counts, paths = audit(bundle)
        root = portable.export_root("nominal", selection["step"])
        portable.checked_external(root, "nominal", selection["step"])
        if (
            args.action != "prepare"
            and not (root / "portable" / "receipt.json").exists()
        ):
            raise ValueError(
                "prepare and verify the nominal adapter offline before recovery"
            )
        adapter = portable.portable_adapter(root, items["nominal"])
        source = (
            *sorted(Path(__file__).parent.glob("*.py")),
            Path("research/v31/EXPORT_RECOVERY.md"),
            Path("research/v31/run.sh"),
        )
        seal = {
            "freeze": digest(bundle[0]),
            "selection": digest(selection),
            "step": selection["step"],
            "items": items,
            "completed_receipts": digest(
                {str(p): original.fingerprint(p) for p in paths}
            ),
            "evaluation_rows": counts,
            "nominal_adapter": adapter,
            "base_config": portable.base_config_sha(),
            "sources": {str(p): original.fingerprint(p) for p in source},
        }
        budget = original.Budget(original.REMOTE / "reservations.jsonl")
        quote = {}
        for name, records, checkpoints, contract, samples, forced in pending(
            bundle, selection
        ):
            _, _, missing = evaluation_receipts(
                name, records, checkpoints, contract, samples=samples, forced=forced
            )
            quote[name] = {"rows": len(missing), "uncached_usd": math.fsum(missing)}
        remaining_cost = math.fsum(r["uncached_usd"] for r in quote.values())
        if budget.reserved + remaining_cost > bundle[0]["token_cap_usd"]:
            raise ValueError(
                "remaining evaluation would exceed the frozen reservation cap"
            )
        if args.action == "prepare":
            original.freeze.write_once(SEAL, seal, "recovery")
        elif load_envelope(SEAL, "recovery") != seal or (
            args.action == "resume" and args.authorization != digest(seal)
        ):
            raise ValueError(
                "recovery evidence, source, or authorization differs from the seal"
            )
        print(
            json.dumps(
                {
                    "authorization": digest(seal),
                    "step": selection["step"],
                    "closed_evaluation_rows": counts,
                    "reserved_usd": budget.reserved,
                    "remaining": quote,
                    "remaining_uncached_usd": remaining_cost,
                },
                indent=2,
            )
        )
        if args.action == "resume":
            result_path = original.REMOTE / "results.json"
            if result_path.exists():
                result = load_envelope(result_path, "report")
                if result["plan"] != bundle[0] or result["selection"] != selection:
                    raise ValueError(
                        "existing report differs from the frozen selection"
                    )
                print("V3.1 recovery is already complete.")
                return
            asyncio.run(resume(bundle, selection, items, budget))


if __name__ == "__main__":
    main()
