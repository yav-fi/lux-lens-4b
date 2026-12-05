"""Prepare and authorize a three-arm V3.1 run on a genuine original seal."""

import argparse
import asyncio
import fcntl
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import mean

from lux_frontier.tinker_backend import MODEL, RENDERER, load_renderer
from lux_frontier.v2 import experiment as sealed
from lux_frontier.v2.benchmark import load_tasks, render
from lux_frontier.v2.evaluation import METRICS, evaluate, paired_interval
from lux_frontier.v2.grading import digest, load_envelope
from lux_frontier.v2.rl import RATES, Settings, enforce, estimate, inference
from research.v31 import experiment as original
from research.v31.recovery import export as portable
from research.v31.release.readout import rebuilt_bundle

ARM_NAMES = ("untouched_qwen", "nominal_only_qwen", "yield_aware_qwen")
REFERENCE_NAMES = tuple(r for r in sealed.REFERENCES if r != "random_reward_qwen")
INSPECTED = (
    "outputs/v2-curriculum/manifest.json",
    "outputs/v21-pilot-100/manifest.json",
)
V31_RUN_START = datetime.fromisoformat("2026-12-04T23:16:12-05:00")


def prepare(source, seal_path, ranker_path):
    # Read only registered input metadata before allowing any final task data.
    manifest = load_envelope(source, "manifest")
    seal = load_envelope(seal_path, "seal")
    if seal["version"] != sealed.SEAL_VERSION or seal["manifest_sha256"] != digest(
        manifest
    ):
        raise ValueError("supply the original matching manifest and seal")
    created = datetime.fromisoformat(seal["created_utc"])
    if created.tzinfo is None or created >= V31_RUN_START:
        raise ValueError("the original final seal must predate the V3.1 run")
    ids = {row["id"] for row in manifest["task_index"] if row["split"] == "test"}
    if not ids or ids != set(seal["task_ids"]) or ids != set(seal["task_sha256"]):
        raise ValueError("the original sealed membership is incomplete")
    for path in INSPECTED:
        known = load_envelope(Path(path), "manifest")
        if ids.intersection(
            r["id"] for r in known["task_index"] if r["split"] == "test"
        ):
            raise ValueError(
                "the proposed panel includes previously inspected pilot briefs"
            )
    simulation = manifest.get("manufacturing", {})
    if (
        simulation != seal["simulation"]
        or simulation.get("phase") != "final"
        or simulation.get("fidelity") != "definitive"
        or simulation.get("builds", 0) < 100
        or set(simulation.get("task_ids", ())) != ids
        or seal["primary"] != "nominal_pass_and_observed_simulated_yield_at_target"
        or tuple(seal["comparisons"]) != sealed.REFERENCES
    ):
        raise ValueError(
            "the original definitive score and comparison registry is required"
        )
    ranker_manifest = load_envelope(ranker_path, "manifest")
    if digest(ranker_manifest) not in (digest(manifest), *seal["inspected_manifests"]):
        raise ValueError("the engineering ranker training source was not registered")
    settings = Settings.model_validate(seal["sample_settings"])
    if settings.position_offsets != (0,):
        raise ValueError(
            "the original final runner supports single registered order only"
        )
    tasks = load_tasks(source, split="test")
    sealed.verify_seal(seal_path, source, tasks, settings)
    independent = len(set(sealed.clusters(tasks)))
    if independent != seal["independent_lineages"] or independent < 2:
        raise ValueError("sealed independent lineage count does not match")

    bundle = rebuilt_bundle()
    plan, roster = bundle[:2]
    if plan != load_envelope(original.FREEZE, "plan"):
        raise ValueError("the original V3.1 plan failed verification")
    results = load_envelope(original.REMOTE / "results.json", "report")
    selected = load_envelope(original.REMOTE / "selection.json", "selection")
    if (
        results["selection"] != selected
        or selected["step"] != 32
        or selected["freeze"] != digest(plan)
    ):
        raise ValueError(
            "the final evaluation requires the completed update-32 selection"
        )
    # Transfer uses the frozen native sampler IDs recorded with the verified
    # portable exports, so deployment conversion cannot affect this experiment.
    checkpoints = dict(
        zip(
            ARM_NAMES,
            (
                None,
                selected["checkpoints"]["nominal"],
                selected["checkpoints"]["yield"],
            ),
            strict=True,
        )
    )
    for arm, receipt in results["exports"].items():
        root = portable.export_root(arm, selected["step"])
        if (
            not (root / "portable" / "receipt.json").is_file()
            or portable.portable_adapter(
                root, {k: receipt[k] for k in ("optimizer", "sampler")}
            )
            != receipt
            or receipt["sampler"] != selected["checkpoints"][arm]
        ):
            raise ValueError(f"{arm} adapter failed integrity verification")
    previous = {
        r["task"]["task_id"]: r["task"]
        for cohort in (
            roster["train"],
            roster["calibration"],
            roster["confirmation"],
            bundle[4],
            bundle[5],
        )
        for r in cohort
    }
    sealed.check_isolation(
        [*tasks, *({**t, "split": "development"} for t in previous.values())]
    )

    _, renderer = load_renderer()
    prompt_lengths = [
        len(
            renderer.build_generation_prompt(
                [
                    {
                        "role": "user",
                        "content": render(
                            task,
                            settings.representation,
                            format_example=settings.format_example,
                        ),
                    }
                ]
            ).to_ints()
        )
        for task in tasks
    ]
    if not all(0 < n <= settings.max_prompt_tokens for n in prompt_lengths):
        raise ValueError("sealed prompts exceed the original token bounds")
    per_arm_samples = len(tasks) * settings.eval_samples
    bound = estimate(settings, groups=0, other_samples=per_arm_samples)
    enforce(bound, settings)
    cost = (
        len(ARM_NAMES)
        * settings.eval_samples
        * (
            sum(prompt_lengths) * RATES["prefill"]
            + len(tasks) * settings.max_tokens * RATES["generated"]
        )
        / 1e6
    )
    frozen = {
        "original_seal": digest(seal),
        "final_manifest": digest(manifest),
        "ranker_manifest": digest(ranker_manifest),
        "v31_freeze": digest(plan),
        "selection": digest(selected),
        "checkpoints": checkpoints,
        "briefs": len(tasks),
        "independent_lineages": independent,
        "samples_per_arm": per_arm_samples,
        "sequential_rpc_count": len(ARM_NAMES)
        * (per_arm_samples if settings.sampling == "separate" else len(tasks)),
        "uncached_max_completion_usd": cost,
        "original_application_budget_estimate_usd": len(ARM_NAMES)
        * bound["budget_estimate_usd"],
        "settings": settings.model_dump(mode="json"),
        "holm_family_size": len(sealed.REFERENCES),
        "untested_reference": "random_reward_qwen",
        "source": original.fingerprint(Path(__file__)),
        "original_methods": {
            str(p): original.fingerprint(p)
            for p in (
                Path(sealed.__file__),
                Path("lux_frontier/v2/evaluation.py"),
                Path("lux_frontier/v2/rl.py"),
                Path("research/v31/RESERVED_FINAL_PLAN.md"),
            )
        },
    }
    return frozen, seal, settings, tasks


def final_report(tasks, train, predictions):
    result = evaluate(
        tasks,
        phase="final",
        train_tasks=train,
        predictions=predictions,
        paired_reference=ARM_NAMES[0],
    )
    cells, labels = result["task_results"], sealed.clusters(tasks)
    comparisons = {}
    for ref in REFERENCE_NAMES:
        comparisons[ref] = {}
        for metric in METRICS:
            deltas = [
                cells[t["task_id"]][ARM_NAMES[-1]]["scores"][metric]
                - cells[t["task_id"]][ref]["scores"][metric]
                for t in tasks
            ]
            row = paired_interval(deltas, labels, seed=17)
            if metric == "final_pass":
                row["paired_sign_flip_p"] = sealed.signed_randomization(deltas, labels)
            comparisons[ref][metric] = row
    adjusted = 0.0
    order = sorted(
        REFERENCE_NAMES,
        key=lambda r: comparisons[r]["final_pass"]["paired_sign_flip_p"],
    )
    for i, ref in enumerate(order):
        row = comparisons[ref]["final_pass"]
        adjusted = max(
            adjusted, min(1.0, (len(sealed.REFERENCES) - i) * row["paired_sign_flip_p"])
        )
        row["holm_adjusted_p"] = adjusted
    by_lineage = {}
    for label in sorted(set(labels)):
        group = [
            t for t, lineage in zip(tasks, labels, strict=True) if lineage == label
        ]
        by_lineage[label] = {
            method: {
                metric: mean(
                    cells[t["task_id"]][method]["scores"][metric] for t in group
                )
                for metric in METRICS
            }
            for method in next(iter(cells.values()))
        }
    sensitivity = {}
    for method in next(iter(cells.values())):
        bounds = []
        for task in tasks:
            status = [
                task["outcomes"][str(r["starter_id"])]["simulations"]["final"][
                    "threshold_status"
                ]
                if r["nominal_pass"]
                else "below"
                for r in cells[task["task_id"]][method]["attempts"]
            ]
            bounds.append(
                (mean(s == "above" for s in status), mean(s != "below" for s in status))
            )
        sensitivity[method] = {
            "above_interval_fraction": mean(b[0] for b in bounds),
            "including_unresolved_fraction": mean(b[1] for b in bounds),
        }
    result.update(
        primary_contrasts=comparisons,
        per_lineage=by_lineage,
        simulated_threshold_sensitivity=sensitivity,
        holm_family_size=len(sealed.REFERENCES),
        untested_reference="random_reward_qwen",
    )
    return result


async def execute(out, frozen, seal, settings, tasks, ranker_path):
    # No training or upload is reachable through this entry point.
    client = original.tinker.RestClient()
    for path in (p for p in frozen["checkpoints"].values() if p):
        info = await client.get_weights_info_by_tinker_path(path)
        if info.base_model != MODEL or info.lora_rank != 16 or not info.is_lora:
            raise ValueError("selected native sampler is incompatible")
    predictions = {}
    for arm, checkpoint in frozen["checkpoints"].items():
        path = out / f"{arm}.json"
        if path.exists():
            row = load_envelope(path, "run")
        else:
            row = await inference(
                settings, tasks, path, checkpoint=checkpoint, evaluation_seal=seal
            )
        if (
            row["status"] != "completed"
            or row["model"] != MODEL
            or row["renderer"] != RENDERER
            or row["execution_backend"] != "tinker"
            or row["evaluation_seal_sha256"] != digest(seal)
            or row["checkpoint"] != checkpoint
            or Settings.model_validate(row["settings"]) != settings
            or Counter(x["task_id"] for x in row["responses"])
            != dict.fromkeys(seal["task_ids"], settings.eval_samples)
        ):
            raise ValueError(f"incomplete or mismatched sealed run for {arm}")
        predictions[arm] = row
    result = final_report(tasks, load_tasks(ranker_path, split="train"), predictions)
    result.update(seal_sha256=digest(seal), authorization=digest(frozen))
    original.freeze.write_once(out / "results.json", result, "evaluation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "execute"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--seal", type=Path, required=True)
    parser.add_argument("--train-manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--authorization")
    args = parser.parse_args()
    plan_path = args.output / "plan.json"
    if args.action == "execute" and (
        not args.authorization
        or not plan_path.is_file()
        or args.authorization != digest(load_envelope(plan_path, "plan"))
    ):
        parser.error(
            "execution needs the exact approved, previously prepared plan hash"
        )
    ranker = args.train_manifest or args.manifest
    frozen, seal, settings, tasks = prepare(args.manifest, args.seal, ranker)
    if args.action == "prepare":
        original.freeze.write_once(plan_path, frozen, "plan")
        print(
            f"{digest(frozen)}  uncached ${frozen['uncached_max_completion_usd']:.4f}"
        )
    else:
        if load_envelope(plan_path, "plan") != frozen:
            raise ValueError("sealed final plan changed after approval")
        with (args.output / "run.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            result = args.output / "results.json"
            if result.exists():
                if load_envelope(result, "evaluation")["authorization"] != digest(
                    frozen
                ):
                    raise ValueError(
                        "existing final report belongs to a different plan"
                    )
                return
            asyncio.run(execute(args.output, frozen, seal, settings, tasks, ranker))


if __name__ == "__main__":
    main()
