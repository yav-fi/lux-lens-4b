"""Audit and summarize the closed V3.1 study from development receipts only."""

import json
import math
import platform
from copy import deepcopy
from itertools import permutations
from pathlib import Path
from statistics import mean, stdev

import torch
from safetensors import safe_open

from lux_frontier.v2.grading import digest, grade, load_envelope, submit
from research.v31 import evaluation as ev
from research.v31 import experiment as original
from research.v31.recovery import export as portable
from research.v31.recovery import resume as recovery
from research.v31.report_recovery.finalize import confirmation_report

ROOT = original.ROOT
DEST = ROOT / "release"

# Keep the sealed plan usable with the exact reporting-only revisions.
SOURCE_REVISIONS = {
    "research/v31/PROTOCOL.md": (
        "862dc04e0c6b729f2483afd1dd45c59bcb18a740b4e3a262d84f00dcdae6b2d2",
        "a940eedc46d3f072f1e433f5e319723f7e451914fe500d525ba911d53be26f1b",
    ),
    "research/v31/evaluation.py": (
        "099fc807a7cd83ec0877305c63cafc3b796e8cdefd1ca338b69f0c7b39f49011",
        "7b47ab91367a3c2846543f65a57b0a0b60806d3691bbc29a6089413f2925d7b3",
    ),
}


def near(a, b):
    return math.isclose(a, b, rel_tol=0, abs_tol=1e-12)


def historical_root(plan):
    path = next(k for k in plan["sources"] if k.endswith("/research/v31/experiment.py"))
    return Path(path).parents[2]


def relative_source(name, root):
    path = Path(name)
    return path.relative_to(root) if path.is_absolute() else path


def rebuilt_bundle():
    frozen = load_envelope(original.FREEZE, "plan")
    built, *other = original.prepare()
    for candidate, root in ((frozen, historical_root(frozen)), (built, Path.cwd())):
        mapping = {
            str(relative_source(k, root)): v for k, v in candidate["sources"].items()
        }
        if candidate is frozen:
            expected = {**candidate, "sources": mapping}
        else:
            for path, (sealed_sha, revised_sha) in SOURCE_REVISIONS.items():
                if (
                    expected["sources"].get(path) == sealed_sha
                    and mapping.get(path) == revised_sha
                ):
                    mapping[path] = sealed_sha
            if {**candidate, "sources": mapping} != expected:
                raise ValueError("frozen sources or rendered experiment differ")
    return (frozen, *other)


def pooled(rows):
    summary = {}
    for arm in ev.ARMS:
        records = [r for r in rows if r["arm"] == arm]
        samples = [v for r in records for v in r["responses"]]
        valid = [v for v in samples if v["starter_id"] is not None]
        feasible = [v for v in samples if v["nominal_pass"]]
        value = math.fsum(v["yield_fraction"] for v in samples)
        summary[arm] = {
            "responses": len(samples),
            "valid": len(valid),
            "feasible": len(feasible),
            "validity": len(valid) / len(samples),
            "nominal": len(feasible) / len(samples),
            "feasible_given_valid": len(feasible) / len(valid),
            "yield_given_feasible": value / len(feasible),
            "yield": value / len(samples),
            "forced_yield": mean(r["forced_yield"] for r in records),
            "forced_conditional": mean(r["forced_conditional"] for r in records),
        }
    return summary


def components(a, b):
    features = ("validity", "feasible_given_valid", "yield_given_feasible")
    change = dict.fromkeys(features, 0.0)
    for order in permutations(features):
        state = {field: b[field] for field in features}
        for field in order:
            old = math.prod(state.values())
            state[field] = a[field]
            change[field] += 100 * (math.prod(state.values()) - old) / 6
    if not near(sum(change.values()), 100 * (a["yield"] - b["yield"])):
        raise ValueError("yield decomposition does not sum to the total change")
    return change


def training_dynamics(roster):
    tasks = {r["task"]["task_id"]: r["task"] for r in roster["train"]}
    output = {}
    for arm in recovery.ARMS:
        output[arm] = {}
        for start, end in ((1, 32), (33, 48), (49, 64)):
            current = {
                name: []
                for name in (
                    "policy_yield",
                    "policy_feasible",
                    "sampled_yield",
                    "sampled_feasible",
                    "max_action_probability",
                    "allowed_digit_mass",
                    "manufacturing_gradient_l1",
                    "syntax_weight",
                )
            }
            qualified = []
            for step in range(start, end + 1):
                rec = json.loads(
                    (original.REMOTE / arm / f"update-{step:03d}.json").read_text()
                )
                current["syntax_weight"].append(rec["metrics"]["v31_syntax_weight"])
                for group in rec["groups"]:
                    outcomes = [
                        grade(tasks[group["task"]], submit(i), phase="training")
                        for i in group["action_ids"]
                    ]
                    policy = group["policy"]
                    current["policy_yield"].append(
                        math.fsum(
                            p * y.yield_fraction
                            for p, y in zip(policy, outcomes, strict=True)
                        )
                    )
                    current["policy_feasible"].append(
                        math.fsum(
                            p * y.nominal_pass
                            for p, y in zip(policy, outcomes, strict=True)
                        )
                    )
                    current["sampled_yield"].append(
                        mean(outcomes[i].yield_fraction for i in group["actions"])
                    )
                    current["sampled_feasible"].append(
                        mean(outcomes[i].nominal_pass for i in group["actions"])
                    )
                    current["max_action_probability"].append(max(policy))
                    current["allowed_digit_mass"].append(group["allowed_digit_mass"])
                    current["manufacturing_gradient_l1"].append(
                        group["manufacturing_logit_gradient_l1"]
                    )
                    qualified.append(group["qualified"])
            output[arm][f"{start}-{end}"] = {k: mean(v) for k, v in current.items()} | {
                "groups": len(qualified),
                "reward_bearing_groups": sum(qualified),
                "gradient_nonzero_groups": sum(
                    v > 0 for v in current["manufacturing_gradient_l1"]
                ),
            }
    return output


def audit_export(arm, step, item, receipt):
    root = portable.export_root(arm, step)
    portable.checked_external(root, arm, step)
    if (
        not (root / "portable" / "receipt.json").is_file()
        or portable.portable_adapter(root, item) != receipt
    ):
        raise ValueError(f"{arm} adapter receipt differs from the closed run")
    _, raw = portable.raw_adapter(root)
    targets = portable.layout()[0]
    with safe_open(
        root / "portable" / portable.WEIGHTS, framework="pt", device="cpu"
    ) as state:
        keys = {portable.key(name, side) for name in targets for side in "AB"}
        if set(state.keys()) != keys:
            raise ValueError("portable adapter has missing or extra tensors")
        for name in targets:
            if name.endswith("." + portable.FUSED):
                names = [name.removesuffix(portable.FUSED) + s for s in portable.SPLIT]
                a = torch.cat([raw[portable.key(n, "A")] for n in names])
                b = torch.block_diag(*(raw[portable.key(n, "B")] for n in names))
            else:
                source = "model.unembed_tokens" if name == "lm_head" else name
                a, b = [raw[portable.key(source, side)] for side in "AB"]
            if not torch.equal(
                a, state.get_tensor(portable.key(name, "A"))
            ) or not torch.equal(b, state.get_tensor(portable.key(name, "B"))):
                raise ValueError(
                    f"{arm} portable tensor differs from the exact raw export conversion"
                )
    return {
        "modules": len(targets),
        "portable_tensors": len(keys),
        "raw_tensors": len(raw),
        "receipt": receipt,
    }


def main():
    bundle = rebuilt_bundle()
    plan, roster, *_ = bundle
    selection, items, counts, closed = recovery.audit(bundle)
    results = load_envelope(original.REMOTE / "results.json", "report")
    report_audit = load_envelope(original.REMOTE / "report-recovery.json", "recovery")
    export_audit = load_envelope(recovery.SEAL, "recovery")
    if (
        results["plan"] != plan
        or results["selection"] != selection
        or report_audit["result"] != digest(results)
        or report_audit["freeze"] != digest(plan)
        or report_audit["selection"] != digest(selection)
        or report_audit["export_recovery"] != digest(export_audit)
        or export_audit["completed_receipts"]
        != digest({str(p): original.fingerprint(p) for p in closed})
        or any(
            original.fingerprint(relative_source(p, historical_root(plan))) != sha
            for receipt in (report_audit, export_audit)
            for p, sha in receipt["sources"].items()
        )
        or original.fingerprint(original.REMOTE / "reservations.jsonl")
        != report_audit["reservation_ledger_sha256"]
    ):
        raise ValueError(
            "the completed experiment does not match the sealed provenance"
        )
    for name, records, checkpoints, contract, samples, forced in recovery.pending(
        bundle, selection
    ):
        rows, files, _ = recovery.evaluation_receipts(
            name,
            records,
            checkpoints,
            contract,
            samples=samples,
            forced=forced,
            strict=True,
        )
        files_sha = digest({str(p): original.fingerprint(p) for p in files})
        if (
            files_sha != report_audit["evaluation"][name]
            or len(rows) != report_audit["evaluation_counts"][name]
        ):
            raise ValueError(f"{name} receipts differ from the final report")
        counts[name] = len(rows)
        if name == "confirmation":
            confirm = rows
        else:
            legacy_rows = rows + bundle[6]
    legacy = ev.legacy_report(legacy_rows)
    fresh_tasks = {r["task"]["task_id"]: deepcopy(r["task"]) for r in bundle[4]}
    legacy_evidence = load_envelope(Path("outputs/v30/evidence.json"), "evidence")
    for key, task in fresh_tasks.items():
        for action, bits in legacy_evidence["development_draws"][key]["passes"].items():
            task["outcomes"][action]["simulations"]["development"] = {
                "passed": sum(bits),
                "tested": len(bits),
            }
    fresh = ev.legacy_report(
        [ev.score_row(r, fresh_tasks[r["task"]]) for r in legacy_rows]
    )
    if (legacy, fresh) != (results["legacy"], results["legacy_fresh"]):
        raise ValueError("legacy scoring failed to reproduce on both draw streams")
    registered = confirmation_report(confirm, bundle[8])
    sealed = results["confirmation"]
    # The sealed report digest is checked above. Compare the current reporting
    # fields and require an exact match for all other confirmation data.
    sealed_targets = {k: sealed["targets"].get(k) for k in registered["targets"]}
    if registered != {**sealed, "targets": sealed_targets}:
        raise ValueError("registered confirmation report failed to reproduce")
    main_scores = pooled(confirm)
    for arm in ev.ARMS:
        if any(
            not near(main_scores[arm][m], registered["scores"][arm][m])
            for m in ("yield", "nominal", "validity", "forced_conditional")
        ):
            raise ValueError(
                "pooled receipt calculation and registered lineage weighting disagree"
            )
    y = main_scores["yield"]
    strata = {}
    for name in sorted({r["stratum"] for r in confirm}):
        group = [r for r in confirm if r["stratum"] == name]
        strata[name] = {
            "all": pooled(group),
            "challenge": pooled([r for r in group if not r["representative"]]),
        }
    parent_pp = [x["pp"] for x in registered["tests"]["primary"]["lineages"].values()]
    readout = {
        "selection": selection,
        "scores": main_scores,
        "strata": strata,
        "representative": pooled([r for r in confirm if r["representative"]]),
        "contrasts": {
            arm: {
                "difference_pp": 100 * (y["yield"] - main_scores[arm]["yield"]),
                "relative_percent": 100 * (y["yield"] / main_scores[arm]["yield"] - 1),
                "components_pp": components(y, main_scores[arm]),
            }
            for arm in ("nominal", "untouched")
        },
        "lineage_dispersion": {
            "min": min(parent_pp),
            "max": max(parent_pp),
            "sd_pp": stdev(parent_pp),
            "positive": sum(x > 0 for x in parent_pp),
            "negative": sum(x < 0 for x in parent_pp),
            "zero": sum(x == 0 for x in parent_pp),
        },
        "registered": registered,
        "legacy": results["legacy"],
        "legacy_fresh": results["legacy_fresh"],
        "training": training_dynamics(roster),
        "training_diagnostics": roster["diagnostics"],
        "clearance": {
            "previous_reference": original.freeze.CLEARANCE_FLOOR + 0.03,
            "floor": original.freeze.CLEARANCE_FLOOR,
        },
        "receipt_counts": counts,
        "training_updates_checked": sum(p.name.startswith("update-") for p in closed),
        "artifacts": {
            arm: audit_export(arm, selection["step"], item, results["exports"][arm])
            for arm, item in items.items()
        },
        "hashes": {
            "freeze": digest(plan),
            "selection": digest(selection),
            "report": digest(results),
            "export_recovery": digest(export_audit),
            "report_recovery": digest(report_audit),
        },
        "python": platform.python_version(),
    }
    DEST.mkdir(exist_ok=True)
    output = DEST / "scientific-evidence.json"
    historical = {**readout, "registered": sealed}
    if output.exists() and digest(load_envelope(output, "evidence")) == digest(
        historical
    ):
        readout = historical
    original.freeze.write_once(output, readout, "evidence")
    print(
        json.dumps(
            {
                "sha256": digest(readout),
                "receipt_counts": counts,
                "verified_adapters": list(items),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
