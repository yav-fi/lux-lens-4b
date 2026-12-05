"""Finalize V3.1 from complete, checksummed local evaluation receipts."""

import fcntl
import json
from pathlib import Path

from lux_frontier.v2.grading import digest, load_envelope
from lux_frontier.v2.optics import Requirements
from research.v31 import evaluation as ev
from research.v31 import experiment as original
from research.v31.recovery import export as portable
from research.v31.recovery import resume as recovery


def confirmation_report(rows, records):
    # Grading and statistical rows stay in their frozen serialized form. The
    # engineering helper needs a typed brief for the original physics heuristic.
    engineering_records = [
        {
            **record,
            "task": {
                **record["task"],
                "brief": Requirements.model_validate(record["task"]["brief"]),
            },
        }
        for record in records
    ]
    return ev.independent_report(rows, engineering_records)


def finalized(bundle):
    plan, _, _, _, legacy, _, baseline, _, confirmation = bundle
    selection, items, counts, closed = recovery.audit(bundle)
    seal = load_envelope(recovery.SEAL, "recovery")
    if (
        seal["freeze"] != digest(plan)
        or seal["selection"] != digest(selection)
        or seal["step"] != selection["step"]
        or seal["items"] != items
        or seal["completed_receipts"]
        != digest({str(p): original.fingerprint(p) for p in closed})
        or seal["evaluation_rows"] != counts
        or seal["base_config"] != portable.base_config_sha()
        or any(
            original.fingerprint(Path(path)) != sha
            for path, sha in seal["sources"].items()
        )
    ):
        raise ValueError("the original export-recovery seal no longer matches")

    exports = {}
    for arm, item in items.items():
        root = portable.export_root(arm, selection["step"])
        if not (root / "portable" / "receipt.json").is_file():
            raise ValueError(f"{arm} portable export is incomplete")
        portable.checked_external(root, arm, selection["step"])
        exports[arm] = portable.portable_adapter(root, item)
    if exports["nominal"] != seal["nominal_adapter"]:
        raise ValueError("the nominal export differs from the recovery seal")

    cohorts = {}
    evaluation_files = {}
    for name, records, checkpoints, contract, samples, forced in recovery.pending(
        bundle, selection
    ):
        rows, paths, _ = recovery.evaluation_receipts(
            name,
            records,
            checkpoints,
            contract,
            samples=samples,
            forced=forced,
            strict=True,
        )
        cohorts[name] = rows
        evaluation_files[name] = {str(p): original.fingerprint(p) for p in paths}

    legacy_rows = cohorts["legacy"] + baseline
    archived = ev.legacy_report(legacy_rows)
    evidence_path = Path("outputs/v30/evidence.json")
    evidence = load_envelope(evidence_path, "evidence")
    tasks = {r["task"]["task_id"]: r["task"] for r in legacy}
    for key, task in tasks.items():
        for candidate, bits in evidence["development_draws"][key]["passes"].items():
            task["outcomes"][candidate]["simulations"]["development"] = {
                "passed": sum(bits),
                "tested": len(bits),
            }
    fresh = ev.legacy_report([ev.score_row(r, tasks[r["task"]]) for r in legacy_rows])
    ledger = original.REMOTE / "reservations.jsonl"
    budget = original.Budget(ledger)
    report = {
        "plan": plan,
        "selection": selection,
        "exports": exports,
        "legacy": archived,
        "legacy_fresh": fresh,
        "confirmation": confirmation_report(cohorts["confirmation"], confirmation),
        "reserved_token_usd": budget.reserved,
    }
    audit = {
        "freeze": digest(plan),
        "export_recovery": digest(seal),
        "selection": digest(selection),
        "evaluation": {name: digest(files) for name, files in evaluation_files.items()},
        "evaluation_counts": {name: len(rows) for name, rows in cohorts.items()},
        "legacy_evidence_sha256": original.fingerprint(evidence_path),
        "reservation_ledger_sha256": original.fingerprint(ledger),
        "result": digest(report),
        "sources": {
            str(path): original.fingerprint(path)
            for path in (Path(__file__), Path("research/v31/REPORT_RECOVERY.md"))
        },
    }
    return report, audit


def main():
    with (original.REMOTE / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        report, audit = finalized(original.prepare())
        original.freeze.write_once(
            original.REMOTE / "report-recovery.json", audit, "recovery"
        )
        original.freeze.write_once(original.REMOTE / "results.json", report, "report")
    print(
        json.dumps(
            {
                "verified_rows": audit["evaluation_counts"],
                "report_sha256": audit["result"],
                "targets": report["confirmation"]["targets"],
                "reserved_token_usd": report["reserved_token_usd"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
