"""Audit independent synthetic parent prescriptions without opening a reserved set."""

from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import mean

from lux_frontier.v2.benchmark import validate_splits, write_envelope
from lux_frontier.v2.grading import digest, load_envelope
from lux_frontier.v2.optics import Lens
from lux_frontier.v2.validation import validate_prescription
from research.v26.expand import prescription
from research.v31.optics import ROOT, parents


def archived_development():
    legacy_root = Path("outputs/v23/pilot")
    manifest = load_envelope(legacy_root / "manifest.json", "manifest")
    legacy = [
        load_envelope(legacy_root / "tasks" / (r["id"] + ".json"), "task")
        for r in manifest["task_index"]
        if r["split"] == "development"
    ]
    supplement = load_envelope(Path("outputs/v30/evidence.json"), "evidence")["panel"]
    return legacy, [p["task"] for p in supplement if "task" in p]


def geometry(design):
    scale = design["sensor_z_mm"]
    bends = [
        abs(a / b)
        for a, b in zip(design["radii_mm"][::2], design["radii_mm"][1::2], strict=True)
    ]
    return tuple(
        round(v, 8)
        for v in (
            *[scale / r for r in design["radii_mm"]],
            *[v / scale for v in design["spacings_mm"]],
            *bends,
        )
    )


def near(a, b):
    if a["stop_surface"] != b["stop_surface"] or len(a["glasses"]) != len(b["glasses"]):
        return False
    return (
        max(abs(x - y) for x, y in zip(geometry(a), geometry(b), strict=True)) < 0.025
    )


def anchor(parent):
    signs = parent["signs"]
    form = parent["id"], tuple(parent["glasses"]), parent["powers"], parent["stop"]
    gaps = [0.10 + 0.12 * parent["split_gap"]] * (len(signs) - 1)
    design = prescription(
        form,
        28.0,
        4.0,
        4.2,
        parent["powers"],
        parent["bends"],
        [1.8] * len(signs),
        gaps,
    )
    return Lens.model_validate(
        dict(design.model_dump(), ancestry=f"lux-v31:{parent['id']}")
    )


def audit():
    legacy, supplement = archived_development()
    original = {
        c["identity"]: c["prescription"]
        for tasks in (legacy, supplement)
        for t in tasks
        for c in t["candidates"]
    }
    rows = []
    for parent in parents():
        row = dict(parent)
        try:
            design = anchor(parent)
            row["validation"] = validate_prescription(design, 128)
            row["design"] = design.model_dump(mode="json")
            row["development_near_matches"] = [
                k for k, v in original.items() if near(row["design"], v)
            ]
        except ValueError as exc:
            row["error"] = str(exc)
        rows.append(row)
    valid = [r for r in rows if "validation" in r]
    close_pairs = [
        [a["id"], b["id"]]
        for a, b in combinations(valid, 2)
        if near(a["design"], b["design"])
    ]
    rejected = {
        r["id"] for r in rows if "validation" not in r or r["development_near_matches"]
    }
    # A cross-cohort match remains with its first declared structural parent.
    for _, latter in close_pairs:
        rejected.add(latter)
    for row in rows:
        row["eligible"] = row["id"] not in rejected
    counts = Counter(r["cohort"] for r in rows if r["eligible"])
    coarse = {
        cohort: len(
            {
                (r["signs"], r["stop"])
                for r in rows
                if r["cohort"] == cohort and r["eligible"]
            }
        )
        for cohort in counts
    }
    summary = {
        "attempted": len(rows),
        "eligible": dict(counts),
        "coarse_power_stop_groups": coarse,
        "anchor_error_max_mm": max(
            r["validation"]["absolute_efl_error_mm"] for r in valid
        ),
        "anchor_error_mean_mm": mean(
            r["validation"]["absolute_efl_error_mm"] for r in valid
        ),
        "legacy_digests": [digest(t) for t in legacy],
        "supplement_digests": [digest(t) for t in supplement],
        "close_pairs": close_pairs,
        "parents": rows,
    }
    ROOT.mkdir(parents=True, exist_ok=True)
    write_envelope(ROOT / "lineages.json", summary, "audit")
    print(
        {
            k: v
            for k, v in summary.items()
            if k
            not in (
                "parents",
                "legacy_digests",
                "supplement_digests",
            )
        },
        flush=True,
    )


def check_membership(train, calibration, confirmation):
    audit_data = load_envelope(ROOT / "lineages.json", "audit")
    eligible = {
        f"lux-v31:{r['id']}": r["cohort"]
        for r in audit_data["parents"]
        if r["eligible"]
    }
    legacy, supplement = archived_development()
    if audit_data["legacy_digests"] != list(map(digest, legacy)):
        raise ValueError("legacy optical tasks changed during V3.1")
    if audit_data["supplement_digests"] != list(map(digest, supplement)):
        raise ValueError("archived clearance optical tasks changed during V3.1")
    combined = []
    for name, tasks in (
        ("train", train),
        ("calibration", calibration),
        ("confirmation", confirmation),
        ("legacy", legacy),
        ("clearance", supplement),
    ):
        if name in ("train", "calibration", "confirmation"):
            for task in tasks:
                for c in task["candidates"]:
                    parent = c["prescription"]["ancestry"]
                    if parent.startswith("lux-v31:") and eligible.get(parent) != name:
                        raise ValueError(
                            f"ineligible parent or split: {parent} in {name}"
                        )
        combined.extend(dict(t, split=name) for t in tasks)
    validate_splits(combined)


if __name__ == "__main__":
    audit()
