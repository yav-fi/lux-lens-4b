"""Check Linux optical replay parity and import a disjoint training shard."""

import argparse
import tarfile
from math import isclose
from pathlib import Path

from lux_frontier.v2.benchmark import load_replay_details
from lux_frontier.v2.grading import digest, load_envelope
from research.v31 import calibrated
from research.v31.freeze import ROOT, write_once

AMENDED = ROOT / "amended"
REFERENCE = AMENDED / "train" / "proposals" / "80049.json"


def proposal(root, index):
    return load_envelope(root / "train" / "proposals" / f"{index:05d}.json", "proposal")


def replay(root, task):
    if any(c["identity"] != digest(c["prescription"]) for c in task["candidates"]):
        raise ValueError(f"invalid prescription identity for {task['task_id']}")
    return load_replay_details(root / "train" / "manifest.json", task)


def discrete_profile(root, profile):
    task = profile["task"]
    replay_bits = {
        action: {
            phase: [(row["stream"], row["passed"]) for row in builds]
            for phase, builds in data["builds"].items()
        }
        for action, data in replay(root, task).items()
    }
    return {
        "fields": {key: value for key, value in profile.items() if key != "task"},
        "tolerance_profile": task["profile"],
        "candidate_ids": [c["id"] for c in task["candidates"]],
        "nominal": {i: o["nominal_pass"] for i, o in task["outcomes"].items()},
        "replay": replay_bits,
    }


def close(left, right):
    if isinstance(left, float):
        return isinstance(right, (float, int)) and isclose(
            left, right, rel_tol=1e-8, abs_tol=1e-8
        )
    if isinstance(left, dict):
        return (
            isinstance(right, dict)
            and left.keys() == right.keys()
            and all(close(value, right[key]) for key, value in left.items())
        )
    if isinstance(left, list):
        return (
            isinstance(right, list)
            and len(left) == len(right)
            and all(close(a, b) for a, b in zip(left, right, strict=True))
        )
    return left == right


def parity(local, remote):
    for index in range(80_040, 80_050):
        lhs, rhs = proposal(local, index), proposal(remote, index)
        fields = ("index", "parent", "route", "source", "rejection", "focus_scout")
        if any(lhs.get(key) != rhs.get(key) for key in fields):
            raise ValueError(f"source, roster or scout mismatch for {index}")
        left_profiles, right_profiles = lhs.get("profiles", []), rhs.get("profiles", [])
        if len(left_profiles) != len(right_profiles):
            raise ValueError(f"profile count mismatch for {index}")
        for left, right in zip(left_profiles, right_profiles, strict=True):
            if discrete_profile(local, left) != discrete_profile(remote, right):
                raise ValueError(f"qualification or replay parity failed for {index}")
            if not close(left["task"]["brief"], right["task"]["brief"]) or not all(
                close(lhs["prescription"], rhs["prescription"])
                for lhs, rhs in zip(
                    left["task"]["candidates"], right["task"]["candidates"], strict=True
                )
            ):
                raise ValueError(
                    f"nominal brief or starter prescription mismatch for {index}"
                )
            left_outcomes = left["task"]["outcomes"]
            right_outcomes = right["task"]["outcomes"]
            if left_outcomes.keys() != right_outcomes.keys() or not all(
                close(
                    outcome["refined_prescription"],
                    right_outcomes[action]["refined_prescription"],
                )
                for action, outcome in left_outcomes.items()
            ):
                raise ValueError(f"refined prescription mismatch for {index}")
    print(
        "Optical parity passed for 10 proposals, including verified reward and reversal cases."
    )


def pack(indices, destination):
    paths = set()
    for start in map(int, indices.read_text().split()):
        index = 80_000 + start
        row = proposal(AMENDED, index)
        paths.update(
            (f"train/proposals/{index:05d}.json", f"train-{start:05d}-00001.json")
        )
        for profile in row.get("profiles", []):
            task = profile["task"]
            replay(AMENDED, task)
            paths.add(f"train/replay-data/{task['task_id']}.json")
    if not paths:
        raise ValueError("empty training batch")
    with tarfile.open(destination, "w:gz", compresslevel=6) as bundle:
        for name in sorted(paths):
            bundle.add(AMENDED / name, arcname=name, recursive=False)


def merge(remote, start, count, *, apply):
    expected_source = load_envelope(REFERENCE, "proposal")["source"]
    parents = [
        p
        for p in load_envelope(ROOT / "lineages.json", "audit")["parents"]
        if p["eligible"]
    ]
    rows, replays, receipts = [], [], []
    for path in sorted((remote / "train" / "proposals").glob("*.json")):
        index = int(path.stem)
        if not 80_000 + start <= index < 80_000 + start + count:
            raise ValueError(f"unallocated proposal {index}")
        row = proposal(remote, index)
        parent, route, representative = calibrated.choose("train", index, parents)
        expected = index, parent["id"], route, representative, expected_source
        if (
            tuple(
                row[k] for k in ("index", "parent", "route", "representative", "source")
            )
            != expected
        ):
            raise ValueError(f"wrong source or assignment for {index}")
        for profile in row.get("profiles", []):
            task = profile["task"]
            name = task["task_id"] + ".json"
            if Path(name).name != name or task["split"] != "train":
                raise ValueError(f"invalid replay path for {index}")
            replays.append((name, replay(remote, task)))
        rows.append((path.name, row))
        name = f"train-{index - 80_000:05d}-00001.json"
        receipt = remote / name
        if receipt.exists():
            summary = load_envelope(receipt, "summary")
            if summary["attempts"] != 1 or set(summary["by_route"]) != {route}:
                raise ValueError(f"invalid receipt for {index}")
            receipts.append((name, summary))
    if not rows:
        raise ValueError("empty training shard")
    artifacts = [
        (AMENDED / "train" / directory / name, value, key)
        for directory, items, key in (
            ("proposals", rows, "proposal"),
            ("replay-data", replays, "details"),
        )
        for name, value in items
    ] + [(AMENDED / name, value, "summary") for name, value in receipts]
    for path, value, key in artifacts:
        if path.exists() and load_envelope(path, key) != value:
            raise ValueError(f"artifact would overwrite existing data: {path}")
    if apply:
        for path, value, key in artifacts:
            write_once(path, value, key)
    print(
        f"{len(rows)} proposals, {len(replays)} replays and {len(receipts)} receipts {'imported' if apply else 'validated'}."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    compare = commands.add_parser("parity")
    compare.add_argument("remote", type=Path)
    compare.add_argument("--local", type=Path, default=AMENDED)
    exporter = commands.add_parser("pack")
    exporter.add_argument("indices", type=Path)
    exporter.add_argument("destination", type=Path)
    importer = commands.add_parser("merge")
    importer.add_argument("remote", type=Path)
    importer.add_argument("--start", type=int, required=True)
    importer.add_argument("--count", type=int, required=True)
    importer.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    if args.action == "parity":
        parity(args.local, args.remote)
    elif args.action == "pack":
        pack(args.indices, args.destination)
    else:
        merge(args.remote, args.start, args.count, apply=args.apply)


if __name__ == "__main__":
    main()
