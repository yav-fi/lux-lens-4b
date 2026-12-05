"""Generate mixed training pools and stop confirmation work at the parent level."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

from lux_frontier.optical_engine import InvalidBuild
from lux_frontier.v2.benchmark import Protocol, prepare_group, provenance
from lux_frontier.v2.grading import digest, load_envelope
from lux_frontier.v2.optics import Lens
from research.v31 import calibrated, expansion, focus_probe, optics
from research.v31.freeze import route_qualified, strict_profile_reversal, write_once

ROOT = optics.ROOT / "amended"
SEED = optics.SEED + 12


def training_trial(index, parents, source, *, focus_only=False):
    started = perf_counter()
    parent, route, _ = calibrated.choose("train", index, parents)
    if focus_only:
        route = "focus"
    row = {
        "index": index,
        "parent": parent["id"],
        "route": route,
        "representative": False,
        "source": source,
    }
    try:
        if route == "focus" and (index // 5) % 2:
            starters, profiles, scenario, overrides = focus_probe.factory(
                parent, index, route, False
            )
        else:
            starters, profiles, scenario, overrides = expansion.factory(
                parent,
                index,
                route,
                False,
                guard_spacer=True,
            )
        # Generate a controlled nominal miss on two out of three pools.
        # Keep the reference and both sides of the manufacturing contrast.
        if (index // 5) % 3 != 2:
            slot = (index // 5) % 4
            design = starters[slot]
            starters[slot] = Lens.model_validate(
                dict(
                    design.model_dump(),
                    stop_diameter_mm=0.74 * design.stop_diameter_mm,
                )
            )
        protocol = Protocol(
            seed=SEED, pupil_samples=128, borderline_mtf=0.01, scoring_builds=2
        )
        context = (
            "train",
            0,
            index,
            scenario,
            profiles,
            protocol,
            ROOT / "train",
            source,
            False,
            {"prescription": starters[-1].model_dump(mode="json")},
        )
        tasks, rejects = prepare_group(
            context, candidates=starters, brief_overrides=overrides
        )
        if rejects or not all(optics.fits_stable(t) for t in tasks):
            raise ValueError("invalid fit or unstable nominal grid")
        row["profiles"] = [
            {"task": t, "screen": "no replicated direction"} for t in tasks
        ]
        if route == "focus":
            # Scout the actual 25-trial incumbents. The original construction,
            # replication and qualification tests still run on their own draws.
            stream, builds = optics.simulated(tasks[0], "v31-amended-focus-scout", 8)
            bits = {i: [b["passed"] for b in draws] for i, draws in builds.items()}
            row["focus_scout"] = {"stream": stream, "passes": bits}
            if len(bits) < 2:
                return row | {"seconds": perf_counter() - started}
            low = min(bits, key=lambda i: (sum(bits[i]), i))
            high = max(bits, key=lambda i: (sum(bits[i]), -i))
            if sum(bits[high]) - sum(bits[low]) < 2:
                return row | {"seconds": perf_counter() - started}
            check = optics.mechanism_audit(tasks[0], stream, builds, low, high)
            row["focus_scout"]["ablation"] = check
            if check["rescues"]["focus"]["optical"] < 2:
                return row | {"seconds": perf_counter() - started}
        if calibrated.can_replicate(tasks, route, "construction"):
            protocol = protocol.model_copy(update={"scoring_builds": 16})
            tasks, rejects = prepare_group(
                (*context[:5], protocol, *context[6:]),
                candidates=starters,
                brief_overrides=overrides,
            )
            if rejects:
                raise ValueError("nominal fit changed during replication")
            row["profiles"] = optics.assess(tasks, route, "training", False)
    except (InvalidBuild, ValueError, FloatingPointError) as exc:
        row["rejection"] = [str(exc)]
    row["seconds"] = perf_counter() - started
    return row


def confirmation_parent(block, parents, source):
    directory = ROOT / "confirmation" / "proposals"
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    representative = challenges = 0
    for index in range(8 * block, 8 * block + 8):
        is_representative = index % 8 < 3
        if representative >= 2 and is_representative:
            continue
        if not is_representative and representative < 2:
            break
        if not is_representative and challenges >= 2:
            break
        path = directory / f"{index:05d}.json"
        if path.exists():
            row = load_envelope(path, "proposal")
            if row["source"] != source:
                raise ValueError(f"recipe changed since {path}")
        else:
            row = calibrated.run(
                "confirmation",
                index,
                ROOT / "confirmation",
                parents,
                source,
                confirmation_factory,
            )
            write_once(path, row, "proposal")
        rows.append(row)
        profiles = row.get("profiles", [])
        if is_representative:
            representative += bool(profiles)
        elif row["route"] == "reversal":
            challenges += 2 * strict_profile_reversal(profiles)
        elif profiles:
            challenges += route_qualified(profiles[0], row["route"])
    return rows


def confirmation_factory(parent, index, route, representative):
    return expansion.factory(parent, index, route, representative, guard_spacer=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "focus", "confirmation"))
    parser.add_argument(
        "--start",
        type=int,
        required=True,
        help="training index or confirmation parent block",
    )
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if not (args.start >= 0 and args.count >= 1 and args.workers >= 1):
        parser.error("invalid range or worker count")
    audit = load_envelope(optics.ROOT / "lineages.json", "audit")
    parents = [p for p in audit["parents"] if p["eligible"]]
    if (
        args.stage == "confirmation"
        and not 20
        <= args.start
        < args.start + args.count
        <= sum(p["cohort"] == "confirmation" for p in parents)
    ):
        parser.error("new confirmation blocks start at 20 after the existing 160 slots")
    source = digest(
        [
            provenance()["source_hashes"],
            digest(audit),
            Path(__file__).read_text(),
            *(
                p.read_text()
                for p in sorted(Path(__file__).parent.glob("*.py"))
                if p.stem
                in {
                    "optics",
                    "expansion",
                    "shape_probe",
                    "focus_probe",
                    "margins",
                    "calibrated",
                    "targeted",
                }
            ),
        ]
    )
    receipt = ROOT / f"{args.stage}-{args.start:05d}-{args.count:05d}.json"
    if receipt.exists():
        print(load_envelope(receipt, "summary"))
        return
    started = perf_counter()
    directory = ROOT / "train" / "proposals"
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = {}
        for i in range(args.start, args.start + args.count):
            if args.stage == "confirmation":
                jobs[pool.submit(confirmation_parent, i, parents, source)] = None
            else:
                index = 80_000 + i if args.stage == "train" else 90_002 + 5 * i
                path = directory / f"{index:05d}.json"
                if path.exists():
                    existing = load_envelope(path, "proposal")
                    if existing["source"] != source:
                        raise ValueError(f"recipe changed since {path}")
                    rows.append(existing)
                else:
                    jobs[
                        pool.submit(
                            training_trial,
                            index,
                            parents,
                            source,
                            focus_only=args.stage == "focus",
                        )
                    ] = path
        for completed, job in enumerate(as_completed(jobs), 1):
            path = jobs[job]
            result = job.result()
            if path is None:
                rows.extend(result)
            else:
                write_once(path, result, "proposal")
                rows.append(result)
            print(
                f"{args.stage} {completed}/{len(jobs)} tasks, {len(rows)} simulated pools",
                flush=True,
            )
    summary = optics.summarize(rows, perf_counter() - started)
    summary["strict_crossings"] = sum(
        strict_profile_reversal(r.get("profiles", [])) for r in rows
    )
    summary["skipped_confirmation_slots"] = (
        8 * args.count - len(rows) if args.stage == "confirmation" else 0
    )
    write_once(receipt, summary, "summary")
    print(summary)


if __name__ == "__main__":
    main()
