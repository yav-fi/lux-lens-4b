"""Model-blind follow-up for saturated optical mechanisms.

The original 100 attempts remain unchanged in optics.py. This recipe puts
nominally feasible actions near measured EFL, pupil, or MTF margins before
refinement and uses two explicit simulated shop profiles for profile crossings.
"""

import argparse
import math
import os
import random
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import combinations
from pathlib import Path
from statistics import median
from time import perf_counter

from lux_frontier.optical_engine import InvalidBuild
from lux_frontier.v2.benchmark import Protocol, prepare_group, provenance, requirements
from lux_frontier.v2.grading import digest, load_envelope
from lux_frontier.v2.optics import (
    PROFILES,
    Lens,
    Profile,
    build_optic,
    measurements,
    paraxial_matrix,
    trace_field,
)
from research.v31 import optics
from research.v31.freeze import write_once

ROOT = optics.ROOT / "calibrated"
SEED = optics.SEED + 1
SHAPE_PROCESS = Profile(
    "v31-radius-limited", 0.0023, 0.012, 0.004, 0.002, 0.009, 0.0, 0.01
)
ALIGN_PROCESS = Profile(
    "v31-alignment-limited", 0.00019, 0.004, 0.004, 0.031, 0.100, 0.0, 0.01
)
FOCUS_PROCESS = Profile(
    "v31-fixed-focus-stress", 0.00115, 0.019, 0.014, 0.005, 0.023, 0.0, 0.01
)
TIGHT_PUPIL = 54 / 61


def scaled(design, focal):
    optic, _ = build_optic(design)
    factor = focal / paraxial_matrix(design, optic)["efl_mm"]
    return Lens.model_validate(
        dict(
            design.model_dump(),
            radii_mm=[factor * x for x in design.radii_mm],
            spacings_mm=[factor * x for x in design.spacings_mm],
            sensor_z_mm=factor * design.sensor_z_mm,
            clear_semidiameters_mm=[factor * x for x in design.clear_semidiameters_mm],
            stop_diameter_mm=factor * design.stop_diameter_mm,
        )
    )


def pupil(prescription, field):
    optic, _ = build_optic(prescription)
    return min(
        int(sum(trace_field(optic, prescription, (0, field), wave).i > 0))
        for wave in (0.55, 0.65)
    )


def position_pupil(design, field, target):
    e = 0 if design.stop_surface > 2 else len(design.glasses) - 1
    initial = list(design.clear_semidiameters_mm)
    if pupil(design, field) < target:
        return design
    low, high = initial[e] * 0.3, initial[e]
    best = design
    # Aim for the tightest aperture that still meets the nominal count.
    for _ in range(9):
        middle = (low + high) / 2
        radii = list(initial)
        radii[e] = middle
        alternative = Lens.model_validate(
            dict(design.model_dump(), clear_semidiameters_mm=radii)
        )
        if pupil(alternative, field) >= target:
            best, high = alternative, middle
        else:
            low = middle
    return best


def part_specs(parent, index, route, representative):
    for profile in (SHAPE_PROCESS, ALIGN_PROCESS, FOCUS_PROCESS):
        PROFILES[profile.name] = profile
    if representative:
        source = optics.pool_for(parent, route, index, True)
        profile = ("standard-fixed", "standard-adjusted", "economy-adjusted")[index % 3]
        scenario, overrides = optics.optical_brief(source, profile, route, index, True)
        return source, (profile,), scenario, overrides
    field = (
        (3, 7)[(index // 4) % 2]
        if route in ("alignment", "reversal")
        else (1, 3)[index % 2]
    )
    source = optics.pool_for(parent, route, index + 820_000, route != "disagreement")
    base_optic, _ = build_optic(source[-1])
    focal = paraxial_matrix(source[-1], base_optic)["efl_mm"]
    width = (0.00075, 0.00135, 0.00195)[(index // 5) % 3]
    shape_routes = ("shape", "disagreement", "reversal")
    profile = {
        "shape": SHAPE_PROCESS.name,
        "alignment": ALIGN_PROCESS.name,
        "focus": FOCUS_PROCESS.name,
        "disagreement": SHAPE_PROCESS.name,
        "reversal": SHAPE_PROCESS.name,
    }[route]
    profiles = (profile, ALIGN_PROCESS.name) if route == "reversal" else (profile,)
    rng = random.Random(digest([SEED, parent["id"], route, index]))
    starters = []
    for j, design in enumerate(source):
        if route in shape_routes:
            high_edge = j < 4 if route == "reversal" else j >= 4
            extent = rng.uniform(0.73, 0.96) if high_edge else rng.uniform(-0.13, 0.13)
            design = scaled(design, focal * (1 + extent * width))
        if route in ("alignment", "reversal"):
            tight = j < 4 if route == "alignment" else j >= 4
            if tight and j != 7:
                design = position_pupil(design, field, 54 if j % 3 else 55)
        if route == "focus" and j < 4:
            design = Lens.model_validate(
                dict(
                    design.model_dump(),
                    sensor_z_mm=design.sensor_z_mm
                    + rng.choice((-1, 1)) * rng.uniform(0.020, 0.042),
                )
            )
        starters.append(design)
    if route in shape_routes:
        optic, _ = build_optic(starters[-1])
        reference = paraxial_matrix(starters[-1], optic)["efl_mm"]
        bias = focal / reference - 1
    else:
        bias, width = 0.0, 0.032
    scenario = (field, bias, width, 0.0, 0.16, 0.075, 0.55)
    brief = requirements(starters[-1], PROFILES[profile], scenario, "v31-calibrated")
    overrides = {}
    if route in ("alignment", "reversal"):
        # Keep the constraint exactly on the simulator's integer ray grid.
        overrides["minimum_pupil_throughput"] = math.nextafter(TIGHT_PUPIL, 0)
    if route == "focus":
        boosted = [
            p.model_copy(
                update={
                    "spatial_frequency_lp_per_mm": 2 * p.spatial_frequency_lp_per_mm,
                    "minimum_mtf_fraction": 0.06,
                }
            )
            for p in brief.mtf_thresholds
        ]
        probe = brief.model_copy(update={"mtf_thresholds": boosted})
        clean = [measurements(s, probe, 256)["metrics"]["mtf"] for s in starters]
        targets = [
            point.model_copy(
                update={
                    "minimum_mtf_fraction": max(
                        0.06,
                        (0.98 if i == 0 else 0.74)
                        * median(r[i]["mtf_fraction"] for r in clean),
                    )
                }
            )
            for i, point in enumerate(boosted)
        ]
        overrides["mtf_thresholds"] = targets
    return starters, profiles, scenario, overrides


def choose(stage, index, audited):
    if stage in ("diagnostic", "train"):
        roster = [p for p in audited if p["cohort"] == "train"]
        offset, slot = divmod(index, len(optics.MECHANISMS))
        return roster[offset % len(roster)], optics.MECHANISMS[slot], False
    roster = [p for p in audited if p["cohort"] == stage]
    block, slot = divmod(index, 8)
    route = ("shape", "alignment", "disagreement", "reversal")[block % 4]
    return roster[block], route, stage == "calibration" or slot < 3


def can_replicate(tasks, route, phase):
    if route == "reversal":
        _a, _b = tasks
        first_ids, second_ids = [
            {c["identity"]: c["id"] for c in t["candidates"]} for t in tasks
        ]
        a_y, b_y = [optics.phase_yields(t, "construction") for t in tasks]
        common = sorted(
            k for k, i in first_ids.items() if i in a_y and second_ids[k] in b_y
        )
        return any(
            abs(g_a) >= 0.125 and abs(g_b) >= 0.125 and g_a * g_b < 0
            for x, y in combinations(common, 2)
            for g_a, g_b in (
                (
                    a_y[first_ids[x]] - a_y[first_ids[y]],
                    b_y[second_ids[x]] - b_y[second_ids[y]],
                ),
            )
        )
    y = optics.phase_yields(tasks[0], phase)
    return bool(y) and (max(y.values()) - min(y.values()) >= 0.125)


def run(stage, index, root, audited, key, factory=part_specs):
    parent, route, representative = choose(stage, index, audited)
    started = perf_counter()
    row = {
        "index": index,
        "parent": parent["id"],
        "route": route,
        "source": key,
        "representative": representative,
    }
    try:
        source, profiles, scenario, overrides = factory(
            parent, index, route, representative
        )
        split = "train" if stage in ("diagnostic", "train") else "development"
        phase = "training" if split == "train" else "development"
        protocol = Protocol(
            seed=SEED, pupil_samples=128, borderline_mtf=0.01, scoring_builds=2
        )
        args = (
            split,
            0,
            index,
            scenario,
            profiles,
            protocol,
            root,
            key,
            False,
            {"prescription": source[-1].model_dump(mode="json")},
        )
        tasks, errors = prepare_group(
            args, candidates=source, brief_overrides=overrides
        )
        if errors:
            row["rejection"] = [r["reason"] for r in errors]
        elif not optics.fits_stable(tasks[0]):
            row["rejection"] = ["unstable nominal grid"]
        elif not representative and can_replicate(tasks, route, "construction"):
            protocol = protocol.model_copy(update={"scoring_builds": 16})
            tasks, errors = prepare_group(
                (*args[:5], protocol, *args[6:]),
                candidates=source,
                brief_overrides=overrides,
            )
            if errors:
                raise ValueError(
                    "cached clean fits disagreed between screening and replication"
                )
            row["profiles"] = optics.assess(tasks, route, phase, False)
        else:
            row["profiles"] = [
                {"task": t, "screen": "no replicated direction"} for t in tasks
            ]
    except (InvalidBuild, ValueError, FloatingPointError) as exc:
        row["rejection"] = [str(exc)]
    row["seconds"] = perf_counter() - started
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=("diagnostic", "train", "calibration", "confirmation")
    )
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.start < 0 or args.count <= 0 or args.workers <= 0:
        parser.error("invalid evaluation range")
    audit = load_envelope(optics.ROOT / "lineages.json", "audit")
    audited = [r for r in audit["parents"] if r["eligible"]]
    if args.stage in ("train", "calibration", "confirmation"):
        load_envelope(ROOT / "diagnostic-00000-00025.json", "summary")
    if args.stage == "train" and args.start < 25:
        parser.error("train generation begins after 25 diagnostic proposals")
    for name in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    destination = ROOT / ("train" if args.stage == "diagnostic" else args.stage)
    records = destination / "proposals"
    records.mkdir(parents=True, exist_ok=True)
    source = digest(
        [
            provenance()["source_hashes"],
            Path(__file__).read_text(),
            Path(optics.__file__).read_text(),
            digest(audit),
        ]
    )
    completed = []
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {}
        for index in range(args.start, args.start + args.count):
            path = records / f"{index:05d}.json"
            if path.exists():
                row = load_envelope(path, "proposal")
                if row["source"] != source:
                    raise ValueError("proposal was generated by a different method")
                completed.append(row)
            else:
                futures[
                    pool.submit(run, args.stage, index, destination, audited, source)
                ] = path
        for future in as_completed(futures):
            row = future.result()
            write_once(futures[future], row, "proposal")
            completed.append(row)
            print(
                f"{args.stage} {len(completed)}/{args.count} {row['route']}", flush=True
            )
    summary = optics.summarize(completed, perf_counter() - started)
    summary["source"] = source
    summary["workers"] = args.workers
    name = f"{args.stage}-{args.start:05d}-{args.count:05d}.json"
    write_once(ROOT / name, summary, "summary")
    print(summary, flush=True)


if __name__ == "__main__":
    main()
