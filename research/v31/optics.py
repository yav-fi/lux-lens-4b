"""Deterministic local optics generation and error-family qualification."""

import argparse
import math
import os
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import fields, replace
from itertools import product
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from lux_frontier.optical_engine import InvalidBuild
from lux_frontier.v2.benchmark import (
    Protocol,
    prepare_group,
    provenance,
    requirements,
    write_envelope,
)
from lux_frontier.v2.grading import digest, load_envelope
from lux_frontier.v2.optics import (
    PROFILES,
    Lens,
    Profile,
    Requirements,
    build_optic,
    draw,
    failures,
    focus_position,
    measurements,
    simulate_build,
    zero_errors,
)
from research.v26.expand import prescription

ROOT = Path("outputs/v31")
SEED = 311203
MECHANISMS = ("shape", "alignment", "focus", "disagreement", "reversal")
CAUSAL = ("shape", "alignment", "focus", "gap")
TRAIN_DRAWS = 32
SCORE_DRAWS = 128
GLASSES = (
    ("N-BK7", "N-SF5", "N-BAK4"),
    ("N-LAK8", "N-SF11", "N-BK10"),
    ("N-SK16", "N-SF8", "N-BAK2"),
    ("N-LAK9", "N-SF4", "N-SSK8"),
    ("N-FK5", "N-SF2", "N-SK11"),
    ("N-SK2", "N-SF15", "N-K5"),
)


def parents():
    # A structural parent is specified before drawing glasses or size. The same
    # sign topology, stop, and shape class cannot appear in two cohorts.
    layouts = list(
        product(
            ((1, -1), (-1, 1), (1, -1, 1), (-1, 1, 1), (1, 1, -1)),
            range(6),
            range(3),
            range(2),
        )
    )
    layouts = [row for row in layouts if row[1] < 2 * len(row[0])]
    random.Random(SEED).shuffle(layouts)
    rows = []
    for index, (signs, stop, bend_class, split_gap) in enumerate(layouts):
        if index >= 128:
            break
        rng = random.Random(
            digest([SEED, "parent", signs, stop, bend_class, split_gap])
        )
        glasses = GLASSES[rng.randrange(len(GLASSES))]
        sequence = [
            glasses[1] if sign < 0 else glasses[2 if i == 2 else 0]
            for i, sign in enumerate(signs)
        ]
        negative = rng.uniform(0.32, 0.49)
        positive = [rng.uniform(0.75, 1.25) for sign in signs if sign > 0]
        scale = (1 + negative) / sum(positive)
        positive = iter(positive)
        powers = [-negative if sign < 0 else next(positive) * scale for sign in signs]
        bends = [rng.uniform(0.40, 0.57) for _ in signs]
        bends[bend_class % len(signs)] = (0.31, 0.50, 0.69)[bend_class]
        cohort = (
            "train" if index < 32 else "calibration" if index < 56 else "confirmation"
        )
        rows.append(
            {
                "id": f"v31-parent-{index:03d}",
                "cohort": cohort,
                "signs": signs,
                "stop": stop + 1,
                "bend_class": bend_class,
                "split_gap": split_gap,
                "glasses": sequence,
                "powers": powers,
                "bends": bends,
            }
        )
    return rows


def trial_spec(stage, index):
    if stage == "pilot":
        route = "reversal" if index % 2 else MECHANISMS[(index // 2) % 4]
        return parents()[index % 32], route, False
    roster = [p for p in parents() if p["cohort"] == stage]
    if stage == "train":
        return (
            roster[index % len(roster)],
            ("reversal" if index % 2 else MECHANISMS[(index // 2) % 4]),
            False,
        )
    parent_index, slot = divmod(index, 8)
    if stage == "calibration":
        return roster[parent_index], MECHANISMS[slot % 4], slot < 3
    stratum = ("shape", "alignment", "disagreement", "reversal")[parent_index % 4]
    return roster[parent_index], stratum, slot < 3


def pool_for(parent, route, index, representative):
    rng = random.Random(digest([SEED, parent["id"], index, route, representative]))
    focal = rng.uniform(19, 38)
    fno = rng.uniform(6.2, 8.3)
    diameter = focal / fno
    rim = diameter / 2 + 0.085 * focal
    signs = parent["signs"]
    base_gaps = [0.10 + 0.12 * parent["split_gap"]] * (len(signs) - 1)
    gaps_at = rng.randrange(len(base_gaps))
    thicknesses = [rng.uniform(1.4, 2.1) * focal / 30 for _ in signs]
    form = parent["id"], tuple(parent["glasses"]), parent["powers"], parent["stop"]
    starters = []
    for j in range(8):
        air = [gap * rng.uniform(0.85, 1.15) for gap in base_gaps]
        aperture_scale = rng.uniform(0.98, 1.02)
        bends = [bend + rng.uniform(-0.08, 0.08) for bend in parent["bends"]]
        powers = [p * rng.uniform(0.98, 1.02) for p in parent["powers"]]
        if not representative and route == "disagreement":
            air[gaps_at] = (0.055 if j < 4 else 0.24) * rng.uniform(0.90, 1.10)
        if not representative and route == "reversal":
            air[gaps_at] = (0.022 if j < 4 else 0.19) * rng.uniform(0.85, 1.15)
        if j >= 6 and index % 4 == 0:
            aperture_scale *= 0.86
        starter = prescription(
            form,
            focal,
            aperture_scale * diameter,
            rim,
            powers,
            bends,
            [t * rng.uniform(0.89, 1.11) for t in thicknesses],
            air,
        )
        updates = {"ancestry": f"lux-v31:{parent['id']}"}
        if not representative and route == "alignment":
            apertures = list(starter.clear_semidiameters_mm)
            e = (parent["stop"] // 2 + 1) % len(apertures)
            if e == (parent["stop"] - 1) // 2:
                e = (e + 1) % len(apertures)
            apertures[e] = diameter * rng.uniform(0.48, 0.72) if j < 4 else rim
            updates["clear_semidiameters_mm"] = apertures
        if not representative and route in ("focus", "reversal"):
            updates["sensor_z_mm"] = starter.sensor_z_mm + (
                rng.choice((-1, 1)) * rng.uniform(0.075, 0.16) if j < 4 else 0
            )
        starters.append(Lens.model_validate(dict(starter.model_dump(), **updates)))
    return starters


def optical_brief(starters, profile, route, index, representative):
    field = 1 if index % 3 == 0 else 3
    width = 0.032 if representative else (0.0022 if route == "shape" else 0.045)
    scenario = (field, 0.0, width, 0.0, 0.10, 0.061, 0.64)
    brief = requirements(starters[-1], PROFILES[profile], scenario, "v31-calibration")
    measured = [measurements(s, brief, 128, borderline=0.01) for s in starters]
    targets = []
    for i, point in enumerate(brief.mtf_thresholds):
        values = [m["metrics"]["mtf"][i]["mtf_fraction"] for m in measured]
        # Representative requirements are fixed by the camera brief, independent
        # of simulations and of the ability of the pool to supply a winner.
        level = (
            point.minimum_mtf_fraction
            if representative
            else max(
                (0.27, 0.11, 0.13, 0.09)[i],
                (0.89 if route in ("shape", "focus", "reversal") else 0.73)
                * median(values),
            )
        )
        targets.append(point.model_copy(update={"minimum_mtf_fraction": level}))
    override = {"mtf_thresholds": targets}
    if route == "alignment" and not representative:
        override["minimum_pupil_throughput"] = max(
            0.50,
            min(
                0.94,
                median(
                    min(r["pupil_fraction"] for r in m["throughput"]) for m in measured
                )
                - 0.005,
            ),
        )
    return scenario, override


def task_geometry(task):
    brief = Requirements.model_validate(task["brief"])
    profile = Profile(**{f.name: task["profile"][f.name] for f in fields(Profile)})
    designs = {
        int(i): Lens.model_validate(v["refined_prescription"])
        for i, v in task["outcomes"].items()
        if v["nominal_pass"]
    }
    return brief, profile, designs


def trial_build(design, brief, profile, stream, ablate):
    errors = draw(design, profile, stream)
    zero = zero_errors(design)
    if ablate == "shape":
        errors = replace(
            errors,
            radius_fraction=zero.radius_fraction,
            center_thickness_mm=zero.center_thickness_mm,
        )
    if ablate == "alignment":
        errors = replace(errors, decenter_mm=zero.decenter_mm, tilt_deg=zero.tilt_deg)
    if ablate == "gap":
        errors = replace(errors, air_gap_mm=zero.air_gap_mm)
    try:
        optic, geometry = build_optic(design, errors)
        if ablate == "focus":
            # Idealized continuous refocus removes the axial adjustment limit
            # while preserving the realized manufacturing perturbations.
            ideal = replace(profile, focus_travel_mm=1.0, focus_increment_mm=0.001)
            focus, _ = focus_position(optic, design, ideal)
        else:
            focus, _ = focus_position(optic, design, profile)
        if focus:
            if geometry["minimum_sensor_clearance_mm"] + focus <= 0:
                raise InvalidBuild("geometry:perturbed_sensor_clearance_not_certified")
            optic.image_surface.geometry.cs.z = design.sensor_z_mm + focus
        measured = measurements(
            design, brief, 128, focus=focus, optic=(optic, geometry), borderline=0.01
        )
        return [r["constraint"] for r in failures(measured, brief)]
    except InvalidBuild as exc:
        return [str(exc)]


def simulated(task, purpose, count, ids=None):
    brief, profile, designs = task_geometry(task)
    stream = [SEED, int(digest([purpose, task["group"]])[:8], 16), 31]
    rows = {}
    for i in designs if ids is None else ids:
        rows[i] = [
            simulate_build(
                designs[i], brief, 128, profile, [*stream, n], borderline=0.01
            )
            for n in range(count)
        ]
    return stream, rows


def phase_yields(task, phase):
    return {
        int(i): v["simulations"][phase]["passed"] / v["simulations"][phase]["tested"]
        for i, v in task["outcomes"].items()
        if v["nominal_pass"]
    }


def tier_cut(task, phase, *, gap=0.25):
    construction, scoring = (phase_yields(task, p) for p in ("construction", phase))
    ids = sorted(construction, key=lambda i: (construction[i] + scoring[i], i))
    cuts = []
    for k in range(1, len(ids)):
        low, high = ids[:k], ids[k:]
        separation = min(
            y[b] - y[a] for a, b in product(low, high) for y in (construction, scoring)
        )
        if separation >= gap:
            cuts.append((separation, len(low) * len(high), low, high))
    if cuts:
        _, _, low, high = max(cuts)
        return low, high
    return None


def mcnemar(a, b):
    fewer = sum(x and not y for x, y in zip(a, b, strict=True))
    more = sum(y and not x for x, y in zip(a, b, strict=True))
    total = fewer + more
    return min(
        1.0,
        2.0 * sum(math.comb(total, k) for k in range(min(fewer, more) + 1)) / 2**total,
    )


def pair_gap(bitsets, low, high):
    a, b = bitsets[low], bitsets[high]
    return mean(b) - mean(a), mcnemar(a, b)


def mechanism_audit(task, stream, rows, fragile, robust):
    brief, profile, designs = task_geometry(task)
    table = {key: {"optical": 0, "geometry": 0} for key in CAUSAL}
    reasons = Counter()
    failures_by_action = {}
    for i in (fragile, robust):
        failures_by_action[i] = [
            (n, r) for n, r in enumerate(rows[i]) if not r["passed"]
        ]
    for n, observed in failures_by_action[fragile]:
        constraints = tuple(r["constraint"] for r in observed["failures"])
        geometry = any(name.startswith("geometry:") for name in constraints)
        family = "geometry" if geometry else "optical"
        reasons.update({name.split("[")[0] for name in constraints})
        for error in CAUSAL:
            if not trial_build(designs[fragile], brief, profile, [*stream, n], error):
                table[error][family] += 1
    optical = sum(
        not any(x["constraint"].startswith("geometry:") for x in r["failures"])
        for _, r in failures_by_action[fragile]
    )
    return {
        "rescues": table,
        "fragile": fragile,
        "robust": robust,
        "fragile_failures": len(failures_by_action[fragile]),
        "optical_failures": optical,
        "failures": dict(reasons),
        "trials": len(rows[fragile]),
    }


def fits_stable(task):
    brief = Requirements.model_validate(task["brief"])
    for outcome in task["outcomes"].values():
        p = Lens.model_validate(outcome["refined_prescription"])
        try:
            result = measurements(p, brief, 256)
        except InvalidBuild:
            return False
        if bool(not failures(result, brief)) != outcome["nominal_pass"]:
            return False
    return True


def rank_pair(tasks, phase):
    _first, _second = tasks
    order_maps = [
        {c["identity"]: c["id"] for c in task["candidates"]} for task in tasks
    ]
    identities = [
        {
            k
            for k, i in ids.items()
            if str(i) in t["outcomes"] and t["outcomes"][str(i)]["nominal_pass"]
        }
        for t, ids in zip(tasks, order_maps, strict=True)
    ]
    eligible = sorted(identities[0] & identities[1])
    ys = [[phase_yields(task, p) for p in ("construction", phase)] for task in tasks]
    if not eligible:
        return None
    winners = []
    for values, ids in zip(ys, order_maps, strict=True):
        tops = [{i for i in eligible if y[ids[i]] == max(y.values())} for y in values]
        winners.append(tops[0] & tops[1])
    possibilities = []
    for a, b in product(*map(sorted, winners)):
        if a == b:
            continue
        a1, b1 = order_maps[0][a], order_maps[0][b]
        a2, b2 = order_maps[1][a], order_maps[1][b]
        gap = min(*(y[a1] - y[b1] for y in ys[0]), *(y[b2] - y[a2] for y in ys[1]))
        if gap >= 0.125:
            possibilities.append((gap, (b1, a1), (a2, b2)))
    return max(possibilities, default=None)


def assess(tasks, route, phase, representative):
    result = []
    reversal = rank_pair(tasks, phase) if len(tasks) == 2 else None
    for j, task in enumerate(tasks):
        cut = tier_cut(task, phase)
        historical = phase_yields(task, phase)
        pool = [c for c in task["candidates"] if c["id"] in historical]
        if len(pool) < 2:
            result.append(
                {"task": task, "cut": cut, "screen": "fewer than two feasible"}
            )
            continue
        robust = max(historical, key=lambda i: (historical[i], -i))
        fragile = min(historical, key=lambda i: (historical[i], i))
        if route == "disagreement":
            fragile = max(pool, key=lambda c: c["initial"]["minimum_air_clearance_mm"])[
                "id"
            ]
        if reversal:
            fragile, robust = reversal[j + 1]
        historical_gap = historical[robust] - historical[fragile]
        summary = {"task": task, "cut": cut, "historical_gap": historical_gap}
        if representative or (
            (historical_gap >= 0.125 or cut) and (route != "reversal" or reversal)
        ):
            stream, rows = simulated(task, "qualification", TRAIN_DRAWS)
            bits = {i: [r["passed"] for r in builds] for i, builds in rows.items()}
            summary["qualification"] = {"stream": stream, "passes": bits}
            if cut:
                pair_tests = [pair_gap(bits, a, b) for a, b in product(*cut)]
                summary["tier"] = {
                    "low": cut[0],
                    "high": cut[1],
                    "fresh_min_gap": min(g for g, _ in pair_tests),
                    "p": max(p for _, p in pair_tests),
                }
            if historical_gap >= 0.125:
                gap, p = pair_gap(bits, fragile, robust)
                summary.update(pair=[fragile, robust], gap=gap, p=p)
                if not representative and gap >= 0.15 and p <= 0.05:
                    summary["ablation"] = mechanism_audit(
                        task, stream, rows, fragile, robust
                    )
        result.append(summary)
    if (
        reversal
        and all(r.get("gap", 0) >= 0.15 and r.get("p", 1) <= 0.05 for r in result)
        and all(
            mean(row["qualification"]["passes"][row["pair"][1]])
            >= max(map(mean, row["qualification"]["passes"].values()))
            for row in result
        )
    ):
        for row in result:
            row["reversal"] = True
    return result


def run_proposal(stage, index, root, source):
    started = perf_counter()
    parent, route, representative = trial_spec(stage, index)
    record = {
        "index": index,
        "parent": parent["id"],
        "route": route,
        "representative": representative,
    }
    try:
        starters = pool_for(parent, route, index, representative)
        if route == "reversal" and not representative:
            profiles = (
                ("precision-fixed", "economy-adjusted")
                if index % 4 in (1, 2)
                else ("standard-fixed", "standard-adjusted")
            )
        elif route == "focus":
            profiles = ("standard-fixed",)
        else:
            profiles = (
                ("economy-adjusted" if index % 4 in (0, 1) else "standard-fixed"),
            )
        scenario, overrides = optical_brief(
            starters, profiles[0], route, index, representative
        )
        split = "train" if stage in ("pilot", "train") else "development"
        protocol = Protocol(
            seed=SEED, pupil_samples=128, borderline_mtf=0.01, scoring_builds=16
        )
        tasks, rejections = prepare_group(
            (
                split,
                0,
                index,
                scenario,
                profiles,
                protocol,
                root,
                source,
                False,
                {"prescription": starters[-1].model_dump(mode="json")},
            ),
            candidates=starters,
            brief_overrides=overrides,
        )
        if rejections:
            record["rejection"] = [r["reason"] for r in rejections]
        elif not all(fits_stable(task) for task in tasks):
            record["rejection"] = ["unstable nominal grid"]
        else:
            phase = "training" if split == "train" else "development"
            record["profiles"] = assess(tasks, route, phase, representative)
    except (InvalidBuild, ValueError, FloatingPointError) as exc:
        record["rejection"] = [str(exc)]
    record["seconds"] = perf_counter() - started
    return record


def optical_dominance(profile, family=None):
    if "ablation" not in profile:
        return False
    audit = profile["ablation"]
    if optical := audit["optical_failures"]:
        rescues = audit["rescues"]
        if family is None:
            family = max(
                ("shape", "alignment", "focus"), key=lambda f: rescues[f]["optical"]
            )
        return optical >= 0.60 * audit["fragile_failures"] and (
            rescues[family]["optical"] >= max(4, 0.50 * optical)
        )
    return False


def summarize(records, seconds):
    by_route = {}
    for route in sorted({r["route"] for r in records}):
        rows = [r for r in records if r["route"] == route]
        profiles = [p for r in rows for p in r.get("profiles", [])]
        failures_seen, rescues = Counter(), Counter()
        for p in profiles:
            if audit := p.get("ablation"):
                failures_seen.update(audit["failures"])
                rescues.update({f: r["optical"] for f, r in audit["rescues"].items()})
        by_route[route] = {
            "attempts": len(rows),
            "physical": sum("profiles" in r for r in rows),
            "profile_briefs": len(profiles),
            "tier_qualified": sum(
                p.get("tier", {}).get("fresh_min_gap", 0) >= 0.15
                and p["tier"]["p"] <= 0.05
                for p in profiles
            ),
            "pairs": sum(
                p.get("gap", 0) >= 0.15 and p.get("p", 1) <= 0.05 for p in profiles
            ),
            "optical_dominant": sum(optical_dominance(p) for p in profiles),
            "target_family_dominant": sum(optical_dominance(p, route) for p in profiles)
            if route in CAUSAL
            else None,
            "reversals": sum(
                any(p.get("reversal") for p in r.get("profiles", [])) for r in rows
            ),
            "median_worker_seconds": median(r["seconds"] for r in rows),
            "failure_reasons": dict(failures_seen),
            "optical_rescues": dict(rescues),
        }
    return {
        "attempts": len(records),
        "wall_seconds": seconds,
        "by_route": by_route,
        "worker_seconds": sum(r["seconds"] for r in records),
    }


def generate(stage, start, count, workers):
    bucket = ROOT / ("train" if stage == "pilot" else stage)
    job_dir = bucket / "proposals"
    job_dir.mkdir(parents=True, exist_ok=True)
    selected = range(start, start + count)
    key = digest([provenance()["source_hashes"], Path(__file__).read_text()])
    started = perf_counter()
    completed = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        jobs = {}
        for index in selected:
            dest = job_dir / f"{index:05d}.json"
            if dest.exists():
                row = load_envelope(dest, "proposal")
                if row["source"] != key:
                    raise ValueError(f"optics method changed for {dest}")
                completed.append(row)
            else:
                jobs[executor.submit(run_proposal, stage, index, bucket, key)] = dest
        for future in as_completed(jobs):
            result = {**future.result(), "source": key}
            write_envelope(jobs[future], result, "proposal")
            completed.append(result)
            if len(completed) % 10 == 0 or len(completed) == count:
                print(f"{stage} {len(completed)}/{count} proposals", flush=True)
    summary = summarize(completed, perf_counter() - started)
    summary.update(source=key, workers=workers, start=start)
    write_envelope(ROOT / f"{stage}-{start:05d}-{count:05d}.json", summary, "summary")
    print(summary, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=("pilot", "train", "calibration", "confirmation")
    )
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.start < 0 or args.count < 1 or args.workers < 1:
        parser.error("invalid generation range or worker count")
    if args.stage == "pilot" and (args.start, args.count) != (0, 100):
        parser.error("the pilot is the registered first 100 attempts")
    if args.stage == "train" and args.start < 100:
        parser.error("start the full curriculum after the pilot")
    for name in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    generate(args.stage, args.start, args.count, args.workers)


if __name__ == "__main__":
    main()
