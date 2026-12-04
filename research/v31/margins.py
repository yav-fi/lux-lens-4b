"""Local prospective retry using opposing, optically interpretable margins."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from pathlib import Path
from time import perf_counter

from optiland.utils import get_working_FNO

from lux_frontier.optical_engine import InvalidBuild, sag
from lux_frontier.v2.benchmark import provenance
from lux_frontier.v2.grading import digest, load_envelope
from lux_frontier.v2.optics import (
    PROFILES,
    Lens,
    Profile,
    build_optic,
    draw,
    trace_field,
)
from research.v31 import calibrated, optics, targeted
from research.v31.freeze import strict_profile_reversal, write_once

ROOT = optics.ROOT / "margins-recheck"
GAP_PROCESS = Profile(
    "v31-spacer-stress", 0.00004, 0.002, 0.068, 0.0001, 0.001, 0.0, 0.01
)
LATERAL_PROCESS = Profile(
    "v31-lateral-stress", 0.00004, 0.002, 0.001, 0.039, 0.016, 0.0, 0.01
)


def working_fno(design):
    optic, _ = build_optic(design)
    return float(get_working_FNO(optic, (0, 0), design.primary_wavelength_um).item())


def position_full_pupil(design, guard_spacer):
    element = 0 if design.stop_surface > 2 else len(design.glasses) - 1
    radii = list(design.clear_semidiameters_mm)
    low, high = 0.3 * radii[element], radii[element]
    best = design
    # Match the three exact field/wavelength pairs in the physical brief.
    # A pupil chosen only at the edge field can fail the on-axis nominal row.
    errors = [None]
    if guard_spacer:
        errors.extend(draw(design, GAP_PROCESS, [3199, i]) for i in range(8))
    for _ in range(11):
        radii[element] = (low + high) / 2
        candidate = Lens.model_validate(
            dict(design.model_dump(), clear_semidiameters_mm=radii)
        )
        try:
            minimum = min(
                int(sum(trace_field(lens, candidate, (0, field), wave).i > 0))
                for error in errors
                for lens, _ in (build_optic(candidate, error),)
                for field, wave in ((0, 0.55), (3, 0.55), (3, 0.65))
            )
        except InvalidBuild:
            minimum = 0
        if minimum >= 54:
            best, high = candidate, radii[element]
        else:
            low = radii[element]
    return best


def prescriptions(parent, index, route, representative, *, guard_spacer=False):
    if representative or route in ("alignment", "focus"):
        return calibrated.part_specs(parent, index, route, representative)
    if route == "disagreement":
        return targeted.prescriptions(parent, index, route, representative)
    if route == "shape":
        starters, profiles, scenario, overrides = calibrated.part_specs(
            parent, index, route, False
        )
        center = working_fno(starters[0])
        width = 0.0019
        for j, design in enumerate(starters):
            desired = center * (1 + (0.88 * width if j >= 4 else 0.0))
            for _ in range(2):
                aperture = design.stop_diameter_mm * working_fno(design) / desired
                design = Lens.model_validate(
                    dict(design.model_dump(), stop_diameter_mm=aperture)
                )
            starters[j] = design
        return (
            starters,
            profiles,
            scenario,
            {
                **overrides,
                "target_f_number": center,
                "f_number_tolerance": width * center,
            },
        )
    # A small-gap, open-pupil group competes against a generous-gap group
    # with a marginal field aperture. Keep the prescriptions and optical
    # brief fixed when changing the dominant source of manufacturing error.
    for profile in (GAP_PROCESS, LATERAL_PROCESS):
        PROFILES[profile.name] = profile
    geometry_index = (
        index - 1550 if guard_spacer and 22_554 <= index <= 22_569 else index
    )
    starters = optics.pool_for(parent, "disagreement", geometry_index + 971_000, False)
    for j, design in enumerate(starters):
        if j < 4:
            spacings = list(design.spacings_mm)
            # The nominal guaranteed air-clearance bound shifts one-for-one
            # with the corresponding axial gap. For triplets use the smaller.
            gaps = {}
            for i in range(1, len(spacings), 2):
                rim = min(design.clear_semidiameters_mm[i // 2 : i // 2 + 2])
                edge = sag(design.radii_mm[i + 1], rim) - sag(design.radii_mm[i], rim)
                gaps[i] = spacings[i] + min(0.0, edge)
            k = min(gaps, key=gaps.__getitem__)
            spacings[k] += 0.020 - gaps[k]
            starters[j] = Lens.model_validate(
                dict(design.model_dump(), spacings_mm=spacings)
            )
        else:
            starters[j] = position_full_pupil(design, guard_spacer)
    return (
        starters,
        (GAP_PROCESS.name, LATERAL_PROCESS.name),
        (
            3,
            0.0,
            0.045,
            0.0,
            0.16,
            0.075,
            0.47,
        ),
        {"minimum_pupil_throughput": calibrated.TIGHT_PUPIL},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=("diagnostic", "train", "calibration", "confirmation")
    )
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int)
    parser.add_argument("--guard-spacer", action="store_true")
    args = parser.parse_args()
    opt = load_envelope(optics.ROOT / "lineages.json", "audit")
    parents = [r for r in opt["parents"] if r["eligible"]]
    fingerprint = digest(
        [
            provenance()["source_hashes"],
            digest(opt),
            *(Path(m.__file__).read_text() for m in (calibrated, optics, targeted)),
            Path(__file__).read_text(),
        ]
    )
    root = optics.ROOT / "margins-spacer" if args.guard_spacer else ROOT
    out = root / ("train" if args.stage == "diagnostic" else args.stage)
    records = out / "proposals"
    records.mkdir(parents=True, exist_ok=True)
    if args.stage == "diagnostic":
        offset = 1550 if args.guard_spacer else 0
        attempts = [21_004 + offset + 5 * i for i in range(4)]
    else:
        check = load_envelope(root / "diagnostic.json", "summary")
        if check["strict_crossings"] == 0:
            parser.error("the local diagnostic did not verify a strict reversal")
        if args.count is None or args.count < 1 or not 0 <= args.start < 10_000:
            parser.error("specify an explicit bounded proposal range")
        attempts = list(range(args.start, args.start + args.count))
        if args.stage == "train":
            attempts = [(32_000 if args.guard_spacer else 30_000) + i for i in attempts]
    rows = []
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {}
        for i in attempts:
            path = records / f"{i:05d}.json"
            if path.exists():
                row = load_envelope(path, "proposal")
                if row["source"] != fingerprint:
                    raise ValueError(f"recipe changed since {path}")
                rows.append(row)
            else:
                job = pool.submit(
                    calibrated.run,
                    args.stage,
                    i,
                    out,
                    parents,
                    fingerprint,
                    partial(prescriptions, guard_spacer=args.guard_spacer),
                )
                futures[job] = path
        for job in as_completed(futures):
            row = job.result()
            write_once(futures[job], row, "proposal")
            rows.append(row)
            print(
                f"{args.stage} {len(rows)}/{len(attempts)} {row['route']} {row['index']}",
                flush=True,
            )
    summary = optics.summarize(rows, perf_counter() - started)
    summary["strict_crossings"] = sum(
        strict_profile_reversal(r.get("profiles", [])) for r in rows
    )
    name = (
        "diagnostic"
        if args.stage == "diagnostic"
        else f"{args.stage}-{args.start:05d}-{args.count:05d}"
    )
    write_once(root / f"{name}.json", summary, "summary")
    print(summary)


if __name__ == "__main__":
    main()
