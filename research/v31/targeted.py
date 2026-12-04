"""A bounded optical retry for clearance disagreements and profile crossings."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from statistics import median
from time import perf_counter

from lux_frontier.v2.benchmark import provenance, requirements
from lux_frontier.v2.grading import digest, load_envelope
from lux_frontier.v2.optics import (
    PROFILES,
    Lens,
    build_optic,
    focus_position,
    measurements,
)
from research.v31 import calibrated, optics
from research.v31.freeze import strict_profile_reversal, write_once

ROOT = optics.ROOT / "targeted"


def prescriptions(parent, index, route, representative):
    if representative or route not in ("disagreement", "reversal"):
        raise ValueError("the targeted recipe covers two training-only mechanisms")
    starters = optics.pool_for(parent, route, index + 970_000, False)
    if route == "disagreement":
        # Impose the independently verified clipping mechanism on the larger
        # clearance group, while keeping the other group's gap well above zero.
        profile = calibrated.ALIGN_PROCESS
        PROFILES[profile.name] = profile
        for j in range(4, len(starters)):
            starters[j] = calibrated.position_pupil(starters[j], 3, 54)
        return (
            starters,
            (profile.name,),
            (3, 0.0, 0.032, 0.0, 0.16, 0.075, 0.55),
            {
                "minimum_pupil_throughput": calibrated.TIGHT_PUPIL,
            },
        )

    # Place each clearance group on one side of the optical tradeoff. Use the
    # same two process specifications as the observed pilot crossing.
    profiles = ("precision-fixed", "economy-adjusted")
    for j, design in enumerate(starters):
        optic, _ = build_optic(design)
        _, ideal = focus_position(optic, design, PROFILES["standard-adjusted"])
        delta = 0.043 if j >= 4 else 0.0
        starters[j] = Lens.model_validate(
            dict(
                design.model_dump(),
                sensor_z_mm=design.sensor_z_mm + ideal + delta,
            )
        )
    scenario = (3, 0.0, 0.04, 0.0, 0.14, 0.075, 0.55)
    brief = requirements(starters[-1], PROFILES[profiles[0]], scenario, "v31-targeted")
    targets = [
        point.model_copy(
            update={
                "spatial_frequency_lp_per_mm": 1.5 * point.spatial_frequency_lp_per_mm
            }
        )
        for point in brief.mtf_thresholds
    ]
    probe = brief.model_copy(update={"mtf_thresholds": targets})
    clean = [measurements(p, probe, 256)["metrics"]["mtf"] for p in starters]
    thresholds = [
        point.model_copy(
            update={
                "minimum_mtf_fraction": max(
                    0.04,
                    (0.98 if i == 0 else 0.76)
                    * median([row[i]["mtf_fraction"] for row in clean[4:]]),
                )
            }
        )
        for i, point in enumerate(targets)
    ]
    return starters, profiles, scenario, {"mtf_thresholds": thresholds}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    load_envelope(optics.ROOT / "pilot-00000-00100.json", "summary")
    audit = load_envelope(optics.ROOT / "lineages.json", "audit")
    parents = [r for r in audit["parents"] if r["eligible"]]
    source = digest(
        [
            provenance()["source_hashes"],
            digest(audit),
            Path(__file__).read_text(),
            Path(optics.__file__).read_text(),
            Path(calibrated.__file__).read_text(),
        ]
    )
    attempts = (10_053, 10_054, 10_058, 10_059, 10_083, 10_084)
    bucket = ROOT / "train"
    records = bucket / "proposals"
    records.mkdir(parents=True, exist_ok=True)
    result = []
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {}
        for i in attempts:
            path = records / f"{i:05d}.json"
            if path.exists():
                row = load_envelope(path, "proposal")
                if row["source"] != source:
                    raise ValueError("targeted recipe changed")
                result.append(row)
            else:
                futures[
                    pool.submit(
                        calibrated.run,
                        "diagnostic",
                        i,
                        bucket,
                        parents,
                        source,
                        prescriptions,
                    )
                ] = path
        for future in as_completed(futures):
            row = future.result()
            write_once(futures[future], row, "proposal")
            result.append(row)
            print(
                row["route"],
                row["index"],
                "strict reversal",
                strict_profile_reversal(row.get("profiles", [])),
                flush=True,
            )
    summary = optics.summarize(result, perf_counter() - started)
    summary["strict_crossings"] = sum(
        strict_profile_reversal(r.get("profiles", [])) for r in result
    )
    write_once(ROOT / "diagnostic.json", summary, "summary")
    print(summary)


if __name__ == "__main__":
    main()
