"""Train-only check of depth-of-focus exposure under axial fabrication error."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median
from time import perf_counter

from lux_frontier.v2.benchmark import provenance, requirements
from lux_frontier.v2.grading import digest, load_envelope
from lux_frontier.v2.optics import (
    PROFILES,
    Lens,
    Profile,
    build_optic,
    focus_position,
    measurements,
)
from research.v31 import calibrated, optics
from research.v31.freeze import write_once

ROOT = optics.ROOT / "focus-depth"
PROFILE = Profile(
    "v31-fixed-axial-stress", 0.00013, 0.045, 0.035, 0.001, 0.005, 0.0, 0.01
)


def factory(parent, index, route, _representative):
    PROFILES[PROFILE.name] = PROFILE
    starters = optics.pool_for(parent, route, index, True)
    for j, design in enumerate(starters):
        # A faster stop and a small residual nominal defocus reduce the
        # available axial margin without requiring perturbations of air clearance.
        faster = j < 4
        diameter = design.stop_diameter_mm * (1.16 if faster else 0.90)
        design = Lens.model_validate(
            dict(design.model_dump(), stop_diameter_mm=diameter)
        )
        optic, _ = build_optic(design)
        _, shift = focus_position(optic, design, PROFILES["standard-adjusted"])
        starters[j] = Lens.model_validate(
            dict(
                design.model_dump(),
                sensor_z_mm=design.sensor_z_mm + shift + (0.041 if faster else 0.0),
            )
        )
    scenario = (1, 0.0, 0.04, -0.09, 0.23, 0.085, 0.50)
    brief = requirements(starters[-1], PROFILE, scenario, "v31-focus-depth")
    base = [
        p.model_copy(
            update={"spatial_frequency_lp_per_mm": 2 * p.spatial_frequency_lp_per_mm}
        )
        for p in brief.mtf_thresholds
    ]
    diagnostic = brief.model_copy(update={"mtf_thresholds": base})
    clean = [measurements(p, diagnostic, 256)["metrics"]["mtf"] for p in starters]
    levels = [
        max(0.04, 0.97 * min(r[i]["mtf_fraction"] for r in clean[:4]))
        if i == 0
        else max(0.04, 0.65 * median(r[i]["mtf_fraction"] for r in clean))
        for i in range(len(base))
    ]
    targets = [
        p.model_copy(update={"minimum_mtf_fraction": level})
        for p, level in zip(base, levels, strict=True)
    ]
    return starters, (PROFILE.name,), scenario, {"mtf_thresholds": targets}


def main():
    audit = load_envelope(optics.ROOT / "lineages.json", "audit")
    parents = [r for r in audit["parents"] if r["eligible"]]
    source = digest(
        [
            provenance()["source_hashes"],
            digest(audit),
            Path(__file__).read_text(),
            Path(calibrated.__file__).read_text(),
            Path(optics.__file__).read_text(),
        ]
    )
    started = perf_counter()
    rows = []
    out = ROOT / "train"
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs = [
            pool.submit(calibrated.run, "diagnostic", i, out, parents, source, factory)
            for i in (50_002, 50_007, 50_012, 50_017)
        ]
        for job in jobs:
            row = job.result()
            write_once(out / "proposals" / f"{row['index']:05d}.json", row, "proposal")
            rows.append(row)
    report = optics.summarize(rows, perf_counter() - started)
    write_once(ROOT / "diagnostic.json", report, "summary")
    print(report)


if __name__ == "__main__":
    main()
