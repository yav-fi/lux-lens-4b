"""Generate new train-only spherical designs and replay their tolerance contrasts."""

import argparse
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

from optiland.materials import Material

from lux_frontier.optical_engine import InvalidBuild, sag
from lux_frontier.v2.benchmark import (
    OPTICS_VERSION,
    PROFILES,
    VERSION,
    Protocol,
    prepare_group,
    provenance,
    requirements,
    write_envelope,
)
from lux_frontier.v2.grading import digest
from lux_frontier.v2.optics import (
    Lens,
    build_optic,
    file_hash,
    focus_position,
    measurements,
    paraxial_matrix,
)
from lux_frontier.v2.validation import validate_prescription

# Independent thin-lens starting forms. Fractions are signed element powers
# relative to the intended net power, before accounting for thick-lens spacing.
FORMS = (
    ("crown-flint", ("N-BK7", "N-SF5"), (1.55, -0.55), 1),
    ("reverse-flint-crown", ("N-SF10", "N-BAK4"), (-0.48, 1.48), 3),
    ("front-negative-triplet", ("N-SF6", "N-BK7", "N-BAK4"), (-0.48, 0.84, 0.64), 3),
    ("rear-negative-triplet", ("N-BK7", "N-BAK4", "N-SF5"), (0.90, 0.60, -0.50), 1),
)


@lru_cache
def catalog(names):
    materials = [Material(name, "schott", match_policy="strict") for name in names]
    paths = [Path(m.filename) for m in materials]
    return (
        [(p.stem, p.parent.name) for p in paths],
        [file_hash(p) for p in paths],
        [m.n(0.55).item() for m in materials],
    )


def prescription(form, focal, diameter, rim, powers, bends, thicknesses, clearances):
    name, glasses, _, stop = form
    materials, hashes, indices = catalog(glasses)
    radii = []
    for power, bend, index in zip(powers, bends, indices, strict=True):
        curvature = power / (focal * (index - 1))
        radii.extend((1 / (bend * curvature), 1 / ((bend - 1) * curvature)))
    spacing = list(thicknesses)
    for k, gap in enumerate(clearances):
        correction = max(0.0, sag(radii[2 * k + 1], rim) - sag(radii[2 * k + 2], rim))
        spacing.insert(2 * k + 1, gap + correction)
    design = Lens(
        ancestry=f"lux-v26-independent:{name}",
        radii_mm=radii,
        spacings_mm=spacing,
        sensor_z_mm=2 * focal,
        clear_semidiameters_mm=[rim] * len(glasses),
        stop_surface=stop,
        stop_diameter_mm=diameter,
        glasses=materials,
        material_sha256=hashes,
    )
    optic, _ = build_optic(design)
    image = sum(spacing) + paraxial_matrix(design, optic)["paraxial_bfl_mm"]
    design = Lens.model_validate(dict(design.model_dump(), sensor_z_mm=image))
    optic, _ = build_optic(design)
    _, offset = focus_position(optic, design, PROFILES["standard-adjusted"])
    return Lens.model_validate(dict(design.model_dump(), sensor_z_mm=image + offset))


def design_group(index, protocol, root, source_key, fields=(1, 3)):
    form = FORMS[index % len(FORMS)]
    _, glasses, template, _ = form
    rng = random.Random(digest([protocol.seed, "independent physical design", index]))
    focal = rng.uniform(16.0, 35.0)
    diameter = focal / rng.uniform(6.3, 9.0)
    rim = diameter / 2 + focal * 0.09
    bends = [rng.uniform(0.34, 0.66) for _ in glasses]
    thicknesses = [rng.uniform(1.2, 2.3) * (focal / 30) for _ in glasses]
    powers = [power * rng.uniform(0.93, 1.07) for power in template]
    gaps = [rng.uniform(0.07, 0.20) for _ in glasses[1:]]
    profile = ("standard-adjusted", "standard-fixed")[index // len(FORMS) % 2]
    field = fields[index // len(FORMS) % len(fields)]
    mixed = (index // len(FORMS) + index % len(FORMS)) % 4 == 2
    try:
        pool = []
        low_gap = rng.randrange(len(gaps))
        for k in range(8):
            clearances = list(gaps)
            if k >= 4:
                clearances[low_gap] = rng.uniform(0.0015, 0.0065)
            stop_diameter = diameter * (0.8 if mixed and k in (3, 7) else 1.0)
            pool.append(
                prescription(
                    form,
                    focal,
                    stop_diameter,
                    rim,
                    [power * rng.uniform(0.990, 1.010) for power in powers],
                    [bend + rng.uniform(-0.025, 0.025) for bend in bends],
                    [thickness * rng.uniform(0.97, 1.03) for thickness in thicknesses],
                    clearances,
                )
            )
        # Specify a usable optical envelope from clean starter traces alone.
        # No simulated manufacturing outcome participates in this choice.
        nominal = [p for k, p in enumerate(pool) if not mixed or k not in (3, 7)]
        for angle in dict.fromkeys((field, 1)):
            scenario = (angle, 0.0, 0.065, 0.0, 0.14, 0.060, 0.60)
            template_brief = requirements(
                pool[0], PROFILES[profile], scenario, "calibration"
            )
            metrics = [
                measurements(p, template_brief, 256)["metrics"]["mtf"] for p in nominal
            ]
            targets = [
                0.68 * min(row[i]["mtf_fraction"] for row in metrics) for i in range(4)
            ]
            if all(
                target >= floor
                for target, floor in zip(targets, (0.35, 0.16, 0.18, 0.12), strict=True)
            ):
                break
        else:
            return [], [
                {
                    "design_index": index,
                    "form": form[0],
                    "reason": "nominal MTF design floor",
                }
            ]
        overrides = {
            "mtf_thresholds": [
                point.model_copy(update={"minimum_mtf_fraction": value})
                for point, value in zip(
                    template_brief.mtf_thresholds, targets, strict=True
                )
            ]
        }
        lineage = {"prescription": pool[0].model_dump(mode="json")}
        return prepare_group(
            (
                "train",
                0,
                index,
                scenario,
                [profile],
                protocol,
                root,
                source_key,
                False,
                lineage,
            ),
            candidates=pool,
            brief_overrides=overrides,
        )
    except (InvalidBuild, ValueError) as exc:
        return [], [{"design_index": index, "form": form[0], "reason": str(exc)}]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--groups", type=int, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--fields", nargs="+", type=int, default=(1, 3))
    args = parser.parse_args()
    if (
        not 0 <= args.start < 1000
        or not 0 < args.groups <= 1000 - args.start
        or args.workers < 1
    ):
        parser.error("invalid group range or worker count")
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    protocol = Protocol(pupil_samples=128, borderline_mtf=0.01, scoring_builds=16)
    source = provenance()
    source["generation_program_sha256"] = digest(Path(__file__).read_text())
    key = digest(source)
    tasks, rejected, references = [], [], {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [
            pool.submit(design_group, index, protocol, args.output, key, args.fields)
            for index in range(args.start, args.start + args.groups)
        ]
        for job in jobs:
            complete, skips = job.result()
            rejected.extend(skips)
            for task in complete:
                ancestry = task["candidates"][0]["prescription"]["ancestry"]
                if ancestry not in references and task["capability"]:
                    references[ancestry] = validate_prescription(
                        Lens.model_validate(task["candidates"][0]["prescription"]), 128
                    )
                write_envelope(
                    args.output / "tasks" / (task["task_id"] + ".json"), task, "task"
                )
                tasks.append(task)
    manifest = {
        "version": VERSION,
        "optics_version": OPTICS_VERSION,
        "protocol": protocol.model_dump(mode="json", exclude_none=True),
        "provenance": source,
        "runtime_seconds": time.perf_counter() - started,
        "attempted_groups": args.groups,
        "configuration": {"start": args.start, "fields_deg": list(args.fields)},
        "rejection_details": rejected,
        "independently_traced_reference_designs": references,
        "task_index": [
            {
                "id": t["task_id"],
                "split": "train",
                "group": t["group"],
                "capability": t["capability"],
                "reason": t["capability_rejection"],
                "families": t["construction"]["families"],
                "sha256": digest(t),
            }
            for t in tasks
        ],
    }
    write_envelope(args.output / "manifest.json", manifest, "manifest")
    print(
        f"{args.output}: {len(tasks)} new briefs, {len(rejected)} physical rejections"
    )


if __name__ == "__main__":
    for name in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    main()
