"""Prepare independent tolerance evidence and a supplementary optical panel."""

import argparse
import random
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import fields
from itertools import product
from pathlib import Path

import numpy as np

from lux_frontier.optical_engine import InvalidBuild
from lux_frontier.v2.benchmark import (
    Protocol,
    load_replay_details,
    prepare_group,
    provenance,
    requirements,
    validate_splits,
    write_envelope,
)
from lux_frontier.v2.grading import digest, load_envelope
from lux_frontier.v2.manufacturing import namespace, paired_yield
from lux_frontier.v2.optics import (
    PROFILES,
    Lens,
    Profile,
    Requirements,
    measurements,
    simulate_build,
)
from research.v26 import expand
from research.v26 import experiment as old

ROOT = Path("outputs/v30")
SEED = 301217
TRAIN_DRAWS = 32
DEV_DRAWS = 32
PANEL_QUALIFY_DRAWS = 16
PANEL_SCORE_DRAWS = 32
ALPHA = 0.05
# Separate glass sequences, powers, stop locations, seed and physical pools.
FORMS = (
    ("bk10-sf2", ("N-BK10", "N-SF2"), (1.42, -0.42), 2),
    ("lak8-sf11", ("N-LAK8", "N-SF11"), (1.55, -0.55), 2),
    ("sf4-sk2", ("N-SF4", "N-SK2"), (-0.40, 1.40), 4),
    ("sf1-k5", ("N-SF1", "N-K5"), (-0.36, 1.36), 4),
    ("sk16-sf8-bak2", ("N-SK16", "N-SF8", "N-BAK2"), (0.79, -0.43, 0.64), 3),
    ("sf15-sk5-bk10", ("N-SF15", "N-SK5", "N-BK10"), (-0.40, 0.73, 0.67), 4),
    ("lak9-ssk8-sf4", ("N-LAK9", "N-SSK8", "N-SF4"), (0.74, 0.65, -0.39), 2),
    ("fk5-sf2-sk11", ("N-FK5", "N-SF2", "N-SK11"), (0.72, -0.37, 0.65), 5),
)
POOLS_PER_FORM = 3
MIN_LINEAGES = 6


def feasible_ids(task):
    return [i for i in range(1, 9) if task["outcomes"][str(i)]["nominal_pass"]]


def yields(task, phase):
    return {g.starter_id: g.yield_fraction for g in old.graded(task, phase)}


def propose_tiers(task):
    scoring, construction = (yields(task, p) for p in ("training", "construction"))
    order = sorted(feasible_ids(task), key=lambda i: (scoring[i] + construction[i], i))
    choices = []
    for k in range(1, len(order)):
        low, high = order[:k], order[k:]
        gap = min(
            y[h] - y[l] for l, h in product(low, high) for y in (scoring, construction)
        )
        if gap >= 0.25:
            choices.append((gap, len(low) * len(high), low, high))
    return max(choices, default=None)


def builds(task, purpose, count):
    prefix = namespace(SEED, task["task_id"], f"v30-{purpose}", "paired")
    brief = Requirements.model_validate(task["brief"])
    profile = Profile(**{f.name: task["profile"][f.name] for f in fields(Profile)})
    result = {}
    for i in feasible_ids(task):
        design = Lens.model_validate(task["outcomes"][str(i)]["refined_prescription"])
        result[str(i)] = [
            simulate_build(
                design,
                brief,
                task["protocol"]["pupil_samples"],
                profile,
                [*prefix, j],
                borderline=task["protocol"]["borderline_mtf"],
            )["passed"]
            for j in range(count)
        ]
    return {"stream": prefix, "passes": result}


def paired(record, low, high):
    def rows(i):
        return [
            {"stream": [*record["stream"], j], "passed": passed}
            for j, passed in enumerate(record["passes"][str(i)])
        ]

    return paired_yield(rows(low), rows(high))


def means(record):
    return {int(i): float(np.mean(bits)) for i, bits in record["passes"].items()}


def replay(job):
    task, purpose, count = job
    return task["task_id"], builds(task, purpose, count)


def train_qualification(train, records):
    candidates = []
    for task in train:
        proposal = propose_tiers(task)
        if proposal is None:
            continue
        key = task["task_id"]
        archive_gap, _, low, high = proposal
        pairs = [paired(records[key], l, h) for l, h in product(low, high)]
        gap = min(p["difference_second_minus_first"] for p in pairs)
        # Intersection-union test: every cross-tier difference must be positive.
        p_value = max(p["exact_mcnemar_p"] for p in pairs) if gap >= 0.15 else 1.0
        candidates.append((p_value, key, archive_gap, gap, low, high))
    candidates.sort()
    cutoff = max(
        (
            p
            for j, (p, *_) in enumerate(candidates, 1)
            if p <= ALPHA * j / len(candidates)
        ),
        default=0.0,
    )
    return {
        key: {
            "low": low,
            "high": high,
            "historical_min_gap": archive_gap,
            "fresh_min_gap": gap,
            "p": p,
            "qualified": p <= cutoff,
        }
        for p, key, archive_gap, gap, low, high in candidates
    }


def panel_pool(job):
    form_index, index, protocol, root, source_key = job
    form = FORMS[form_index]
    rng = random.Random(digest([SEED, "supplementary optical pool", form_index, index]))
    _, glasses, template, _ = form
    profile = ("standard-adjusted", "standard-fixed")[(index + form_index) % 2]
    field = (1, 3)[index % 2]
    focal = rng.uniform(20, 34)
    diameter = focal / rng.uniform(7.0, 9.0)
    rim = diameter / 2 + 0.085 * focal
    powers = [p * rng.uniform(0.96, 1.04) for p in template]
    bends = [rng.uniform(0.37, 0.63) for _ in glasses]
    thicknesses = [rng.uniform(1.3, 2.1) * focal / 30 for _ in glasses]
    # Graded clearance challenge across the pool, with perturbations in all
    # prescriptions. The affected air gap also varies across pools.
    tight_gap = (form_index + index) % (len(glasses) - 1)
    margins = (0.002, 0.0035, 0.006, 0.010, 0.025, 0.06, 0.11, 0.16)
    try:
        starters = []
        for margin in margins:
            gaps = [rng.uniform(0.07, 0.15) for _ in glasses[1:]]
            gaps[tight_gap] = margin * rng.uniform(0.91, 1.09)
            starter = expand.prescription(
                form,
                focal,
                diameter * rng.uniform(0.985, 1.015),
                rim,
                [p * rng.uniform(0.992, 1.008) for p in powers],
                [bend + rng.uniform(-0.024, 0.024) for bend in bends],
                [t * rng.uniform(0.97, 1.03) for t in thicknesses],
                gaps,
            )
            starters.append(
                starter.model_copy(update={"ancestry": f"lux-v30-holdout:{form[0]}"})
            )
        scenario = (field, 0.0, 0.064, 0.0, 0.14, 0.065, 0.60)
        reference = starters[-1]
        brief = requirements(reference, PROFILES[profile], scenario, "calibration")
        clean = [measurements(s, brief, 256)["metrics"]["mtf"] for s in starters]
        minimums = [
            max(floor, 0.70 * min(values["mtf_fraction"] for values in rows))
            for floor, rows in zip(
                (0.34, 0.16, 0.18, 0.12), zip(*clean, strict=True), strict=True
            )
        ]
        overrides = {
            "mtf_thresholds": [
                point.model_copy(update={"minimum_mtf_fraction": value})
                for point, value in zip(brief.mtf_thresholds, minimums, strict=True)
            ]
        }
        tasks, rejected = prepare_group(
            (
                "development",
                0,
                index,
                scenario,
                [profile],
                protocol,
                root,
                source_key,
                False,
                {"prescription": reference.model_dump(mode="json")},
            ),
            candidates=starters,
            brief_overrides=overrides,
        )
        if not tasks:
            return {"form": form[0], "index": index, "rejected": rejected}
        (task,) = tasks
        if old.repeat_nominal(task) is None:
            return {
                "form": form[0],
                "index": index,
                "rejected": "nominal grid instability",
            }
        construction = yields(task, "construction")
        ids = feasible_ids(task)
        if len(ids) < 2:
            return {
                "form": form[0],
                "index": index,
                "rejected": "fewer than two feasible actions",
            }
        low, high = min(ids, key=construction.get), max(ids, key=construction.get)
        if construction[high] - construction[low] < 0.25:
            return {
                "form": form[0],
                "index": index,
                "rejected": "construction contrast",
            }
        details = load_replay_details(root / "manifest.json", task)
        draws = {str(i): details[str(i)]["builds"]["development"] for i in ids}
        stream = draws[str(low)][0]["stream"][:-1]
        for records in draws.values():
            if [row["stream"] for row in records] != [
                [*stream, j] for j in range(PANEL_QUALIFY_DRAWS)
            ]:
                raise ValueError("qualification streams are not paired")
        qualification = {
            "stream": stream,
            "passes": {
                i: [row["passed"] for row in records] for i, records in draws.items()
            },
        }
        pair = paired(qualification, low, high)
        if (
            pair["difference_second_minus_first"] < 0.25
            or pair["exact_mcnemar_p"] > ALPHA
        ):
            return {
                "form": form[0],
                "index": index,
                "rejected": "independent qualification",
                "pair": pair,
            }
        evidence = builds(task, "supplement-scoring", PANEL_SCORE_DRAWS)
        # Keep original narrow screening draws distinct from model scoring.
        for i in ids:
            outcome = task["outcomes"][str(i)]
            outcome["simulations"]["development"] = {
                "passed": sum(evidence["passes"][str(i)]),
                "tested": PANEL_SCORE_DRAWS,
            }
        # The archived replay payload contains the original, separate qualification
        # history. V3 scoring draws are stored with this task in its own envelope.
        return {
            "form": form[0],
            "index": index,
            "task": task,
            "high": high,
            "low": low,
            "qualification": qualification,
            "qualification_pair": pair,
            "scoring": evidence,
        }
    except (InvalidBuild, ValueError) as exc:
        return {"form": form[0], "index": index, "rejected": str(exc)}


def frozen_data():
    train, dev, protocol = old.data()
    frozen = load_envelope(old.v26 / "plan.json", "plan")
    for roster, key in ((train, "train_digests"), (dev, "dev_digests")):
        if sorted(map(digest, roster)) != sorted(frozen[key]):
            raise ValueError("V2.6 roster changed")
    return train, dev, protocol


def verify_draws(task, record, stream, count):
    if record["stream"] != stream or set(record["passes"]) != {
        str(i) for i in feasible_ids(task)
    }:
        raise ValueError("incorrect tolerance stream or action roster")
    if any(
        len(bits) != count or any(type(bit) is not bool for bit in bits)
        for bits in record["passes"].values()
    ):
        raise ValueError("invalid tolerance build records")


def check_evidence(train, dev, evidence):
    if (
        evidence["seed"] != SEED
        or evidence["train"] != digest(train)
        or evidence["development"] != digest(dev)
    ):
        raise ValueError("optical evidence does not match the historical rosters")
    specs = (
        (
            [t for t in train if propose_tiers(t)],
            "training_draws",
            "training-replication",
            TRAIN_DRAWS,
        ),
        (dev, "development_draws", "development-audit", DEV_DRAWS),
    )
    for tasks, collection, purpose, count in specs:
        records = evidence[collection]
        if set(records) != {t["task_id"] for t in tasks}:
            raise ValueError("tolerance evidence is incomplete")
        for task in tasks:
            key = task["task_id"]
            verify_draws(
                task,
                records[key],
                namespace(SEED, key, f"v30-{purpose}", "paired"),
                count,
            )
    attempts = {(r["form"], r["index"]) for r in evidence["panel"]}
    if len(evidence["panel"]) != len(attempts) or attempts != set(
        product((form[0] for form in FORMS), range(POOLS_PER_FORM))
    ):
        raise ValueError("supplement attempt set changed")
    panel = []
    for r in evidence["panel"]:
        if "task" not in r:
            continue
        task, low, high = r["task"], r["low"], r["high"]
        if task["split"] != "development":
            raise ValueError("invalid supplemental split")
        expected_qualifying = [SEED, int(digest([task["group"], "errors"])[:8], 16), 3]
        verify_draws(task, r["qualification"], expected_qualifying, PANEL_QUALIFY_DRAWS)
        verify_draws(
            task,
            r["scoring"],
            namespace(SEED, task["task_id"], "v30-supplement-scoring", "paired"),
            PANEL_SCORE_DRAWS,
        )
        check = paired(r["qualification"], low, high)
        if (
            check != r["qualification_pair"]
            or check["difference_second_minus_first"] < 0.25
            or check["exact_mcnemar_p"] > ALPHA
        ):
            raise ValueError("supplement pair did not qualify")
        for i in feasible_ids(task):
            cached = task["outcomes"][str(i)]["simulations"]["development"]
            if cached != {
                "passed": sum(r["scoring"]["passes"][str(i)]),
                "tested": PANEL_SCORE_DRAWS,
            }:
                raise ValueError("supplement scoring differs from paired draws")
        panel.append(task)
    if len({old.p["ancestry"](t) for t in panel}) < MIN_LINEAGES:
        raise ValueError(
            "supplement contains fewer than six qualified optical lineages"
        )
    validate_splits(train + dev + [dict(t, split="supplement") for t in panel])
    if evidence["tiers"] != train_qualification(train, evidence["training_draws"]):
        raise ValueError("training tiers do not match qualified evidence")
    return panel


def prepare(workers):
    ROOT.mkdir(parents=True, exist_ok=True)
    destination = ROOT / "evidence.json"
    if destination.exists():
        raise ValueError("frozen V3 evidence already exists")
    train, dev, original = frozen_data()
    protocol = Protocol.model_validate({**original, "seed": SEED})
    source_key = digest(provenance())
    replay_jobs = [
        (t, "training-replication", TRAIN_DRAWS) for t in train if propose_tiers(t)
    ] + [(t, "development-audit", DEV_DRAWS) for t in dev]
    panel_jobs = [
        (form, index, protocol, ROOT / "supplement-optics", source_key)
        for index in range(POOLS_PER_FORM)
        for form in range(len(FORMS))
    ]
    version = digest([source_key, Path(__file__).read_text()])
    with ProcessPoolExecutor(max_workers=workers) as pool:
        queued, completed = {}, {}
        for fn, jobs in ((panel_pool, panel_jobs), (replay, replay_jobs)):
            for index, job in enumerate(jobs):
                key = (fn.__name__, index)
                destination_job = (
                    ROOT / "offline-cache" / version / f"{key[0]}-{index}.json"
                )
                if destination_job.exists():
                    completed[key] = load_envelope(destination_job, "result")
                else:
                    queued[pool.submit(fn, job)] = (key, destination_job)
        for future in as_completed(queued):
            key, destination_job = queued[future]
            row = future.result()
            write_envelope(destination_job, row, "result")
            completed[key] = row
            if key[0] == panel_pool.__name__:
                print(
                    row["form"],
                    row["index"],
                    "retained" if "task" in row else row["rejected"],
                    flush=True,
                )
            elif len(completed) % 10 == 0:
                print(
                    f"Offline optics {len(completed)}/{len(panel_jobs) + len(replay_jobs)} jobs",
                    flush=True,
                )
        panel = [completed[panel_pool.__name__, i] for i in range(len(panel_jobs))]
        records = dict(completed[replay.__name__, i] for i in range(len(replay_jobs)))
    train_records = {
        t["task_id"]: records[t["task_id"]] for t in train if t["task_id"] in records
    }
    evidence = {
        "seed": SEED,
        "source": source_key,
        "train": digest(train),
        "development": digest(dev),
        "training_draws": train_records,
        "development_draws": {t["task_id"]: records[t["task_id"]] for t in dev},
        "tiers": train_qualification(train, train_records),
        "panel": panel,
    }
    retained = check_evidence(train, dev, evidence)
    print(
        f"Retained {len(retained)} supplemental briefs and {sum(r['qualified'] for r in evidence['tiers'].values())} training tiers"
    )
    write_envelope(destination, evidence, "evidence")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    prepare(args.workers)
