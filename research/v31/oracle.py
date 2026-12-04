"""Development-only pool-size and refinement-budget sensitivity."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import fields
from functools import cache
from itertools import product
from statistics import mean

from lux_frontier.optical_engine import InvalidBuild
from lux_frontier.v2.benchmark import Protocol, candidate_pool, refine
from lux_frontier.v2.grading import digest, load_envelope
from lux_frontier.v2.optics import Lens, Profile, Requirements, simulate_build
from research.v31.freeze import write_once
from research.v31.lineages import archived_development
from research.v31.optics import ROOT, SEED


def baselines(prescriptions):
    return [
        Lens.model_validate(c["prescription"])
        for c in sorted(prescriptions, key=lambda c: c["identity"])
    ]


def variants(task, starters):
    anchor = starters[0]
    candidates = list(starters)
    known = {digest(p.model_dump(mode="json")) for p in candidates}
    prefix = int(digest([task["group"], "alternate pool"])[:8], 16)
    for attempt in range(10):
        pool = candidate_pool(
            anchor, SEED, prefix + attempt, contrast=bool(attempt % 2)
        )
        for p in pool:
            key = digest(p.model_dump(mode="json"))
            if key not in known:
                known.add(key)
                candidates.append(p)
                if len(candidates) == 24:
                    return candidates
    raise ValueError(f"could not form expanded pool for {task['group']}")


def oracle_group(tasks):
    first = tasks[0]
    original = baselines(first["candidates"])
    canonical = sorted(first["candidates"], key=lambda c: c["identity"])
    pool = variants(first, original)
    br = Requirements.model_validate(first["brief"])
    protocol = Protocol.model_validate(first["protocol"]).model_copy(
        update={"evaluations": 49}
    )
    fits = {25: {}, 49: {}}
    for index, p in enumerate(pool):
        try:
            result = refine(p, br, protocol)
        except InvalidBuild:
            continue
        for trials, actions in fits.items():
            best = min(
                (r for r in result["trajectory"][:trials] if r["measured"] is not None),
                key=lambda r: (bool(r["failures"]), r["score"]),
            )
            if index < 8 and trials == 25:
                archived = first["outcomes"][str(canonical[index]["id"])]
                if (best["score"], not best["failures"]) != (
                    archived["objective"],
                    archived["nominal_pass"],
                ):
                    raise ValueError(
                        f"25-trial replay disagreed with {first['task_id']}"
                    )
            if not best["failures"]:
                actions[index] = Lens.model_validate(best["prescription"])
    rows = []
    for task in tasks:
        brief = Requirements.model_validate(task["brief"])
        profile = Profile(**{f.name: task["profile"][f.name] for f in fields(Profile)})
        namespace = [SEED, int(digest(["local oracle", task["group"]])[:8], 16)]
        yields = {}

        designs = {
            digest(p.model_dump(mode="json")): p
            for actions in fits.values()
            for p in actions.values()
        }

        @cache
        def run(
            design,
            phase,
            count,
            brief=brief,
            profile=profile,
            namespace=namespace,
            designs=designs,
        ):
            p = designs[design]
            return mean(
                simulate_build(
                    p, brief, 128, profile, [*namespace, phase, i], borderline=0.01
                )["passed"]
                for i in range(count)
            )

        for trials, budget in product((25, 49), (8, 24)):
            if trials not in yields:
                yields[trials] = {
                    i: run(digest(p.model_dump(mode="json")), 1, 32)
                    for i, p in fits[trials].items()
                }
            eligible = {i: y for i, y in yields[trials].items() if i < budget}
            pick = max(eligible, key=lambda i: (eligible[i], -i), default=None)
            tested = (
                run(digest(fits[trials][pick].model_dump(mode="json")), 2, 128)
                if pick is not None
                else 0.0
            )
            rows.append(
                {
                    "task": task["task_id"],
                    "pool": budget,
                    "trials": trials,
                    "nominal_actions": len(eligible),
                    "chosen": pick,
                    "selection_oracle": max(eligible.values(), default=0.0),
                    "fresh_winner_yield": tested,
                    "fresh_winner_pass": tested >= 0.625,
                }
            )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--wide-gap-only", action="store_true")
    args = parser.parse_args()
    legacy, _ = archived_development()
    if args.wide_gap_only:
        legacy = [
            t
            for t in legacy
            if t["candidates"][0]["prescription"]["ancestry"] == "TOA-type:wide-gap-ED"
        ]
    # Use cached fits across profile siblings only when physical constraints and
    # starter order are identical. Group IDs alone are insufficient.
    groups = defaultdict(list)
    for task in legacy:
        physical = {
            k: v
            for k, v in task["brief"].items()
            if k not in ("brief_id", "manufacturing_tolerance_profile_ref")
        }
        starter_order = [
            digest(p.model_dump(mode="json")) for p in baselines(task["candidates"])
        ]
        groups[digest([physical, starter_order])].append(task)
    cache = ROOT / "oracle"
    cache.mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {}
        for key, tasks in groups.items():
            path = cache / (key + ".json")
            if path.exists():
                rows.extend(load_envelope(path, "oracle"))
            else:
                futures[pool.submit(oracle_group, tasks)] = path
        for i, job in enumerate(as_completed(futures), 1):
            result = job.result()
            write_once(futures[job], result, "oracle")
            rows.extend(result)
            print(f"development oracle {i}/{len(futures)}", flush=True)
    result = {
        f"{size}/{trials}": {
            field: mean(
                r[field] for r in rows if r["pool"] == size and r["trials"] == trials
            )
            for field in (
                "nominal_actions",
                "selection_oracle",
                "fresh_winner_yield",
                "fresh_winner_pass",
            )
        }
        for size, trials in product((8, 24), (25, 49))
    }
    write_once(
        ROOT
        / (
            "legacy-oracle-wide-gap.json"
            if args.wide_gap_only
            else "legacy-oracle-sensitivity.json"
        ),
        {
            "results": result,
            "rows": sorted(rows, key=lambda r: (r["task"], r["pool"], r["trials"])),
        },
        "oracle",
    )
    print(result)


if __name__ == "__main__":
    main()
