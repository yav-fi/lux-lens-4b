"""Manufacturing-contrast curriculum and archived evaluation decomposition."""

import argparse
import json
import random
import runpy
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
from statistics import mean, median

from lux_frontier.optical_engine import InvalidBuild
from lux_frontier.v2.benchmark import (
    load_replay_details,
    load_tasks,
    validate_splits,
    write_envelope,
    write_json,
)
from lux_frontier.v2.grading import digest, grade, load_envelope, submit
from lux_frontier.v2.optics import Lens, Requirements, failures, measurements

p = runpy.run_path("research/matched40/pilot.py")
v25 = Path("outputs/v25/matched40")
v26 = Path("outputs/v26/expanded")
registry = v26 / "expanded-data.json"
settings_v25 = p["settings"]
legacy_data = p["data"]
classes = ("pure", "mixed", "bridge")
arms = ("untouched", *p["ARMS"])
mix = (2, 3, 3)
max_rounds = 60
optimizer_milestones = (30, 36)


def graded(task, phase):
    return [grade(task, submit(i), phase=phase) for i in range(1, 9)]


def contrasts(task, phase):
    scored, construction = graded(task, phase), graded(task, "construction")
    pairs = []
    for i, j in combinations(range(8), 2):
        if not (scored[i].nominal_pass and scored[j].nominal_pass):
            continue
        high, low = sorted((i, j), key=lambda idx: -scored[idx].yield_fraction)
        strong = all(
            g[high].yield_fraction - g[low].yield_fraction >= 0.25
            for g in (scored, construction)
        )
        if strong:
            pairs.append(
                {
                    "high": high + 1,
                    "low": low + 1,
                    "validation_gap": scored[high].yield_fraction
                    - scored[low].yield_fraction,
                    "construction_gap": construction[high].yield_fraction
                    - construction[low].yield_fraction,
                    "straddles_in_both": all(
                        g[low].yield_fraction
                        < task["yield_target"]
                        <= g[high].yield_fraction
                        for g in (scored, construction)
                    ),
                }
            )
    return pairs


def category(task):
    count = sum(g.nominal_pass for g in graded(task, "training"))
    return (
        ("pure" if count == 8 else "mixed")
        if contrasts(task, "training")
        else ("bridge" if 0 < count < 8 else "unused")
    )


def physical_key(candidate):
    design = candidate["prescription"]
    scale = design["sensor_z_mm"]
    geometry = [
        *design["radii_mm"],
        *design["spacings_mm"],
        *design["clear_semidiameters_mm"],
        design["stop_diameter_mm"],
    ]
    return digest(
        [
            design["stop_surface"],
            design["glasses"],
            [round(v / scale, 7) for v in geometry],
        ]
    )


def repeat_nominal(task):
    brief = Requirements.model_validate(task["brief"])
    deltas = []
    for row in task["outcomes"].values():
        try:
            high = measurements(
                Lens.model_validate(row["refined_prescription"]), brief, 256
            )
        except InvalidBuild:
            return None
        if (not failures(high, brief)) != row["nominal_pass"]:
            return None
        deltas.extend(
            abs(a["mtf_fraction"] - b["mtf_fraction"])
            for a, b in zip(
                high["metrics"]["mtf"], row["final"]["metrics"]["mtf"], strict=True
            )
        )
    return max(deltas)


def qualify(sources, workers):
    p["require"](not registry.exists(), "expansion registry already frozen")
    old, dev, protocol = legacy_data()
    existing = {physical_key(c) for t in old + dev for c in t["candidates"]}
    records, rejected, groups, specs, streams = {}, {}, set(), set(), set()
    seen, candidates = set(), []
    for source in sources:
        manifest = load_envelope(source, "manifest")
        p["require"](
            manifest["protocol"] == protocol
            and all(r["split"] == "train" for r in manifest["task_index"]),
            "expansion manifest must be train-only and use the frozen protocol",
        )
        for task in load_tasks(source, split="train"):
            task_id = task["task_id"]
            p["require"](task_id not in seen, "overlapping expansion source")
            seen.add(task_id)
            pairs = contrasts(task, "training")
            straddling = [pair for pair in pairs if pair["straddles_in_both"]]
            if task["capability"] and straddling:
                candidates.append((task, source, pairs, straddling))
            else:
                rejected[task_id] = (
                    "no replicated threshold-straddling contrast with reward spread"
                )
    with ProcessPoolExecutor(max_workers=workers) as pool:
        deltas = pool.map(repeat_nominal, (item[0] for item in candidates))
        for (task, source, pairs, straddling), delta in zip(
            candidates, deltas, strict=True
        ):
            task_id = task["task_id"]
            if delta is None:
                rejected[task_id] = "nominal feasibility changed at 256 samples"
                continue
            keys = {physical_key(c) for c in task["candidates"]}
            spec = digest(
                {
                    k: v
                    for k, v in task["brief"].items()
                    if k not in {"brief_id", "manufacturing_tolerance_profile_ref"}
                }
            )
            stream = int(digest([task["group"], "errors"])[:8], 16)
            p["require"](
                len(keys) == 8
                and not keys & existing
                and task["group"] not in groups
                and spec not in specs
                and stream not in streams,
                "duplicate physical design, brief or draw stream in the expansion",
            )
            check_streams(task, source, pairs)
            groups.add(task["group"])
            specs.add(spec)
            streams.add(stream)
            existing.update(keys)
            records[task_id] = {
                "source": str(source),
                "sha256": digest(task),
                "category": category(task),
                "ancestry": p["ancestry"](task),
                "max_nominal_mtf_delta_256": delta,
                "strongest_replicated_yield_gap": max(
                    min(pair["validation_gap"], pair["construction_gap"])
                    for pair in straddling
                ),
            }
    prior = sum(bool(contrasts(t, "training")) for t in old)
    summary = {
        "legacy_qualified": len(old),
        "legacy_contrasts": prior,
        "new_contrasts": len(records),
        "new_by_category": dict(Counter(r["category"] for r in records.values())),
        "new_by_ancestry": dict(Counter(r["ancestry"] for r in records.values())),
        "new_physical_prescriptions": 8 * len(records),
        "max_nominal_mtf_delta_256": max(
            (r["max_nominal_mtf_delta_256"] for r in records.values()), default=None
        ),
        "median_strongest_replicated_yield_gap": median(
            [r["strongest_replicated_yield_gap"] for r in records.values()]
        )
        if records
        else None,
    }
    print(summary)
    p["require"](
        len(records) >= 2 * prior,
        "need more physically independent replicated contrasts before freezing",
    )
    write_envelope(
        registry,
        {
            "records": records,
            "rejected": rejected,
            "summary": summary,
            "sources": [str(s) for s in sources],
        },
        "expansion",
    )


def data():
    train, dev, protocol = legacy_data()
    expansion = load_envelope(registry, "expansion")
    records = expansion["records"]
    extra = [
        t
        for source in expansion["sources"]
        for t in load_tasks(source, split="train")
        if t["task_id"] in records
    ]
    p["require"](
        len(extra) == len(records)
        and all(digest(t) == records[t["task_id"]]["sha256"] for t in extra),
        "qualified expansion differs from frozen records",
    )
    validate_splits(train + extra + dev)
    return train + extra, dev, protocol


def check_streams(task, source, pairs, phase="training"):
    replay = load_replay_details(source, task)
    for pair in pairs:
        high, low = pair["high"], pair["low"]
        p["require"](
            grade(task, submit(high), phase=phase, mode="nominal").reward
            == grade(task, submit(low), phase=phase, mode="nominal").reward
            and grade(task, submit(high), phase=phase).reward
            - grade(task, submit(low), phase=phase).reward
            >= 0.10,
            "manufacturing contrast cannot distinguish the two rewards at the admission threshold",
        )
        streams = []
        for split in ("construction", phase):
            draws = [replay[str(i)]["builds"][split] for i in (high, low)]
            a, b = [[tuple(row["stream"]) for row in group] for group in draws]
            p["require"](
                a == b and len(a) == len(set(a)), "invalid paired manufacturing draws"
            )
            for i, group in zip((high, low), draws, strict=True):
                frozen = task["outcomes"][str(i)]["simulations"][split]
                p["require"](
                    len(group) == frozen["tested"]
                    and sum(r["passed"] for r in group) == frozen["passed"],
                    "draws differ from graded manufacturing labels",
                )
            streams.append(set(a))
        p["require"](
            streams[0].isdisjoint(streams[1]),
            "manufacturing validation reused construction draws",
        )


def settings():
    s, sample = settings_v25()
    return s.model_copy(
        update={
            "steps": max_rounds,
            "checkpoint_every": 12,
            "eval_every": 12,
            "group_size": 12,
            "temperature": 1.50,
            "max_prompt_tokens": 3200,
            "max_completions": 6400,
            "budget_usd": 36.0,
        }
    ), sample


def exploration_schedule(s):
    # Interleave temperatures within a round so both can contribute before
    # the four-group admission limit. Later rounds retain the cooler lane.
    phases = ((1.40, 1.65), (1.50, 1.70), (1.55, 1.75))
    return [
        [phases[step // 20][(step + i) % 2] for i in range(s.max_attempts_per_step)]
        for step in range(s.steps)
    ]


def schedule_plan(train, s):
    pools = {k: [] for k in classes}
    for t in train:
        k = category(t)
        if k in pools:
            pools[k].append(t)
    rng = random.Random(s.seed)
    early, seen = Counter(), Counter()
    pending = {k: [] for k in classes}
    steps = []
    for step in range(s.steps):
        pool = []
        lineages = Counter()
        for k, number in zip(classes, mix, strict=True):
            for _ in range(number):
                q = pending[k]
                if not q:
                    q.extend(pools[k])
                    rng.shuffle(q)
                    q.sort(
                        key=lambda t: (
                            t in pool,
                            early[t["task_id"]],
                            seen[t["task_id"]],
                        )
                    )
                available = [i for i, t in enumerate(q) if t not in pool]
                i = min(available, key=lambda i: (lineages[p["ancestry"](q[i])], i))
                task = q.pop(i)
                pool.append(task)
                lineages[p["ancestry"](task)] += 1
        orders = []
        types = {t["task_id"]: category(t) for t in pool}
        for _ in range(24):
            rng.shuffle(pool)
            chosen = p["rl"].schedule(
                pool, s.mixture, [], seed=s.seed, step=step, attempts=8
            )[0]
            ids = [[t["task_id"], f] for t, f in chosen]
            first = [i for i, _ in ids[:4]]
            objective = (
                2 <= sum(types[i] != "bridge" for i in first) <= 3,
                any(types[i] == "pure" for i in first),
                sum(early[i] == 0 for i in first),
                -sum(early[i] for i in first),
            )
            orders.append((objective, [t["task_id"] for t in pool], ids))
        _, ids, order = max(orders, key=lambda r: r[0])
        early.update(i for i, _ in order[:4])
        seen.update(i for i, _ in order)
        steps.append({"pool": ids, "order": order})
    return steps, early, seen


def coverage_sensitivity(tasks, types, schedule):
    rng = random.Random(17291)
    results = {}
    for arm in ("yield", "nominal", "random"):
        by_rate = {}
        for rate in (0.10, 0.15, 0.20):
            simulations = []
            for _ in range(500):
                updates, used = 0, set()
                for round_ in schedule:
                    eligible = [
                        i
                        for i, _ in round_["order"]
                        if (arm != "nominal" or types[i] != "pure")
                        and rng.random() < rate
                    ]
                    if eligible:
                        updates += 1
                        used.update(eligible[:4])
                    if updates == max(optimizer_milestones):
                        break
                ancestries = {p["ancestry"](tasks[i]) for i in used}
                simulations.append(
                    (
                        updates,
                        len(used),
                        sum(
                            p["ancestry"](tasks[i]).startswith("lux-v26-independent:")
                            for i in used
                        ),
                        len(ancestries),
                    )
                )
            by_rate[str(rate)] = {
                "mean_updates": mean(r[0] for r in simulations),
                "share_reaching_30": mean(r[0] >= 30 for r in simulations),
                "share_reaching_36": mean(r[0] >= 36 for r in simulations),
                "mean_distinct_briefs": mean(r[1] for r in simulations),
                "mean_new_briefs": mean(r[2] for r in simulations),
                "mean_ancestries": mean(r[3] for r in simulations),
            }
        results[arm] = by_rate
    return {
        "assumption": "Independent group eligibility at the stated rate across eligible strata; nominal pure groups cannot contribute. Scenario model, no prior credit for hotter sampling.",
        "by_arm": results,
    }


def schedule_summary(train, schedule):
    tasks = {t["task_id"]: t for t in train}
    used = [i for step in schedule for i, _ in step["order"]]
    expansion = load_envelope(registry, "expansion")
    p["require"](
        set(expansion["records"]) <= set(used),
        "a qualified new brief is missing from training",
    )
    types = {i: category(t) for i, t in tasks.items()}
    source_by_id = {
        row["id"]: source
        for source in (
            *p["SOURCES"],
            *map(Path, expansion["sources"]),
        )
        for row in load_envelope(source, "manifest")["task_index"]
        if row["split"] == "train"
    }
    contrast_pairs = {
        i: contrasts(tasks[i], "training") for i in set(used) if types[i] != "bridge"
    }
    for i, pairs in contrast_pairs.items():
        check_streams(tasks[i], source_by_id[i], pairs)
    for step in schedule:
        p["require"](
            Counter(types[i] for i, _ in step["order"])
            == dict(zip(classes, mix, strict=True)),
            "manufacturing exposure mix changed",
        )
    return {
        "expansion": expansion["summary"],
        "contrast_definition": "same nominally feasible ordered pair with a >=.25 yield gap in both streams",
        "available_by_category": dict(Counter(types.values())),
        "attempts_by_category": dict(Counter(types[i] for i in used)),
        "distinct_attempted": len(set(used)),
        "distinct_through_round_36": len(
            {i for step in schedule[:36] for i, _ in step["order"]}
        ),
        "new_distinct_through_round_36": len(
            {i for step in schedule[:36] for i, _ in step["order"]}
            & expansion["records"].keys()
        ),
        "gradient_coverage_sensitivity": coverage_sensitivity(tasks, types, schedule),
        "distinct_contrast_physical_groups": len(
            {tasks[i]["group"] for i in contrast_pairs}
        ),
        "contrast_briefs_by_ancestry": dict(
            Counter(p["ancestry"](tasks[i]) for i in sorted(contrast_pairs))
        ),
        "replicated_pairs": sum(map(len, contrast_pairs.values())),
        "replicated_pairs_straddling_target": sum(
            pair["straddles_in_both"]
            for pairs in contrast_pairs.values()
            for pair in pairs
        ),
    }


def summarize_selection(data):
    total = len(data)
    nominal_mass = sum(r[0] for r in data)
    return {
        "rows": total,
        "nominal": nominal_mass / total,
        "yield_unconditional": mean(r[1] for r in data),
        "yield_given_nominal": sum(r[1] for r in data) / nominal_mass
        if nominal_mass
        else None,
        "within_brief_nominal_yield": mean(r[1] / r[0] for r in data)
        if all(r[0] for r in data)
        else None,
        "best_nominal_regret_pooled": sum(r[0] * r[3] - r[1] for r in data)
        / nominal_mass
        if nominal_mass
        else None,
        "final_pass": mean(r[2] for r in data),
    }


def gradient_contrasts(training, groups, steps):
    pairs = {
        i: [{r["high"], r["low"]} for r in contrasts(t, "training")]
        for i, t in training.items()
    }
    exposed, contributing = [], []
    for group in groups:
        task = group["task_id"]
        if pairs[task]:
            valid = {
                c["grade"]["starter_id"]
                for c in group["completions"]
                if c["grade"]["error"] is None
            }
            if any(pair <= valid for pair in pairs[task]):
                exposed.append(task)
                if group["accepted_for_update"] and steps[group["step"]]["updated"]:
                    contributing.append(task)
    return {
        "groups_sampling_both": len(exposed),
        "updated_groups_sampling_both": len(contributing),
        "distinct_updated_briefs_by_ancestry": dict(
            Counter(p["ancestry"](training[i]) for i in sorted(set(contributing)))
        ),
    }


def learning_signal(training, arm, steps, groups, boundaries):
    """Summarize observed choices and advantage-bearing examples from saved ledgers."""
    strata = defaultdict(Counter)
    pure_pools, pure_designs = defaultdict(set), defaultdict(set)
    observed = {g["task_id"] for block in groups.values() for g in block}
    briefs = {
        i: (
            category(training[i]),
            [{r["high"], r["low"]} for r in contrasts(training[i], "training")],
        )
        for i in observed
    }
    start = 1
    for end in boundaries:
        for step in range(start, end + 1):
            for g in groups.get(step, ()):
                task_id = g["task_id"]
                kind, pairs = briefs[task_id]
                valid = [c for c in g["completions"] if c["grade"]["error"] is None]
                ids = {c["grade"]["starter_id"] for c in valid}
                paired = set().union(*(pair for pair in pairs if pair <= ids))
                has_nominal_contrast = (
                    len({c["grade"]["nominal_pass"] for c in valid}) == 2
                )
                updated = steps.get(step, {}).get("updated", False)
                active = (
                    [c for c in valid if c["advantage"]]
                    if updated and g["accepted_for_update"]
                    else []
                )
                pair_ids = paired & {c["grade"]["starter_id"] for c in active}
                designs = set()
                if kind == "pure" and pair_ids:
                    designs = {
                        digest(
                            {
                                k: v
                                for k, v in c["prescription"].items()
                                if k
                                not in {
                                    "ancestry",
                                    "fields_deg",
                                    "wavelengths_um",
                                    "primary_wavelength_um",
                                }
                            }
                        )
                        for c in training[task_id]["candidates"]
                        if c["id"] in pair_ids
                    }
                temp = g["temperature"]
                period = (start, end)
                for key in (
                    (None, None, None),
                    (temp, None, None),
                    (None, kind, None),
                    (None, None, period),
                    (temp, kind, period),
                ):
                    count = strata[key]
                    count["attempted_groups"] += 1
                    count["replicated_pair_sampled"] += bool(paired)
                    count["nonzero_groups"] += bool(active)
                    count["replicated_pair_sampled_nonzero_group"] += bool(
                        paired and active
                    )
                    count["replicated_pair_member_nonzero"] += bool(pair_ids)
                    count["pure_contrast_nonzero_groups"] += kind == "pure" and bool(
                        pair_ids
                    )
                    count["manufacturing_reward_groups"] += arm == "yield" and bool(
                        pair_ids
                    )
                    count["nominal_feasibility_reward_groups"] += (
                        arm != "random" and has_nominal_contrast and bool(active)
                    )
                    if active:
                        exposure = (
                            ("both" if has_nominal_contrast else "manufacturing_only")
                            if pair_ids
                            else ("nominal_only" if has_nominal_contrast else "neither")
                        )
                        count[f"groups_{exposure}"] += 1
                        count["nonzero_examples"] += len(active)
                        count["nonzero_replicated_pair_examples"] += sum(
                            c["grade"]["starter_id"] in pair_ids for c in active
                        )
                        count["nonzero_nominal_contrast_examples"] += (
                            len(active) if has_nominal_contrast else 0
                        )
                    if designs:
                        pure_pools[key].add(training[task_id]["group"])
                        pure_designs[key].update(designs)
        start = end + 1

    def summarize(key):
        c = strata[key]
        n = c["nonzero_groups"]
        exposure = {
            label: c[f"groups_{label}"]
            for label in ("manufacturing_only", "nominal_only", "both", "neither")
        }
        return {
            **{
                name: c[name]
                for name in (
                    "attempted_groups",
                    "replicated_pair_sampled",
                    "nonzero_groups",
                    "replicated_pair_sampled_nonzero_group",
                    "replicated_pair_member_nonzero",
                    "pure_contrast_nonzero_groups",
                    "manufacturing_reward_groups",
                    "nominal_feasibility_reward_groups",
                    "nonzero_examples",
                    "nonzero_replicated_pair_examples",
                    "nonzero_nominal_contrast_examples",
                )
            },
            "distinct_pure_physical_pools": len(pure_pools[key]),
            "distinct_pure_prescriptions_with_nonzero_advantage": len(
                pure_designs[key]
            ),
            "nonzero_groups_by_exposure": exposure,
            "nonzero_group_share_by_exposure": {
                label: count / n if n else None for label, count in exposure.items()
            },
        }

    total = summarize((None, None, None))
    return {
        "total": total,
        "breakdown": [
            {
                "temperature": temp,
                "category": kind,
                "checkpoint_interval": period,
                **summarize((temp, kind, period)),
            }
            for temp, kind, period in strata
            if (temp, kind, period) != (None, None, None)
        ],
    }


def signal_report(training, selected_arms, *, shared_updates=None):
    report = {}
    for arm in selected_arms:
        records, checkpoints, _, steps, groups = p["retained"](arm, include_groups=True)
        if shared_updates is not None:
            (cutoff,) = [
                i
                for i, c in checkpoints.items()
                if c.get("optimizer_milestone") == shared_updates
            ]
            p["require"](
                sum(r["updated"] for i, r in steps.items() if i <= cutoff)
                == shared_updates,
                "retained updates differ from the selected checkpoint",
            )
        else:
            cutoff = max(groups, default=0)
        boundaries = [*range(12, cutoff, 12), cutoff] if cutoff else []
        if shared_updates is None and boundaries:
            # Keep the regular interval label stable while its current round is in progress.
            boundaries[-1] = ((cutoff + 11) // 12) * 12
        groups = {i: block for i, block in groups.items() if i <= cutoff}
        report[arm] = {
            "status": records[-1][1]["status"] if records else "unstarted",
            "through_round": cutoff,
            "confirmed_optimizer_updates": sum(
                r["updated"] for i, r in steps.items() if i <= cutoff
            ),
            **learning_signal(training, arm, steps, groups, boundaries),
        }
    return report


def analyze(root):
    dev = load_tasks(p["DEV"], split="development")
    report = p["read"](root / "report.json")
    by_id = {t["task_id"]: t for t in dev}
    selected = {t["task_id"]: contrasts(t, "development") for t in dev}
    for i, pairs in selected.items():
        if pairs:
            check_streams(by_id[i], p["DEV"], pairs, phase="development")
    subsets = {
        "overall": set(by_id),
        "replicated_contrast": {i for i, pairs in selected.items() if pairs},
    }
    fixed, sampled, attribution, contrast_briefs = {}, {}, {}, {}
    for subset, ids in subsets.items():
        f, s = {}, {}
        for arm in arms:
            raw = p["rows"](
                p["BASE_FIXED"]
                if arm == "untouched"
                else root / "evaluation" / f"fixed-{arm}" / "full-logprobs.jsonl"
            )
            scored = {}
            for row in raw:
                i = row["task"]
                if row["policy"] != arm or i not in ids:
                    continue
                g = graded(by_id[i], "development")
                prob = row["by_form"]["two_forms"]["normalized_choice_probabilities"]
                scored[i, row["order"]] = (
                    sum(w * x.nominal_pass for w, x in zip(prob, g, strict=True)),
                    sum(w * x.yield_fraction for w, x in zip(prob, g, strict=True)),
                    sum(w * x.final_pass for w, x in zip(prob, g, strict=True)),
                    max(x.yield_fraction for x in g if x.nominal_pass),
                )
            f[arm] = scored
            s[arm] = [
                (
                    r["nominal_pass"],
                    r["yield_fraction"],
                    r["final_pass"],
                    max(
                        g.yield_fraction
                        for g in graded(by_id[i], "development")
                        if g.nominal_pass
                    ),
                )
                for i in sorted(ids)
                for r in report["unrestricted"]["task_results"][i][arm]["attempts"]
            ]
        fixed[subset] = {a: summarize_selection(v.values()) for a, v in f.items()}
        sampled[subset] = {a: summarize_selection(v) for a, v in s.items()}
        if subset == "replicated_contrast":
            contrast_briefs = {
                i: {
                    a: summarize_selection(
                        [r for (task, _), r in v.items() if task == i]
                    )
                    for a, v in f.items()
                }
                for i in sorted(ids)
            }
        attribution[subset] = {}
        for arm in p["ARMS"]:
            a, b = f["untouched"], f[arm]
            feasibility = (
                mean(
                    (b[i][0] - a[i][0]) * (b[i][1] / b[i][0] + a[i][1] / a[i][0]) / 2
                    for i in a
                )
                if all(a[i][0] and b[i][0] for i in a)
                else None
            )
            delta = mean(b[i][1] - a[i][1] for i in a)
            attribution[subset][arm] = {
                "total": delta,
                "nominal_feasibility": feasibility,
                "within_nominal_selection": delta - feasibility
                if feasibility is not None
                else None,
            }
    ledgers = {}
    if root == v25:
        training = {t["task_id"]: t for t in legacy_data()[0]}
        for arm in p["ARMS"]:
            path = root / "training" / arm / "attempt-001" / "run.json"
            run = load_envelope(path, "run")
            groups = [
                g
                for g in p["rows"](path.with_name(run["group_journal"]))
                if g["phase"] == "training"
            ]
            ledgers[arm] = {
                "updates": run["optimizer_updates"],
                "quartiles": [
                    {
                        "attempted": len(q),
                        "accepted": sum(g["accepted_for_update"] for g in q),
                        "optical_span": sum(
                            g["valid_optical_reward_span"] >= 0.1 for g in q
                        ),
                        "at_most_one_valid_id": sum(
                            g["diagnostics"]["unique_valid_actions"] <= 1 for g in q
                        ),
                    }
                    for step in range(0, 40, 10)
                    if (q := [g for g in groups if step < g["step"] <= step + 10])
                ],
                "contrast_attempts": sum(
                    bool(contrasts(t, "training"))
                    for t in (training[g["task_id"]] for g in groups)
                ),
                **gradient_contrasts(
                    training, groups, {r["step"]: r for r in run["steps"]}
                ),
            }
    else:
        dose = report["update_dose"]["shared_evaluation_updates"]
        p["require"](
            dose is not None and dose == p["evaluation_dose"](),
            "manufacturing analysis requires the evaluated shared checkpoint",
        )
        ledgers = signal_report(training_by_id(), p["ARMS"], shared_updates=dose)
    result = {
        "fixed": fixed,
        "unrestricted": sampled,
        "fixed_yield_change": attribution,
        "replicated_development_pairs": {
            i: pairs for i, pairs in selected.items() if pairs
        },
        "fixed_choice_by_contrast_brief": contrast_briefs,
        "archived_training": ledgers,
    }
    output = root / "manufacturing-analysis.json"
    if output.exists():
        p["require"](p["read"](output) == result, "existing analysis differs")
    else:
        write_json(output, result)
    print(output)


def training_by_id():
    return {t["task_id"]: t for t in data()[0]}


if __name__ == "__main__":
    cache = v25 / "evaluation" / "sampled-untouched" / "run.json"
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "qualify":
        cli = argparse.ArgumentParser()
        cli.add_argument("qualify")
        cli.add_argument("sources", nargs="+", type=Path)
        cli.add_argument("--workers", type=int, default=8)
        args = cli.parse_args()
        qualify(args.sources, args.workers)
        sys.exit(0)
    if command != "analyze" or sys.argv[2:] == ["v26"]:
        extra_sources = load_envelope(registry, "expansion")["sources"]
        p["main"].__globals__.update(
            ROOT=v26,
            STEPS=tuple(range(12, max_rounds + 1, 12)),
            UPDATE_LIMIT=max(optimizer_milestones),
            OPTIMIZER_MILESTONES=optimizer_milestones,
            EXPLORATION=exploration_schedule(settings()[0]),
            SAMPLED_BASELINE=cache,
            EXTRA_INPUTS=(
                Path("research/v26/experiment.py"),
                Path("research/v26/expand.py"),
                cache,
                registry,
                *map(Path, extra_sources),
            ),
            settings=settings,
            data=data,
            schedule_plan=schedule_plan,
            SCHEDULE_SUMMARY=schedule_summary,
        )
    if command == "analyze":
        cli = argparse.ArgumentParser()
        cli.add_argument("analyze")
        cli.add_argument("version", choices=("v25", "v26"))
        args = cli.parse_args()
        analyze(v25 if args.version == "v25" else v26)
    elif command == "signal":
        cli = argparse.ArgumentParser()
        cli.add_argument("signal")
        cli.add_argument("arm", nargs="?", choices=p["ARMS"])
        args = cli.parse_args()
        _, train, _ = p["frozen"]()
        print(
            json.dumps(
                signal_report(
                    {t["task_id"]: t for t in train},
                    (args.arm,) if args.arm else p["ARMS"],
                ),
                indent=2,
            )
        )
    else:
        p["main"]()
