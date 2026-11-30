"""Manufacturing-contrast curriculum and archived evaluation decomposition."""

import argparse
import random
import runpy
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import mean

from lux_frontier.v2.benchmark import load_replay_details, load_tasks, write_json
from lux_frontier.v2.grading import grade, load_envelope, submit

p = runpy.run_path("research/matched40/pilot.py")
v25 = Path("outputs/v25/matched40")
v26 = Path("outputs/v26/contrast")
settings_v25 = p["settings"]
classes = ("pure", "mixed", "bridge")
arms = ("untouched", *p["ARMS"])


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
            "steps": 24,
            "checkpoint_every": 6,
            "eval_every": 6,
            "group_size": 12,
            "temperature": 1.50,
            "max_completions": 3000,
            "budget_usd": 24.0,
        }
    ), sample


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
        for k, number in zip(classes, (1, 4, 3), strict=True):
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


def schedule_summary(train, schedule):
    tasks = {t["task_id"]: t for t in train}
    used = [i for step in schedule for i, _ in step["order"]]
    types = {i: category(t) for i, t in tasks.items()}
    source_by_id = {
        row["id"]: source
        for source in p["SOURCES"]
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
            == dict(zip(classes, (1, 4, 3), strict=True)),
            "manufacturing exposure mix changed",
        )
    return {
        "contrast_definition": "same nominally feasible ordered pair with a >=.25 yield gap in both streams",
        "available_by_category": dict(Counter(types.values())),
        "attempts_by_category": dict(Counter(types[i] for i in used)),
        "distinct_attempted": len(set(used)),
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
        training = training_by_id()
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
        training = training_by_id()
        for arm in p["ARMS"]:
            _, _, _, steps, groups = p["retained"](arm, include_groups=True)
            ledgers[arm] = gradient_contrasts(
                training, (g for block in groups.values() for g in block), steps
            )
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
    return {t["task_id"]: t for t in p["data"]()[0]}


if __name__ == "__main__":
    cache = v25 / "evaluation" / "sampled-untouched" / "run.json"
    p["main"].__globals__.update(
        ROOT=v26,
        STEPS=(6, 12, 18, 24),
        UPDATE_LIMIT=12,
        SAMPLED_BASELINE=cache,
        EXTRA_INPUTS=(Path("research/v26/experiment.py"), cache),
        settings=settings,
        schedule_plan=schedule_plan,
        SCHEDULE_SUMMARY=schedule_summary,
    )
    if len(sys.argv) > 1 and sys.argv[1] == "analyze":
        cli = argparse.ArgumentParser()
        cli.add_argument("analyze")
        cli.add_argument("version", choices=("v25", "v26"))
        args = cli.parse_args()
        analyze(v25 if args.version == "v25" else v26)
    else:
        p["main"]()
