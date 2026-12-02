"""Read the completed development runs and quantify the V3 design decisions."""

import json
import re
from collections import Counter, defaultdict
from math import comb, sqrt
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from lux_frontier.v2.grading import digest, load_envelope
from research.v29 import continue_run as previous
from research.v30 import physics

ROOT = physics.ROOT
ARCHIVE = previous.ARCHIVE
HISTORY = previous.ROOT
MODES = ("fixed", "unrestricted")
ARMS = ("untouched", "nominal", "yield")


def optical_summary(tasks, phase, fresh=None):
    oracle, transported, actions, unreliable, by_task = [], [], [], [], {}
    threshold_tests = []
    clearance_baseline = []
    for task in tasks:
        task_id = task["task_id"]
        historical = physics.yields(task, phase)
        pred = max(physics.feasible_ids(task) or historical, key=historical.get)
        scores = historical if fresh is None else physics.means(fresh[task_id])
        scores = {i: scores.get(i, 0.0) for i in historical}
        top = max(scores.values())
        clearance_id = max(
            task["candidates"], key=lambda c: c["initial"]["minimum_air_clearance_mm"]
        )["id"]
        clearance_baseline.append(scores[clearance_id])
        oracle.append(top)
        transported.append(scores[pred])
        actions.extend(scores.values())
        if top < task["yield_target"]:
            unreliable.append(task_id)
        if fresh is not None and physics.feasible_ids(task):
            bits = fresh[task_id]["passes"].values()
            target = task["yield_target"]
            p_value = max(
                sum(
                    comb(len(b), k) * target**k * (1 - target) ** (len(b) - k)
                    for k in range(sum(b) + 1)
                )
                for b in bits
            )
            threshold_tests.append((p_value, task_id))
        by_task[task_id] = {
            "nominal_actions": len(physics.feasible_ids(task)),
            "oracle_yield": top,
            "best_archived_id_yield": scores[pred],
            "oracle_pass": top >= task["yield_target"],
        }
    below = []
    for index, (p_value, key) in enumerate(sorted(threshold_tests)):
        if p_value > 0.05 / (len(threshold_tests) - index):
            break
        below.append(key)
    return {
        "confirmed_below_target_ids": below,
        "briefs": len(tasks),
        "nominal_unsolvable": sum(
            not phy["nominal_actions"] for phy in by_task.values()
        ),
        "oracle_yield": mean(oracle),
        "oracle_pass": 1 - len(unreliable) / len(tasks),
        "archived_best_on_this_stream": mean(transported),
        "uniform_yield": mean(actions),
        "max_initial_clearance_yield": mean(clearance_baseline),
        "no_threshold_pass_ids": unreliable,
        "by_brief": by_task,
    }


def paired_reliability(tasks, phase, records):
    results = []
    for task in tasks:
        key = task["task_id"]
        archive = physics.old.contrasts(task, phase)
        if key not in records or not archive:
            continue
        strongest = max(
            archive,
            key=lambda p: (
                min(p["validation_gap"], p["construction_gap"]),
                p["validation_gap"],
            ),
        )
        check = physics.paired(records[key], strongest["low"], strongest["high"])
        results.append({**strongest, **check, "task": key})
    return {
        "archived_contrasts": sum(bool(physics.old.contrasts(t, phase)) for t in tasks),
        "freshly_checked": len(results),
        "same_direction": sum(r["difference_second_minus_first"] > 0 for r in results),
        "gap_at_least_25pp": sum(
            r["difference_second_minus_first"] >= 0.25 for r in results
        ),
        "unadjusted_p_le_05": sum(
            r["difference_second_minus_first"] > 0 and r["exact_mcnemar_p"] <= 0.05
            for r in results
        ),
        "by_brief": results,
    }


def temperature_probe(panel, archive):
    tasks = {(e.task["task_id"], e.order): e for e, _ in panel}
    outputs = {}
    for source, rows in archive.items():
        table = defaultdict(list)
        for r in rows:
            ex = tasks[r["task"], r["order"]]
            logits = r["raw_logps"]
            ys = np.array(list(physics.yields(ex.task, "development").values()))
            good = np.array([i in physics.feasible_ids(ex.task) for i in range(1, 9)])
            for temperature in (1, 1.5, 2):
                p = previous.shared.softmax(np.asarray(logits) / temperature)
                vals = {
                    "valid_digit_mass": float(np.exp(logits).sum()),
                    "max_probability": float(max(p)),
                    "nominal": float(p @ good),
                    "yield": float(p @ ys),
                }
                if physics.old.contrasts(ex.task, "development"):
                    vals["conditional_on_archived_contrasts"] = float(
                        (p @ ys) / (p @ good)
                    )
                table[r["arm"], temperature].append(vals)
        outputs[source] = {
            f"{a}_T{t}": {
                key: mean(v[key] for v in rs if key in v) for key in set().union(*rs)
            }
            for (a, t), rs in table.items()
        }
    return outputs


def gradient(p, r, temperature):
    return float(np.abs(p * (r - p @ r)).sum() / temperature)


def sampled_gradient(g, rewards, p):
    actions = np.asarray(g["actions"])
    sample = rewards[actions]
    w = (
        (sample - sample.mean())
        * p[actions]
        / np.asarray(g["behavior"])[actions]
        / (len(sample) - 1)
    )
    return float(
        np.abs(np.bincount(actions, weights=w, minlength=8) - p * w.sum()).sum() / 2
    )


def training_history(batches, tokenizer, tiers):
    result = {}
    display_orders = [
        [
            [
                int(i)
                for i in re.findall(
                    r"^Candidate (\d+) \|", tokenizer.decode(e.tokens), re.MULTILINE
                )
            ]
            for e in batch
        ]
        for batch in batches
    ]
    for arm in ARMS[1:]:
        journal = previous.read(HISTORY / f"{arm}-journal.jsonl")
        finished = {j["step"]: j["groups"] for j in journal if "groups" in j}
        if set(finished) != set(range(1, 109)):
            raise ValueError("incomplete historical optimizer journal")
        windows = defaultdict(list)
        for step, batch in enumerate(batches, 1):
            for g, e, display in zip(
                finished[step], batch, display_orders[step - 1], strict=True
            ):
                if (g["task"], g["id_map"], g["epoch"]) != (
                    e.task["task_id"],
                    e.original_ids,
                    e.order + 1,
                ):
                    raise ValueError("training journal schedule mismatch")
                if sorted(display) != list(range(1, 9)):
                    raise ValueError("invalid reconstructed display")
                p = np.asarray(g["policy"])
                base, bonus, good = previous.grpo.rewards(e, "yield")
                scores = physics.yields(e.task, "training")
                y = np.array([scores[i] for i in e.original_ids])
                first_half = np.asarray(display[:4]) - 1
                best = y == y.max()
                replicates = physics.old.contrasts(e.task, "training")
                logged_yield = sampled_gradient(g, bonus, p)
                if arm == "yield" and not np.isclose(
                    logged_yield, g["manufacturing_logit_gradient_l1"], atol=1e-7
                ):
                    raise ValueError("archived yield gradient reconstruction mismatch")
                row = {
                    "train_nominal": float(p @ good),
                    "train_yield": float(p @ y),
                    "max_probability": float(max(p)),
                    "entropy_nats": float(-p @ np.log(p)),
                    "distinct_actions": int(np.count_nonzero(g["counts"])),
                    "first_position_mass": float(p[display[0] - 1]),
                    "first_half_mass": float(p[first_half].sum()),
                    "first_half_yield_oracle_share": float(
                        best[first_half].sum() / best.sum()
                    ),
                    "first_position_yield_oracle_share": float(
                        best[display[0] - 1] / best.sum()
                    ),
                    "first_half_nominal_oracle_share": float(
                        good[first_half].sum() / good.sum()
                    ),
                    "most_likely_ID_1": float(np.argmax(p) == 0),
                    "nominal_gradient_l1": sampled_gradient(g, base, p),
                    "yield_gradient_l1": logged_yield if arm == "yield" else 0.0,
                    "uniform_kl_gradient_l1": g["kl_logit_gradient_l1"],
                }
                if replicates:
                    row["contrast_conditional"] = float((p @ y) / (p @ good))
                    row["replicated_pair_observed"] = float(
                        any(
                            g["counts"][e.original_ids.index(r["high"])]
                            and g["counts"][e.original_ids.index(r["low"])]
                            for r in replicates
                        )
                    )
                for t in (1, 1.5, 2):
                    alternate = previous.shared.softmax(np.log(p) * 2 / t)
                    row[f"maxp_T{t}"] = float(max(alternate))
                    row[f"yield_gradient_T{t}"] = gradient(alternate, bonus, t)
                tier = tiers.get(g["task"])
                if tier and tier["qualified"]:
                    new_bonus = np.array(
                        [i in tier["high"] for i in e.original_ids], dtype=float
                    )
                    new_bonus[good] -= new_bonus[good].mean()
                    new_bonus *= min(0.45, 1.25 * tier["fresh_min_gap"])
                    row["old_qualified_yield_gradient_T2"] = gradient(p, bonus, 2)
                    for t in (1, 1.5, 2):
                        alternate = previous.shared.softmax(np.log(p) * 2 / t)
                        row[f"v3_yield_gradient_T{t}"] = gradient(
                            alternate, new_bonus, t
                        )
                window = f"{(step - 1) // 36 * 36 + 1}-{(step - 1) // 36 * 36 + 36}"
                windows[window, "all"].append(row)
                windows[window, physics.old.category(e.task)].append(row)
        result[arm] = {
            f"{interval}/{kind}": {
                "groups": len(rows),
                **{k: mean(r[k] for r in rows if k in r) for k in set().union(*rows)},
            }
            for (interval, kind), rows in windows.items()
        }
    return result


def unrestricted_weights(row, samples=8):
    counts = Counter(r["starter_id"] for r in row["responses"])
    return np.array([counts[i] / samples for i in range(1, 9)])


def factors(rows, panel, *, samples=8):
    """Order-level symmetric Shapley decomposition of V times N times Y."""
    from itertools import permutations

    tasks = {(e.task["task_id"], e.order): e.task for e, _ in panel}
    split = defaultdict(list)
    for mode in MODES:
        for arm in ARMS:
            selected = [r for r in rows if r["arm"] == arm and r["mode"] == mode]
            for r in selected:
                task = tasks[r["task"], r["order"]]
                if mode == "fixed":
                    w = np.exp(r["joint_logps"]).reshape(2, 8).sum(0)
                    vals = [r["validity"], r["nominal"], r["conditional"] or 0]
                else:
                    w = unrestricted_weights(r, samples)
                    vals = [
                        r["validity"],
                        r["nominal"] / r["validity"] if r["validity"] else 0,
                        r["conditional"] or 0,
                    ]
                    if not np.isclose(np.prod(vals), r["yield"]):
                        raise ValueError("unrestricted factorization fails")
                ids = [c["id"] for c in task["candidates"]]
                order = ids[r["order"] :] + ids[: r["order"]]
                mass = w.sum()
                split[mode, arm].append(
                    (
                        (r["task"], r["order"]),
                        vals,
                        float(w[order[0] - 1] / mass) if mass else None,
                        float(w[np.asarray(order[:4]) - 1].sum() / mass)
                        if mass
                        else None,
                        float(w[0] / mass) if mass else None,
                        r,
                    )
                )
    summary = {}
    for mode in MODES:
        block = {}
        for arm in ARMS:
            data = split[mode, arm]
            block[arm] = {
                "first_position_mass": mean(
                    a for _, _, a, _, _, _ in data if a is not None
                ),
                "first_half_mass": mean(
                    a for _, _, _, a, _, _ in data if a is not None
                ),
                "id_1_mass": mean(a for _, _, _, _, a, _ in data if a is not None),
            }
            if mode == "fixed":
                block[arm]["form_mass"] = np.mean(
                    [r["form_mass"] for *_, r in data], axis=0
                ).tolist()
            else:
                block[arm]["parse_errors"] = Counter(
                    sample["error"]
                    for *_, r in data
                    for sample in r["responses"]
                    if sample["error"]
                )
        n = {key: vals for key, vals, *_ in split[mode, "nominal"]}
        y = {key: vals for key, vals, *_ in split[mode, "yield"]}
        changes = np.zeros(3)
        for key, nominal in n.items():
            for order in permutations(range(3)):
                values = list(nominal)
                for k in order:
                    before = np.prod(values)
                    values[k] = y[key][k]
                    changes[k] += np.prod(values) - before
        block["yield_decomposition_pp"] = dict(
            zip(
                ("validity", "nominal_given_valid", "yield_given_nominal"),
                100 * changes / (6 * len(n)),
                strict=True,
            )
        )
        summary[mode] = block
    return summary


def rescore(rows, panel, fresh):
    contrasts = {
        e.task["task_id"]
        for e, _ in panel
        if physics.old.contrasts(e.task, "development")
    }
    scores = defaultdict(list)
    for row in rows:
        key = row["task"]
        labels = physics.means(fresh[key])
        y = np.asarray([labels.get(i, 0.0) for i in range(1, 9)])
        if row["mode"] == "fixed":
            p = np.exp(row["joint_logps"]).reshape(2, 8).sum(0)
            p /= p.sum()
        else:
            p = unrestricted_weights(row)
        expected = float(p @ y)
        scores[row["mode"], row["arm"], key].append((expected, row["nominal"]))
    result = {}
    for mode in MODES:
        result[mode] = {}
        for arm in ARMS:
            briefs = {
                key: data
                for (m, a, key), data in scores.items()
                if m == mode and a == arm
            }
            result[mode][arm] = {
                "yield": mean(mean(y for y, _ in data) for data in briefs.values()),
                "on_legacy_contrasts": mean(
                    (
                        mean(y / f for y, f in data)
                        if mode == "fixed"
                        else sum(y for y, _ in data) / sum(f for _, f in data)
                    )
                    for key, data in briefs.items()
                    if key in contrasts and sum(f for _, f in data)
                ),
            }
    return result


def main():
    _, _, batches, panel, _, tokenizer, _, archived = previous.prepare()
    train, dev, _ = physics.frozen_data()
    evidence = load_envelope(ROOT / "evidence.json", "evidence")
    supplemental = physics.check_evidence(train, dev, evidence)
    train_records, dev_records, tiers = (
        evidence["training_draws"],
        evidence["development_draws"],
        evidence["tiers"],
    )
    compact = []
    for arm in ARMS[1:]:
        compact.extend(
            {**r, "arm": arm}
            for r in previous.read(Path("outputs/v28") / arm / "evaluation.jsonl")
        )
    compact.extend(
        {
            "arm": "untouched",
            "task": r["task"],
            "order": r["order"],
            "raw_logps": [p[4] for p in r["per_token_logps"][:8]],
        }
        for r in previous.read(previous.shared.old.p["BASE_FIXED"])
        if r["policy"] == "untouched"
    )
    spaced = [
        {**r, "arm": "untouched" if r["arm"] == "base" else r["arm"]}
        for r in previous.read(Path("outputs/v28-diagnostic/spaced-digit-probes.jsonl"))
    ]
    spaced_keys = {(r["arm"], r["task"], r["order"]) for r in spaced}
    compact_matched = [
        r for r in compact if (r["arm"], r["task"], r["order"]) in spaced_keys
    ]
    if len(compact_matched) != len(spaced):
        raise ValueError("unmatched historical compact and spaced probes")
    dosage = {
        "v28-36": {
            "scores": previous.EV["consolidated"](archived),
            "mechanisms": factors(archived, panel),
            "fresh_scores": rescore(archived, panel, dev_records),
        }
    }
    base = [r for r in archived if r["arm"] == "untouched"]
    for step in (36, 72, 108):
        rows = base + [
            json.loads(p.read_text())
            for p in sorted((HISTORY / f"eval-{step}").glob("*.json"))
        ]
        dosage[f"v29-{step}"] = {
            "scores": previous.EV["consolidated"](rows),
            "mechanisms": factors(rows, panel),
            "fresh_scores": rescore(rows, panel, dev_records),
        }
    hist_lineage = defaultdict(list)
    for r in dosage["v29-36"]["scores"]["fixed"]["conditional"]["by_brief"].values():
        hist_lineage[r["lineage"]].append(r["yield"] - r["nominal"])
    n = len({physics.old.p["ancestry"](task) for task in supplemental})
    t975 = {6: 2.571, 7: 2.447, 8: 2.365}[n]
    power = {
        "historical_three_lineage_sd_pp": 100
        * stdev(mean(values) for values in hist_lineage.values()),
        "supplement_lineages": n,
        "supplement_briefs": len(supplemental),
        "min_two_sided_sign_flip_p": 2 / 2**n,
        "approx_mde_pp_at_80pct_by_cluster_sd_pp": {
            str(sd): (t975 + 0.842) * sd / sqrt(n) for sd in (3, 5, 8)
        },
    }
    by_id = {t["task_id"]: t for t in train}
    data = {
        "evidence_sha256": digest(evidence),
        "oracle": {
            "train_archived": optical_summary(train, "training"),
            "train_proposed_tiers_fresh": optical_summary(
                [t for t in train if t["task_id"] in tiers], "training", train_records
            ),
            "development_archived": optical_summary(dev, "development"),
            "development_fresh": optical_summary(dev, "development", dev_records),
            "supplement": optical_summary(supplemental, "development"),
        },
        "simulation": {
            "training": paired_reliability(train, "training", train_records),
            "development": paired_reliability(dev, "development", dev_records),
            "qualified_tiers": sum(t["qualified"] for t in tiers.values()),
            "proposed_tiers": len(tiers),
            "all_feasible_qualified": sum(
                t["qualified"] and len(physics.feasible_ids(by_id[key])) == 8
                for key, t in tiers.items()
            ),
            "supplement_by_lineage": Counter(
                physics.old.p["ancestry"](t) for t in supplemental
            ),
            "supplement_independent_score_gap": [
                physics.paired(r["scoring"], r["low"], r["high"])[
                    "difference_second_minus_first"
                ]
                for r in evidence["panel"]
                if "task" in r
            ],
        },
        "fixed_prefix_probe": temperature_probe(
            panel,
            {
                "compact": compact,
                "spaced_sentinels": spaced,
                "compact_same_sentinels": compact_matched,
            },
        ),
        "development_dose": dosage,
        "training_dose": training_history(batches, tokenizer, tiers),
        "power": power,
    }
    previous.write(ROOT / "diagnostics.json", data)
    print(ROOT / "diagnostics.json")


if __name__ == "__main__":
    main()
