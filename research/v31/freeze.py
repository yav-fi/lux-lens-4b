"""Select model-blind rosters and generate independent evaluation labels."""

import argparse
import json
import random
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from datetime import datetime
from math import ceil
from pathlib import Path
from statistics import mean
from zoneinfo import ZoneInfo

from lux_frontier.v2.benchmark import write_envelope
from lux_frontier.v2.grading import digest, load_envelope
from research.v31 import balance
from research.v31.lineages import check_membership
from research.v31.optics import ROOT, SCORE_DRAWS, SEED, optical_dominance, simulated

UPDATES = 64
BATCH = 8
STEPS = (32, 48, 64)
EARLY_GAP = 0.01
CLEARANCE_FLOOR = 0.9942492007351013 - 0.03
VALIDITY_FLOOR = 0.96
NEW_FLOOR = 240
REVERSAL_FLOOR = 24
HISTORICAL = 128
SINGLES = ("shape", "alignment", "focus", "disagreement")
STRATA = ("shape", "alignment", "disagreement", "reversal")


def proposals(stage, data_root):
    audit = load_envelope(ROOT / "lineages.json", "audit")
    eligible = {
        r["id"] for r in audit["parents"] if r["eligible"] and r["cohort"] == stage
    }
    rows = [
        load_envelope(p, "proposal")
        for p in sorted((data_root / stage / "proposals").glob("*.json"))
    ]
    if len({r["source"] for r in rows}) > 1:
        raise ValueError(f"{stage} proposals mix incompatible optical methods")
    return [r for r in rows if r["parent"] in eligible and r.get("profiles")]


def qualified_pair(row):
    return row.get("gap", 0) >= 0.15 and row.get("p", 1) <= 0.05


def route_qualified(row, route):
    return qualified_pair(row) and optical_dominance(
        row,
        route if route in ("shape", "alignment", "focus") else None,
    )


def verified_mechanism(row, attempted):
    if attempted in SINGLES and route_qualified(row, attempted):
        return attempted
    if not qualified_pair(row) or not row.get("ablation"):
        return None
    rescues = row["ablation"]["rescues"]
    causal = [m for m in ("shape", "alignment", "focus") if optical_dominance(row, m)]
    return max(causal, key=lambda m: rescues[m]["optical"], default=None)


def strict_profile_reversal(rows):
    if len(rows) != 2 or not all(
        qualified_pair(row) and row.get("pair") for row in rows
    ):
        return False
    best_sets = []
    physical_pairs = []
    for row in rows:
        task = row["task"]
        identities = {str(c["id"]): c["identity"] for c in task["candidates"]}
        feasible = {i: x for i, x in task["outcomes"].items() if x["nominal_pass"]}
        archive_phase = "training" if task["split"] == "train" else "development"
        ys = [
            {
                i: x["simulations"][phase]["passed"] / x["simulations"][phase]["tested"]
                for i, x in feasible.items()
            }
            for phase in ("construction", archive_phase)
        ]
        ys.append(
            {str(i): mean(bits) for i, bits in row["qualification"]["passes"].items()}
        )
        low, high = map(str, row["pair"])
        if any(
            scores[high] != max(scores.values()) or scores[high] <= scores[low]
            for scores in ys[:2]
        ):
            return False
        physical_pairs.append((identities[low], identities[high]))
        best_sets.append(
            [
                {identities[i] for i, y in scores.items() if y == max(scores.values())}
                for scores in ys
            ]
        )
    return physical_pairs[0] == physical_pairs[1][::-1] and all(
        not (left & right) for left, right in zip(*best_sets, strict=True)
    )


def replicated_tiers(rows):
    proposed = sorted(
        (
            r["tier"]["p"] if r["tier"]["fresh_min_gap"] >= 0.15 else 1.0,
            r["task"]["task_id"],
            r["tier"],
        )
        for r in rows
        if r.get("tier")
    )
    cutoff = max(
        (p for i, (p, _, _) in enumerate(proposed, 1) if p <= 0.05 * i / len(proposed)),
        default=-1.0,
    )
    return {
        name: dict(tier, qualified=True) for p, name, tier in proposed if p <= cutoff
    }


def nominal_informative(task):
    count = sum(x["nominal_pass"] for x in task["outcomes"].values())
    return 0 < count < len(task["outcomes"])


def pool_identity(record):
    return tuple(
        sorted(c["identity"] for c in record["profiles"][0]["task"]["candidates"])
    )


def training_inventory(data_root):
    from research.v30.physics import frozen_data

    old, _, _ = frozen_data()
    old_tiers = load_envelope(Path("outputs/v30/evidence.json"), "evidence")["tiers"]
    historical = sorted(
        old,
        key=lambda t: (
            not nominal_informative(t),
            not old_tiers.get(t["task_id"], {}).get("qualified", False),
            digest([SEED, "historical", t["task_id"]]),
        ),
    )[:HISTORICAL]
    training_sources = (
        (ROOT,)
        if data_root == ROOT
        else (
            ROOT,
            ROOT / "calibrated",
            ROOT / "targeted",
            ROOT / "margins",
            ROOT / "margins-recheck",
            ROOT / "margins-spacer",
            ROOT / "shape-power",
            ROOT / "focus-depth",
            ROOT / "expansion",
            ROOT / "expansion-spacer",
            ROOT / "amended",
        )
    )
    records = [
        record for source in training_sources for record in proposals("train", source)
    ]
    if len({pool_identity(r) for r in records}) != len(records):
        raise ValueError("duplicate physical training pools in proposal inventory")
    tiers = replicated_tiers([p for rec in records for p in rec["profiles"]])

    def rewarded_crossing(record):
        for p in record["profiles"]:
            tier = tiers.get(p["task"]["task_id"])
            low, high = p["pair"]
            if tier is None or low not in tier["low"] or high not in tier["high"]:
                return False
        return True

    singles, reversals = defaultdict(list), []
    for rec in records:
        route, ps = rec["route"], rec["profiles"]
        if (
            route == "reversal"
            and strict_profile_reversal(ps)
            and any(optical_dominance(p) for p in ps)
        ):
            reversals.append(rec)
            continue
        eligible = [
            (p, mechanism) for p in ps if (mechanism := verified_mechanism(p, route))
        ]
        if eligible:
            chosen, mechanism = max(
                eligible,
                key=lambda item: (item[0]["task"]["task_id"] in tiers, item[0]["gap"]),
            )
            singles[mechanism].append(dict(rec, route=mechanism, profiles=[chosen]))
    options = []
    for rec in [r for route in SINGLES for r in singles[route]] + reversals:
        ps, route = rec["profiles"], rec["route"]
        exposure = Counter()
        for profile in ps:
            exposure.update(balance.mode_exposure(route, profile))
        options.append(
            {
                **rec,
                "slots": len(ps),
                "reward": sum(p["task"]["task_id"] in tiers for p in ps),
                "mixed": sum(nominal_informative(p["task"]) for p in ps),
                "crossing": int(route == "reversal" and rewarded_crossing(rec)),
                "modes": exposure,
            }
        )
    counts = dict(Counter(r["route"] for r in options))
    focus = singles["focus"]
    available = {
        "physical": counts,
        "slots": sum(o["slots"] for o in options),
        "reward": {
            k: sum(o["reward"] for o in options if o["route"] == k)
            for k in (*SINGLES, "reversal")
        },
        "mixed": sum(o["mixed"] for o in options),
        "focus_parents": len({r["parent"] for r in focus}),
        "rewarded_reversals": sum(o["crossing"] for o in options),
        "mode_exposure": {
            mode: sum(o["modes"][mode] for o in options) for mode in balance.MODES
        },
    }
    old_mixed = sum(nominal_informative(t) for t in historical)
    return historical, old_tiers, tiers, options, available, old_mixed


def training_roster(data_root):
    historical, old_tiers, tiers, options, available, old_mixed = training_inventory(
        data_root
    )
    total = UPDATES * BATCH
    if (
        available["slots"] < total - len(historical)
        or available["physical"].get("reversal", 0) < REVERSAL_FLOOR
        or any(
            available["physical"].get(route, 0) < 8
            for route in SINGLES
            if route != "focus"
        )
        or sum(available["reward"].values()) < 120
        or old_mixed + available["mixed"] < 0.35 * total
        or not available["rewarded_reversals"]
    ):
        raise ValueError(
            f"available training inventory below amended requirements: {available}"
        )
    selected, balance_report = balance.choose(
        options, total - len(historical), total, old_mixed
    )
    n_mixed = old_mixed + sum(o["mixed"] for o in selected)
    roster = [{"task": t, "route": "historical"} for t in historical]
    for rec in selected:
        roster.extend(
            {
                "task": p["task"],
                "route": rec["route"],
                "parent": rec["parent"],
                "proposal": rec["index"],
                "source": rec["source"],
            }
            for p in rec["profiles"]
        )
    tiers.update({key: tier for key, tier in old_tiers.items() if tier["qualified"]})
    roster_tiers = {
        r["task"]["task_id"]: tiers[r["task"]["task_id"]]
        for r in roster
        if r["task"]["task_id"] in tiers
    }
    if len({pool_identity(r) for r in selected}) < NEW_FLOOR:
        raise ValueError("too few distinct new training pools")
    if not 0.35 <= n_mixed / len(roster) <= 0.55:
        raise ValueError(
            f"training nominal-informative exposure outside 35–55%: {n_mixed}"
        )
    new_tiers = sum(
        r["task"]["task_id"] in roster_tiers and r["route"] != "historical"
        for r in roster
    )
    if new_tiers < 120:
        raise ValueError(
            f"only {new_tiers} verified new manufacturing-bearing presentations"
        )
    by_mechanism = {
        route: sum(
            r["route"] == route and r["task"]["task_id"] in roster_tiers for r in roster
        )
        for route in (*SINGLES, "reversal")
    }
    crossing_rewards = sum(r["crossing"] for r in selected)
    if (
        any(not count for route, count in by_mechanism.items() if route != "focus")
        or not crossing_rewards
    ):
        raise ValueError(
            f"the matched reward has no verified signal for part of the curriculum: "
            f"{by_mechanism}, separately rewarded profile crossings={crossing_rewards}"
        )
    return (
        roster,
        roster_tiers,
        {
            "available": available,
            "balance": balance_report,
            "nominal_informative": n_mixed,
            "new_manufacturing_presentations": new_tiers,
            "manufacturing_reward_by_mechanism": by_mechanism,
            "separately_rewarded_profile_crossings": crossing_rewards,
        },
    )


def calibration_roster(data_root):
    blocks = defaultdict(list)
    for rec in proposals("calibration", data_root):
        if rec["representative"]:
            blocks[rec["parent"]].append(rec)
    selected = [
        (key, recs[:3]) for key, recs in sorted(blocks.items()) if len(recs) >= 3
    ][:8]
    if len(selected) != 8:
        raise ValueError(
            "need three representative calibration briefs in each of eight lineages"
        )
    return [
        {
            "task": r["profiles"][0]["task"],
            "lineage": key,
            "stratum": "calibration",
            "representative": True,
        }
        for key, recs in selected
        for r in recs
    ]


def confirmation_roster(data_root):
    audited = load_envelope(ROOT / "lineages.json", "audit")
    layout = {r["id"]: (tuple(r["signs"]), r["stop"]) for r in audited["parents"]}
    blocks = defaultdict(list)
    records = proposals("confirmation", data_root)
    if data_root == ROOT / "amended":
        records += proposals("confirmation", ROOT / "expansion-spacer")
    if len({r["index"] for r in records}) != len(records):
        raise ValueError("duplicate independent confirmation proposal slots")
    for rec in sorted(records, key=lambda r: r["index"]):
        blocks[rec["parent"]].append(rec)
    by_stratum = defaultdict(list)
    for key, recs in sorted(blocks.items()):
        route = recs[0]["route"]
        representative = [r for r in recs if r["representative"]][:2]
        challenge = []
        for rec in recs:
            if not rec["representative"]:
                if route == "reversal":
                    if strict_profile_reversal(rec["profiles"]):
                        challenge = rec["profiles"]
                        break
                elif route_qualified(rec["profiles"][0], route):
                    challenge.extend(rec["profiles"])
        if len(representative) != 2 or len(challenge) < 2:
            continue
        by_stratum[route].append(
            [
                {
                    "task": r["profiles"][0]["task"],
                    "lineage": key,
                    "stratum": route,
                    "representative": True,
                }
                for r in representative
            ]
            + [
                {
                    "task": p["task"],
                    "lineage": key,
                    "stratum": route,
                    "representative": False,
                    "target_pair": p["pair"],
                }
                for p in challenge[:2]
            ]
        )
    per_stratum = 6
    if any(len(by_stratum[route]) < per_stratum for route in STRATA):
        counts = {key: len(by_stratum[key]) for key in STRATA}
        raise ValueError(
            f"independent evaluation needs six lineages per stratum: {counts}"
        )
    used = set()
    selected = []
    for _ in range(per_stratum):
        for key in STRATA:
            eligible = by_stratum[key]
            winner = min(
                eligible,
                key=lambda block: (
                    layout[block[0]["lineage"]] in used,
                    block[0]["lineage"],
                ),
            )
            used.add(layout[winner[0]["lineage"]])
            selected.extend(winner)
            eligible.remove(winner)
    return selected


def schedule(roster):
    groups = defaultdict(list)
    rng = random.Random(SEED)
    for record in roster:
        groups[record["route"]].append(record["task"]["task_id"])
    remaining = {name: list(values) for name, values in groups.items()}
    for queue in remaining.values():
        rng.shuffle(queue)
    selected = []
    while len(selected) < len(roster):
        route = max(
            (name for name in remaining if remaining[name]),
            key=lambda name: (
                len(groups[name]) * (len(selected) + 1) / len(roster)
                - (len(groups[name]) - len(remaining[name])),
                name,
            ),
        )
        selected.append(remaining[route].pop())
    return [selected[i : i + BATCH] for i in range(0, len(selected), BATCH)]


def write_once(path, value, key):
    if path.exists():
        if digest(load_envelope(path, key)) != digest(value):
            raise ValueError(f"refusing to overwrite frozen {path}")
    else:
        write_envelope(path, value, key)


def select(recipe):
    pilot = load_envelope(ROOT / "pilot-00000-00100.json", "summary")
    if pilot["attempts"] != 100:
        raise ValueError("the complete local pilot is required before roster selection")
    data_root = ROOT if recipe == "initial" else ROOT / recipe
    train, tiers, diagnostics = training_roster(data_root)
    calibration_path = ROOT / "calibration-roster.json"
    if recipe == "initial":
        calibration = calibration_roster(ROOT)
    elif recipe == "amended" or calibration_path.exists():
        calibration = load_envelope(calibration_path, "calibration")
    else:
        calibration = freeze_calibration()
    confirmation_path = ROOT / "confirmation-roster.json"
    confirmation = (
        load_envelope(confirmation_path, "confirmation")
        if recipe == "amended" and confirmation_path.exists()
        else confirmation_roster(data_root)
    )
    check_membership(
        *[[r["task"] for r in rows] for rows in (train, calibration, confirmation)]
    )
    value = {
        "train": train,
        "tiers": tiers,
        "schedule": schedule(train),
        "calibration": calibration,
        "confirmation": confirmation,
        "diagnostics": diagnostics,
        "pilot_sha256": digest(pilot),
        "recipe": recipe,
    }
    write_once(ROOT / "roster.json", value, "roster")
    print(
        {
            **diagnostics,
            "train": len(train),
            "calibration": len(calibration),
            "confirmation": len(confirmation),
        }
    )


def freeze_calibration():
    rows = calibration_roster(ROOT / "calibrated")
    check_membership([], [r["task"] for r in rows], [])
    write_once(ROOT / "calibration-roster.json", rows, "calibration")
    return rows


def freeze_confirmation():
    path = ROOT / "confirmation-roster.json"
    if path.exists():
        return load_envelope(path, "confirmation")
    rows = confirmation_roster(ROOT / "amended")
    calibration = load_envelope(ROOT / "calibration-roster.json", "calibration")
    check_membership([], [r["task"] for r in calibration], [r["task"] for r in rows])
    write_once(path, rows, "confirmation")
    return rows


def score_one(record):
    task = record["task"]
    stream, rows = simulated(task, "v31-independent-scoring", SCORE_DRAWS)
    return task["task_id"], {
        "stream": stream,
        "passes": {str(i): [b["passed"] for b in builds] for i, builds in rows.items()},
    }


def score_records(tasks, workers):
    cache = ROOT / "scoring"
    cache.mkdir(exist_ok=True)
    outcomes = {}
    with ProcessPoolExecutor(max_workers=workers) as executor:
        work = {}
        for record in tasks:
            key = record["task"]["task_id"]
            path = cache / (digest(record["task"]) + ".json")
            if path.exists():
                outcomes[key] = load_envelope(path, "scoring")
            else:
                work[executor.submit(score_one, record)] = path
        for future in as_completed(work):
            key, value = future.result()
            write_once(work[future], value, "scoring")
            outcomes[key] = value
            if len(outcomes) % 10 == 0 or len(outcomes) == len(tasks):
                print(f"independent scoring {len(outcomes)}/{len(tasks)}", flush=True)
    return outcomes


def score(workers):
    roster = load_envelope(ROOT / "roster.json", "roster")
    outcomes = score_records(roster["calibration"] + roster["confirmation"], workers)
    write_once(
        ROOT / "scoring.json",
        {"roster": digest(roster), "outcomes": outcomes},
        "scoring",
    )


def score_confirmation(workers):
    rows = freeze_confirmation()
    path = ROOT / "confirmation-scoring.json"
    if path.exists():
        if load_envelope(path, "scoring")["roster"] != digest(rows):
            raise ValueError("confirmation scoring does not match frozen membership")
        return
    outcomes = score_records(rows, workers)
    write_once(path, {"roster": digest(rows), "outcomes": outcomes}, "scoring")


def apply_scoring(roster, scoring, name):
    if scoring["roster"] != digest(roster):
        raise ValueError("scoring labels do not match the frozen roster")
    result = deepcopy(roster[name])
    for record in result:
        task = record["task"]
        bits = scoring["outcomes"][task["task_id"]]["passes"]
        expected = {i for i, v in task["outcomes"].items() if v["nominal_pass"]}
        if set(bits) != expected or any(len(y) != SCORE_DRAWS for y in bits.values()):
            raise ValueError(
                "scoring action or build roster does not match the optical task"
            )
        for i, y in bits.items():
            task["outcomes"][i]["simulations"]["development"] = {
                "passed": sum(y),
                "tested": len(y),
            }
    return result


def readiness(recipe):
    source = ROOT if recipe == "initial" else ROOT / recipe
    result = {}
    for name, build in (
        ("training", training_roster),
        ("confirmation", confirmation_roster),
    ):
        try:
            rows = build(source)
        except ValueError as error:
            result[name] = {"ready": False, "detail": str(error)}
        else:
            result[name] = {
                "ready": True,
                "briefs": len(rows[0] if name == "training" else rows),
            }
    result["calibration"] = {
        "roster_frozen": (ROOT / "calibration-roster.json").exists(),
        "scoring_complete": (ROOT / "calibration-scoring.json").exists(),
    }
    result["experiment_frozen"] = (ROOT / "freeze.json").exists()
    print(json.dumps(result, indent=2))


def assess():
    historical, _, _, options, available, old_mixed = training_inventory(
        ROOT / "amended"
    )
    old_slots = len(historical)
    full = UPDATES * BATCH
    confirmation_path = ROOT / "confirmation-roster.json"
    panel = (
        load_envelope(confirmation_path, "confirmation")
        if confirmation_path.exists()
        else []
    )
    result = {
        "observed_at": datetime.now(ZoneInfo("America/New_York")).isoformat(),
        "historical_presentations": old_slots,
        "historical_nominal_informative": old_mixed,
        "inventory": available,
        "confirmation_lineages_by_stratum": dict(
            Counter(k for k, _ in {(r["stratum"], r["lineage"]) for r in panel})
        ),
        "confirmation_score_ready": (ROOT / "confirmation-scoring.json").exists(),
        "confirmation_briefs_scored": sum(
            (ROOT / "scoring" / (digest(r["task"]) + ".json")).exists() for r in panel
        ),
        "confirmation_roster_sha256": digest(panel) if panel else None,
        "approved_full_curriculum": False,
        "proposed_full_without_focus_floor": None,
        "proposed_smaller_without_focus_floor": None,
    }
    new_slots = full - old_slots
    result["approved_full_inventory_gaps"] = {
        "new_presentations": max(0, new_slots - available["slots"]),
        "new_reward_presentations": max(0, 120 - sum(available["reward"].values())),
        "strict_reversal_pools": max(
            0, REVERSAL_FLOOR - available["physical"].get("reversal", 0)
        ),
        "nominal_informative": max(
            0, ceil(0.35 * full) - old_mixed - available["mixed"]
        ),
        "non_aperture_presentations": max(
            0,
            ceil(new_slots / 2)
            - (available["slots"] - available["mode_exposure"]["aperture"]),
        ),
    }

    def preview(total):
        new = total - old_slots
        reward_floor = (
            120 if total == full else max(48, ceil(120 * new / (full - old_slots)))
        )
        if available["slots"] < new or sum(available["reward"].values()) < reward_floor:
            return None
        try:
            selected, coverage = balance.choose(
                options,
                new,
                total,
                old_mixed,
                reward_floor=reward_floor,
            )
        except ValueError as error:
            # A solver limit is an inconclusive preview, rather than proof of infeasibility.
            if "time limit" in str(error).lower():
                result.setdefault("inconclusive_doses", []).append(total)
            return None
        return {
            "presentations": total,
            "updates": total // BATCH,
            "checkpoint_updates": sorted(
                {s for s in STEPS if s <= total // BATCH} | {total // BATCH}
            ),
            "new_reward_floor": reward_floor,
            "new_reward": sum(r["reward"] for r in selected),
            "focus_reward": sum(r["reward"] for r in selected if r["route"] == "focus"),
            "nominal_informative": old_mixed + sum(r["mixed"] for r in selected),
            **coverage,
        }

    # Keep the assessment key used by the already running generation queue.
    result["proposed_full_without_focus_floor"] = preview(full)
    result["approved_full_curriculum"] = (
        result["proposed_full_without_focus_floor"] is not None
    )
    if result["proposed_full_without_focus_floor"] is None:
        upper = min(full - BATCH, BATCH * ((old_slots + available["slots"]) // BATCH))
        # Forty-eight reversal presentations must fit under the 35% route cap.
        lower = BATCH * ceil((old_slots + ceil(2 * REVERSAL_FLOOR / 0.35)) / BATCH)
        for total in range(upper, lower - 1, -BATCH):
            if choice := preview(total):
                result["proposed_smaller_without_focus_floor"] = choice
                break
    if result["approved_full_curriculum"]:
        result["recommendation"] = "approved_full_curriculum"
    elif result["proposed_smaller_without_focus_floor"]:
        result["recommendation"] = "smaller_curriculum_subject_to_amendment"
    elif result.get("inconclusive_doses"):
        result["recommendation"] = "feasibility_inconclusive_for_listed_doses"
    else:
        result["recommendation"] = "insufficient_inventory_for_confirmatory_curriculum"
    print(json.dumps(result, indent=2, sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=(
            "select",
            "score",
            "calibration-roster",
            "score-calibration",
            "confirmation-roster",
            "score-confirmation",
            "assess",
            "status",
        ),
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--recipe",
        choices=(
            "initial",
            "calibrated",
            "margins-recheck",
            "margins-spacer",
            "expansion",
            "expansion-spacer",
            "amended",
        ),
        default="amended",
    )
    args = parser.parse_args()
    if args.action == "select":
        select(args.recipe)
    elif args.action == "status":
        readiness(args.recipe)
    elif args.action == "calibration-roster":
        rows = freeze_calibration()
        print({"briefs": len(rows), "lineages": len({r["lineage"] for r in rows})})
    elif args.action == "confirmation-roster":
        rows = freeze_confirmation()
        print({"briefs": len(rows), "sha256": digest(rows)})
    elif args.action == "score-confirmation":
        score_confirmation(args.workers)
    elif args.action == "assess":
        assess()
    elif args.action == "score-calibration":
        rows = load_envelope(ROOT / "calibration-roster.json", "calibration")
        scores = score_records(rows, args.workers)
        write_once(
            ROOT / "calibration-scoring.json",
            {"roster": digest(rows), "outcomes": scores},
            "scoring",
        )
    else:
        score(args.workers)


if __name__ == "__main__":
    main()
