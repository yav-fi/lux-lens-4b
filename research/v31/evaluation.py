"""Frozen unrestricted, forced-digit, and legacy comparisons."""

import asyncio
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
import tinker
from tinker_cookbook.renderers import get_text_content

from lux_frontier.tinker_backend import MODEL
from lux_frontier.v2.benchmark import heuristic
from lux_frontier.v2.grading import digest, grade, load_envelope, submit
from lux_frontier.v2.rl import seed_for
from research.v31.freeze import write_once
from research.v31.optics import ROOT
from research.v31.statistics import confirmation

PREFILL = 0.33 / 1e6
GENERATED = 1.005 / 1e6
MAX_TOKENS = 64
PARALLEL = 24
ORDERS = (0, 4)
CALIBRATION_SAMPLES = 8
CONFIRMATION_SAMPLES = 24
LEGACY_SAMPLES = 8
ARMS = ("untouched", "nominal", "yield")


def evaluation_roster(records, contract, *, historical=False):
    for r in records:
        task = r["task"]
        candidates = task["candidates"]
        for order in ORDERS:
            shown = candidates[order:] + candidates[:order]
            yield dict(
                r,
                order=order,
                prompt=contract.prompt(task, shown, historical=historical),
            )


def score_row(row, task):
    grades = [grade(task, submit(i), phase="development") for i in range(1, 9)]
    eligible = np.array([g.nominal_pass for g in grades])
    yields = np.array([g.yield_fraction for g in grades])
    result = {}
    pair = row.get("target_pair")
    if "responses" in row:
        scores = [
            grade(task, submit(r["starter_id"]), phase="development")
            if r["starter_id"] is not None
            else None
            for r in row["responses"]
        ]
        count = len(scores)
        valid = [g for g in scores if g is not None]
        feasible = [g for g in valid if g.nominal_pass]
        result.update(
            {
                "validity": len(valid) / count,
                "nominal": len(feasible) / count,
                "yield": sum(g.yield_fraction for g in valid) / count,
                "pass": sum(g.final_pass for g in valid) / count,
                "conditional": mean(g.yield_fraction for g in feasible)
                if feasible
                else None,
                "parse_errors": dict(
                    Counter(r["error"] for r in row["responses"] if r["error"])
                ),
                "yield_regret": float(
                    yields.max() - sum(g.yield_fraction for g in valid) / count
                ),
                "regret": max(g.reward for g in grades)
                - sum(g.reward for g in valid) / count,
            }
        )
        if pair:
            result["nominated_high"] = (
                sum(r["starter_id"] == pair[1] for r in row["responses"]) / count
            )
    if "forced_logps" in row:
        lp = np.array(row["forced_logps"])
        p = np.exp(lp - lp.max())
        p /= p.sum()
        result.update(
            forced_yield=float(p @ yields),
            forced_conditional=float(p @ yields / p[eligible].sum())
            if eligible.any()
            else None,
            raw_digit_mass=float(np.exp(lp).sum()),
        )
        if pair:
            result["forced_pair_high"] = float(
                p[pair[1] - 1] / p[np.asarray(pair) - 1].sum()
            )
    return {**row, **result}


def row_quote(prompt, tails, samples, forced):
    return samples * (len(prompt) * PREFILL + MAX_TOKENS * GENERATED) + (
        sum((len(prompt) + len(t)) * PREFILL for t in tails) if forced else 0.0
    )


async def collect(
    service, budget, name, roster, checkpoints, contract, *, samples, forced
):
    directory = ROOT / "remote" / "evaluation" / name
    directory.mkdir(parents=True, exist_ok=True)
    clients, rows = {}, []
    limit = asyncio.Semaphore(PARALLEL)

    async def evaluate(record, arm, checkpoint):
        task, order, prompt = record["task"], record["order"], record["prompt"]
        key = {
            "arm": arm,
            "checkpoint": checkpoint,
            "task": task["task_id"],
            "order": order,
            "prompt": digest(prompt),
            "samples": samples,
            "forced": forced,
        }
        path = directory / (digest(key) + ".json")
        if path.exists():
            receipt = load_envelope(path, "evaluation")
            if receipt["identity"] != key:
                raise ValueError("cached evaluation model, prompt or cohort changed")
            return receipt["result"]
        client = clients[arm]
        budget.reserve(
            row_quote(prompt, contract.tails, samples, forced),
            dict(evaluation=name, **key),
        )

        async def sample(i):
            seed = seed_for(
                "v28-full-development" if name == "legacy" else name.split("-")[0],
                task["task_id"],
                order,
                i,
            )
            async with limit:
                response = await client.sample(
                    tinker.ModelInput.from_ints(prompt),
                    1,
                    tinker.SamplingParams(
                        max_tokens=MAX_TOKENS,
                        temperature=1,
                        top_p=1,
                        seed=seed,
                        stop=contract.renderer.get_stop_sequences(),
                    ),
                )
            (sequence,) = response.sequences
            raw = contract.tokenizer.decode(sequence.tokens, skip_special_tokens=False)
            try:
                message, end = contract.renderer.parse_response(sequence.tokens)
                text = get_text_content(message)
                clean = end.is_clean and sequence.stop_reason == "stop"
            except ValueError:
                text, clean = raw, False
            graded = grade(task, text, phase="development", clean=clean)
            return dict(
                index=i,
                seed=seed,
                raw=raw,
                text=text,
                stop=sequence.stop_reason,
                **vars(graded),
            )

        async def probe(tail):
            async with limit:
                logps = await client.compute_logprobs(
                    tinker.ModelInput.from_ints(prompt + tail),
                    prompt_logprobs_last_n=len(tail),
                )
            if (
                len(logps) != len(prompt) + len(tail)
                or logps[-3] is None
                or not math.isfinite(logps[-3])
                or logps[-3] > 0
            ):
                raise ValueError("invalid forced-prefix digit probe")
            return logps[-3]

        result = dict(
            **{k: record[k] for k in ("lineage", "stratum", "representative", "order")},
            task=task["task_id"],
            arm=arm,
            coarse=record.get("coarse", record["lineage"]),
            target_pair=record.get("target_pair"),
        )
        if samples:
            result["responses"] = await asyncio.gather(
                *(sample(i) for i in range(samples))
            )
        if forced:
            result["forced_logps"] = await asyncio.gather(
                *(probe(t) for t in contract.tails)
            )
        result = score_row(result, task)
        # A row is committed only when both its unrestricted and fixed probes exist.
        write_once(path, {"identity": key, "result": result}, "evaluation")
        return result

    for arm, model in checkpoints.items():
        clients[arm] = await service.create_sampling_client(
            **({"base_model": MODEL} if model == MODEL else {"model_path": model})
        )
    todo = [
        (r, arm, checkpoint) for r in roster for arm, checkpoint in checkpoints.items()
    ]
    for start in range(0, len(todo), 16):
        rows.extend(
            await asyncio.gather(
                *(evaluate(*item) for item in todo[start : start + 16])
            )
        )
        if len(rows) % 64 == 0 or len(rows) == len(todo):
            print(f"{name} {len(rows)}/{len(todo)} evaluation rows", flush=True)
    return rows


def means(rows):
    result = defaultdict(dict)
    for arm in ARMS:
        selected = [r for r in rows if r["arm"] == arm]
        if not selected:
            continue
        for metric in (
            "validity",
            "nominal",
            "yield",
            "pass",
            "conditional",
            "forced_yield",
            "forced_conditional",
            "yield_regret",
            "nominated_high",
            "forced_pair_high",
        ):
            by_lineage = defaultdict(list)
            for row in selected:
                if row.get(metric) is not None:
                    by_lineage[row["lineage"]].append(row[metric])
            if by_lineage:
                result[arm][metric] = mean(map(mean, by_lineage.values()))
    return dict(result)


def engineering(records):
    rows = []
    for record in records:
        task = record["task"]
        candidates = task["candidates"]
        values = {
            c["id"]: grade(task, submit(c["id"]), phase="development").yield_fraction
            for c in candidates
        }
        clear = max(candidates, key=lambda c: c["initial"]["minimum_air_clearance_mm"])
        physics = min(
            candidates, key=lambda c: heuristic(c, task["brief"], physics=True)
        )
        rows.append(
            {
                "lineage": record["lineage"],
                "random": mean(values.values()),
                "max_clearance": values[clear["id"]],
                "physics": values[physics["id"]],
                "oracle": max(values.values()),
            }
        )
    return {
        k: mean(r[k] for r in rows)
        for k in ("random", "max_clearance", "physics", "oracle")
    }


def independent_report(rows, records):
    summary = means(rows)
    tests = confirmation(rows)
    y, n, base = (summary[a] for a in ("yield", "nominal", "untouched"))
    targets = {
        "plus_ten_base": y["yield"] - base["yield"] >= 0.10,
        "plus_five_nominal": y["yield"] - n["yield"] >= 0.05,
        "validity": y["validity"] >= 0.96,
        "both_significant": tests["base_test_eligible"]
        and tests["base"]["pp"] > 0
        and tests["base"]["p"] <= 0.05,
        "survives_stratum_exclusions": all(
            r["pp"] > 0 for r in tests["leave_one_challenge_stratum_out"].values()
        ),
    }
    return {
        "scores": summary,
        "tests": tests,
        "targets": targets,
        "engineering": engineering(records),
        "profile_reversal_choice": means(
            [r for r in rows if r["stratum"] == "reversal" and not r["representative"]]
        ),
    }


def baseline_archive(roster):
    rows = []
    by_key = {(r["task"]["task_id"], r["order"]): r for r in roster}
    for line in (
        Path("outputs/v28-full-development/rows.jsonl").read_text().splitlines()
    ):
        row = json.loads(line)
        if row["arm"] == "untouched" and row["mode"] == "unrestricted":
            record = by_key[row["task"], row["order"]]
            rows.append(
                dict(
                    row,
                    stratum="legacy",
                    representative=True,
                    lineage=record["lineage"],
                )
            )
    if len(rows) != len(roster):
        raise ValueError("untouched legacy archive failed membership verification")
    return rows


def legacy_report(rows):
    contrasts = {r["task"] for r in rows if r["arm"] == "untouched" and r["contrast"]}
    if len(contrasts) != 5:
        raise ValueError("legacy manufacturing contrast membership changed")
    report = {}
    for arm in ARMS:
        selected = [r for r in rows if r["arm"] == arm]
        briefs = defaultdict(list)
        for row in selected:
            briefs[row["task"]].append(row)
        if len(briefs) != 24 or any(
            sorted(r["order"] for r in b) != [0, 4] for b in briefs.values()
        ):
            raise ValueError("legacy needs all 24 briefs and two orders")
        report[arm] = {
            metric: mean(r[metric] for r in selected)
            for metric in ("validity", "nominal", "yield", "pass", "regret")
        }
        conditional = {
            key: sum(r["yield"] for r in briefs[key]) / feasible
            for key in sorted(contrasts)
            if (feasible := sum(r["nominal"] for r in briefs[key]))
        }
        report[arm]["five_contrast_conditional"] = (
            mean(conditional.values()) if conditional else None
        )
        report[arm]["five_contrast_briefs"] = conditional
    return report
