"""Evaluate frozen V2.8 checkpoints on the full development panel."""

import argparse
import asyncio
import json
import math
from itertools import combinations, product
from pathlib import Path
from statistics import mean

import numpy as np
import tinker
from tinker_cookbook.renderers import get_text_content

from lux_frontier.tinker_backend import MODEL, load_renderer
from lux_frontier.v2.grading import grade
from lux_frontier.v2.rl import seed_for
from research.v27 import experiment as shared

ARMS = ("untouched", "nominal", "yield")
ROOT = Path("outputs/v28-full-development")
SAMPLES = 8
MAX_TOKENS = 64
PARALLEL = 24


def setup():
    digits, _, panel, _ = shared.prepare()
    tokenizer, renderer = load_renderer()
    forms = [
        [
            tokenizer.encode(
                json.dumps({"starter_id": i}, separators=(",", sep)),
                add_special_tokens=False,
            )
            for i in range(1, 9)
        ]
        for sep in (":", ": ")
    ]
    prefix = forms[0][0][:4]
    (stop,) = renderer.get_stop_sequences()
    tails = [tokens + [stop] for form in forms for tokens in form]
    for index, tail in enumerate(tails):
        message, end = renderer.parse_response(tail)
        assert end.is_clean and json.loads(get_text_content(message)) == {
            "starter_id": 1 + index % len(digits)
        }
    assert len({tuple(t) for t in tails}) == 16
    assert all(e.tokens[-len(prefix) :] == prefix for e in panel)
    assert len(panel) == 48 and all(e.task["split"] == "development" for e in panel)
    return [(e, e.tokens[: -len(prefix)]) for e in panel], tails, tokenizer, renderer


def evaluate(example, weights, valid):
    grades = shared.old.graded(example.task, "development")
    nominal = weights @ [g.nominal_pass for g in grades]
    y = weights @ [g.yield_fraction for g in grades]
    return {
        "task": example.task["task_id"],
        "order": example.order,
        "lineage": shared.old.p["ancestry"](example.task),
        "contrast": bool(shared.old.contrasts(example.task, "development")),
        "validity": valid,
        "nominal": float(nominal),
        "yield": float(y),
        "pass": float(weights @ [g.final_pass for g in grades]),
        "regret": float(
            max(g.reward for g in grades) - weights @ [g.reward for g in grades]
        ),
        "conditional": float(y / nominal) if nominal else None,
    }


def fixed(example, logps):
    paths = np.exp(np.asarray(logps)).reshape(2, 8)
    mass = paths.sum()
    if not 0 < mass <= 1.0001:
        raise ValueError("invalid joint mass")
    return {
        **evaluate(example, paths.sum(0) / mass, float(mass)),
        "form_mass": paths.sum(1).tolist(),
        "joint_logps": logps,
    }


def unrestricted(example, samples):
    counts = np.zeros(8)
    for r in samples:
        if r["starter_id"] is not None:
            counts[r["starter_id"] - 1] += 1
    return {
        **evaluate(example, counts / SAMPLES, float(counts.sum() / SAMPLES)),
        "responses": samples,
    }


def consolidated(rows):
    metrics = ("validity", "nominal", "yield", "pass", "regret", "conditional")
    result = {}
    for mode in ("fixed", "unrestricted"):
        briefs = {}
        for r in rows:
            if r["mode"] == mode:
                briefs.setdefault(
                    (r["task"], r["lineage"], r["contrast"]), {}
                ).setdefault(r["arm"], []).append(r)
        if len(briefs) != 24 or any(
            set(arms) != set(ARMS)
            or any(sorted(r["order"] for r in arms[a]) != [0, 4] for a in ARMS)
            for arms in briefs.values()
        ):
            raise ValueError("incomplete matched development panel")
        result[mode] = {}
        for metric in metrics:
            tables = {}
            for (task, lineage, contrast), arms in briefs.items():
                if metric == "conditional" and not contrast:
                    continue
                scores = {}
                for arm, orders in arms.items():
                    if metric == "conditional" and mode == "unrestricted":
                        feasible = sum(r["nominal"] for r in orders)
                        scores[arm] = (
                            sum(r["yield"] for r in orders) / feasible
                            if feasible
                            else None
                        )
                    else:
                        values = [r[metric] for r in orders]
                        scores[arm] = mean(values) if None not in values else None
                tables[task] = {"lineage": lineage, **scores}

            def comparison(subset, left, right):
                deltas = [
                    row[left] - row[right]
                    for row in subset
                    if row[left] is not None and row[right] is not None
                ]
                return 100 * mean(deltas) if deltas else None

            pairs = [(right, left) for left, right in combinations(ARMS, 2)]
            by_lineage = {}
            for lineage in sorted({row["lineage"] for row in tables.values()}):
                subset = [r for r in tables.values() if r["lineage"] == lineage]
                by_lineage[lineage] = {
                    "briefs": len(subset),
                    "means": {
                        a: mean(v)
                        if (v := [r[a] for r in subset if r[a] is not None])
                        else None
                        for a in ARMS
                    },
                    "differences": {
                        f"{l}-{r}": comparison(subset, l, r) for l, r in pairs
                    },
                }
            effects = {}
            for left, right in pairs:
                pair = f"{left}-{right}"
                groups = {}
                for row in tables.values():
                    if row[left] is not None and row[right] is not None:
                        groups.setdefault(row["lineage"], []).append(
                            row[left] - row[right]
                        )
                # Resample entire lineages and retain their original brief weights.
                totals = np.array([sum(v) for v in groups.values()])
                sizes = np.array([len(v) for v in groups.values()])
                n = len(totals)
                diagnostic = {
                    "difference": comparison(tables.values(), left, right),
                    "paired_briefs": int(sizes.sum()),
                    "lineages": n,
                }
                if n >= 6:
                    rng = np.random.default_rng(28)
                    idx = rng.integers(n, size=(10000, n))
                    interval = np.quantile(
                        100 * totals[idx].sum(1) / sizes[idx].sum(1), [0.025, 0.975]
                    )
                    diagnostic["exploratory_95pct_cluster_ci"] = interval.tolist()
                    signs = np.array(list(product((-1, 1), repeat=n)))
                    diagnostic["exploratory_cluster_signflip_p_unadjusted"] = float(
                        np.mean(np.abs(signs @ totals) >= abs(totals.sum()) - 1e-12)
                    )
                effects[pair] = diagnostic
            for row in tables.values():
                row["differences"] = {
                    f"{l}-{r}": comparison([row], l, r) for l, r in pairs
                }
            result[mode][metric] = {
                "means": {
                    a: mean(v)
                    if (v := [r[a] for r in tables.values() if r[a] is not None])
                    else None
                    for a in ARMS
                },
                "brief_counts": {
                    a: sum(r[a] is not None for r in tables.values()) for a in ARMS
                },
                "effects": effects,
                "by_lineage": by_lineage,
                "by_brief": tables,
            }
    return result


def quote(panel, tails):
    combinations_count = len(panel) * len(ARMS)
    prefill = len(ARMS) * sum(
        len(prompt) * (len(tails) + SAMPLES) + sum(map(len, tails))
        for _, prompt in panel
    )
    generated = combinations_count * (len(tails) + SAMPLES * MAX_TOKENS)
    return {
        "fixed_requests": combinations_count * len(tails),
        "unrestricted_requests": combinations_count * SAMPLES,
        "uncached_prefill_tokens": prefill,
        "max_generated_tokens": generated,
        "estimated_uncached_usd": (prefill * 0.33 + generated * 1.005) / 1e6,
    }


async def run(panel, tails, tokenizer, renderer, plan):
    receipts = shared.old.p["rows"](Path("outputs/v28-diagnostic/retention.jsonl"))
    weights = {}
    for arm in ARMS[1:]:
        journal = shared.old.p["rows"](Path("outputs/v28") / arm / "ledger.jsonl")
        (path,) = [r["checkpoint"] for r in journal if "checkpoint" in r]
        if not journal[-1].get("completed") or not any(
            r["arm"] == arm and r["path"] == path for r in receipts
        ):
            raise ValueError(
                "checkpoint does not match completed V2.8 run and retention receipt"
            )
        weights[arm] = path
    ROOT.mkdir(parents=True, exist_ok=False)
    shared.append(
        ROOT / "plan.jsonl",
        {
            **plan,
            "checkpoints": weights,
            "temperature": 1,
            "samples": SAMPLES,
            "max_tokens": MAX_TOKENS,
        },
    )
    service = tinker.ServiceClient()
    status = "errored"
    try:
        clients = {
            arm: await service.create_sampling_client(
                **(
                    {"model_path": weights[arm]}
                    if arm in weights
                    else {"base_model": MODEL}
                )
            )
            for arm in ARMS
        }
        limit = asyncio.Semaphore(PARALLEL)

        async def execute(arm, example, prompt, mode):
            client = clients[arm]
            key = (example.task["task_id"], example.order)
            if mode == "fixed":

                async def probe(tail):
                    async with limit:
                        lp = await client.compute_logprobs(
                            tinker.ModelInput.from_ints(prompt + tail),
                            prompt_logprobs_last_n=len(tail),
                        )
                    suffix = lp[-len(tail) :]
                    if len(lp) != len(prompt) + len(tail) or any(
                        v is None or not math.isfinite(v) or v > 0 for v in suffix
                    ):
                        raise ValueError("unaligned continuation log probabilities")
                    return sum(suffix)

                row = fixed(
                    example, await asyncio.gather(*(probe(tail) for tail in tails))
                )
            else:

                async def generate(index):
                    seed = seed_for("v28-full-development", *key, index)
                    async with limit:
                        response = await client.sample(
                            tinker.ModelInput.from_ints(prompt),
                            1,
                            tinker.SamplingParams(
                                max_tokens=MAX_TOKENS,
                                temperature=1,
                                top_p=1,
                                seed=seed,
                                stop=renderer.get_stop_sequences(),
                            ),
                        )
                    (sequence,) = response.sequences
                    raw = tokenizer.decode(sequence.tokens, skip_special_tokens=False)
                    try:
                        message, end = renderer.parse_response(sequence.tokens)
                        text = get_text_content(message)
                        clean = end.is_clean and sequence.stop_reason == "stop"
                    except ValueError:
                        text, clean = raw, False
                    result = grade(example.task, text, phase="development", clean=clean)
                    return {
                        "index": index,
                        "seed": seed,
                        "raw": raw,
                        "text": text,
                        "stop": sequence.stop_reason,
                        **vars(result),
                    }

                row = unrestricted(
                    example,
                    await asyncio.gather(*(generate(i) for i in range(SAMPLES))),
                )
            row.update(arm=arm, mode=mode)
            shared.append(ROOT / "rows.jsonl", row)
            return row

        rows = []
        for batch in range(0, len(panel), 4):
            rows.extend(
                await asyncio.gather(
                    *(
                        execute(arm, e, prompt, mode)
                        for e, prompt in panel[batch : batch + 4]
                        for arm in ARMS
                        for mode in ("fixed", "unrestricted")
                    )
                )
            )
            print(
                f"Completed {min(batch + 4, len(panel))}/{len(panel)} presentations",
                flush=True,
            )
        result = consolidated(rows)
        (ROOT / "results.json").write_text(
            json.dumps(result, indent=2, allow_nan=False)
        )
        print(
            json.dumps(
                {
                    mode: {
                        metric: {k: v for k, v in row.items() if k != "by_brief"}
                        for metric, row in block.items()
                    }
                    for mode, block in result.items()
                },
                indent=2,
            )
        )
        print(f"Full paired brief-level results: {ROOT / 'results.json'}")
        status = "success"
    finally:
        await service.close(status)


def smoke(panel):
    rows = []
    for e, _ in panel:
        for arm in ARMS:
            row = fixed(e, [math.log(0.02)] * 8 + [math.log(0.01)] * 8)
            assert abs(row["validity"] - 0.24) < 1e-12
            rows.append({**row, "mode": "fixed", "arm": arm})
            row = unrestricted(e, [{"starter_id": 1}] * 4 + [{"starter_id": None}] * 4)
            assert row["validity"] == 0.5
            rows.append({**row, "mode": "unrestricted", "arm": arm})
    result = consolidated(rows)
    assert result["fixed"]["yield"]["effects"]["yield-nominal"]["difference"] == 0
    assert (
        result["fixed"]["yield"]["effects"]["yield-nominal"][
            "exploratory_cluster_signflip_p_unadjusted"
        ]
        == 1
    )
    assert len(result["fixed"]["conditional"]["by_brief"]) == 5
    print(
        "Verified 48 prompts, 16 stopped continuations, joint path sums, grading and paired aggregation."
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=("plan", "smoke", "run"))
    cli.add_argument("--execute", action="store_true")
    args = cli.parse_args()
    if args.command == "run" and not args.execute:
        cli.error("run requires --execute")
    panel, tails, tokenizer, renderer = setup()
    plan = quote(panel, tails)
    print(json.dumps(plan, indent=2), flush=True)
    if args.command == "smoke":
        smoke(panel)
    elif args.command == "run":
        asyncio.run(run(panel, tails, tokenizer, renderer, plan))


if __name__ == "__main__":
    main()
