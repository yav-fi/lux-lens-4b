"""Matched fixed-path and unrestricted V3 evaluation."""

import asyncio
import json
import math
import runpy
from collections import defaultdict
from itertools import combinations, product
from statistics import mean

import numpy as np
import tinker
from tinker_cookbook.renderers import get_text_content

from lux_frontier.tinker_backend import MODEL
from lux_frontier.v2.grading import digest, grade
from lux_frontier.v2.rl import seed_for
from research.v29.continue_run import write
from research.v30.diagnostics import factors, unrestricted_weights

EV = runpy.run_path("research/v28-eval/evaluate.py")
ARMS = EV["ARMS"]
MODES = ("fixed", "unrestricted")
SAMPLES = EV["SAMPLES"]
MAX_TOKENS = EV["MAX_TOKENS"]
PREFILL_RATE = 0.33 / 1e6
GENERATED_RATE = 1.005 / 1e6


def call_quote(prompt, tails, mode):
    if mode == "fixed":
        return (len(prompt) * len(tails) + sum(map(len, tails))) * PREFILL_RATE
    return SAMPLES * (len(prompt) * PREFILL_RATE + MAX_TOKENS * GENERATED_RATE)


async def collect(
    service, root, states, panel, tails, tokenizer, renderer, budget, *, supplement
):
    root.mkdir(exist_ok=True)
    jobs, rows = [], []
    for ex, prompt in panel:
        for arm in ARMS if supplement else ARMS[1:]:
            checkpoint = MODEL if arm == "untouched" else states[arm]["sampler"]
            for mode in MODES:
                identity = {
                    "arm": arm,
                    "mode": mode,
                    "checkpoint": checkpoint,
                    "task": ex.task["task_id"],
                    "order": ex.order,
                }
                path = (
                    root / f"{digest([arm, mode, ex.task['task_id'], ex.order])}.json"
                )
                if path.exists():
                    row = json.loads(path.read_text())
                    if any(row[key] != value for key, value in identity.items()):
                        raise ValueError("mismatched evaluation receipt")
                    rows.append(row)
                else:
                    jobs.append((ex, prompt, mode, path, identity))
    clients = {}
    for arm in sorted({identity["arm"] for *_, identity in jobs}):
        options = (
            {"base_model": MODEL}
            if arm == "untouched"
            else {"model_path": states[arm]["sampler"]}
        )
        clients[arm] = await service.create_sampling_client(**options)
    limit = asyncio.Semaphore(EV["PARALLEL"])

    async def evaluate(ex, prompt, mode, path, identity):
        client = clients[identity["arm"]]
        budget.reserve(call_quote(prompt, tails, mode), identity)

        async def probe(tail):
            async with limit:
                probs = await client.compute_logprobs(
                    tinker.ModelInput.from_ints(prompt + tail),
                    prompt_logprobs_last_n=len(tail),
                )
            selected = probs[-len(tail) :]
            if len(probs) != len(prompt) + len(tail) or any(
                p is None or not math.isfinite(p) or p > 0 for p in selected
            ):
                raise ValueError("unaligned fixed-choice continuation probabilities")
            return sum(selected)

        async def generate(index):
            namespace = "v30-supplement" if supplement else "v28-full-development"
            seed = seed_for(namespace, ex.task["task_id"], ex.order, index)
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
            return {
                "index": index,
                "seed": seed,
                "raw": raw,
                "text": text,
                "stop": sequence.stop_reason,
                **vars(grade(ex.task, text, phase="development", clean=clean)),
            }

        if mode == "fixed":
            score = EV["fixed"](ex, await asyncio.gather(*(probe(t) for t in tails)))
        else:
            score = EV["unrestricted"](
                ex, await asyncio.gather(*(generate(i) for i in range(SAMPLES)))
            )
        row = {**score, **identity}
        write(path, row)
        return row

    for offset in range(0, len(jobs), 16):
        rows.extend(
            await asyncio.gather(
                *(evaluate(*job) for job in jobs[offset : offset + 16])
            )
        )
        print(
            f"{root.name} {min(offset + 16, len(jobs))}/{len(jobs)} pending rows evaluated",
            flush=True,
        )
    return rows


def supplement_report(rows, panel, registered_pairs):
    grouped = defaultdict(list)
    for row in rows:
        key = row["task"]
        row = {**row}
        w = (
            np.exp(row["joint_logps"]).reshape(2, 8).sum(0)
            if row["mode"] == "fixed"
            else unrestricted_weights(row, SAMPLES)
        )
        low, high = registered_pairs[key]
        row["pair_weight"] = float(w[low - 1] + w[high - 1])
        row["pair_high_weight"] = float(w[high - 1])
        if row["mode"] == "fixed":
            action_logs = np.logaddexp.reduce(
                np.asarray(row["joint_logps"]).reshape(2, 8), axis=0
            )
            row["pair_probability"] = float(
                np.exp(
                    action_logs[high - 1]
                    - np.logaddexp(action_logs[high - 1], action_logs[low - 1])
                )
            )
            row["pair_mass"] = row["pair_weight"] / row["validity"]
        else:
            row["pair_mass"] = row["pair_weight"]
        grouped[row["mode"], key, row["arm"]].append(row)
    if set(grouped) != set(product(MODES, registered_pairs, ARMS)) or any(
        sorted(r["order"] for r in block) != [0, 4] for block in grouped.values()
    ):
        raise ValueError("incomplete or duplicated matched supplementary panel")
    lineage = {
        e.task["task_id"]: EV["shared"].old.p["ancestry"](e.task) for e, _ in panel
    }
    out = {}
    for mode in MODES:
        table = {}
        for metric in (
            "validity",
            "nominal",
            "yield",
            "pass",
            "regret",
            "conditional",
            "pair_probability",
            "pair_mass",
        ):
            brief = {}
            for key in registered_pairs:
                values = {}
                for arm in ARMS:
                    rs = grouped[mode, key, arm]
                    if mode == "unrestricted" and metric in (
                        "conditional",
                        "pair_probability",
                    ):
                        numerator, denominator = (
                            ("yield", "nominal")
                            if metric == "conditional"
                            else ("pair_high_weight", "pair_weight")
                        )
                        support = sum(r[denominator] for r in rs)
                        value = (
                            sum(r[numerator] for r in rs) / support if support else None
                        )
                    else:
                        order_values = [r[metric] for r in rs]
                        value = mean(order_values) if None not in order_values else None
                    values[arm] = value
                brief[key] = {"lineage": lineage[key], **values}
            effects = {}
            for left, right in combinations(ARMS, 2):
                deltas = defaultdict(list)
                for row in brief.values():
                    if row[left] is not None and row[right] is not None:
                        deltas[row["lineage"]].append(100 * (row[right] - row[left]))
                clusters = np.asarray([mean(deltas[k]) for k in sorted(deltas)])
                details = {
                    "pp": float(clusters.mean()) if clusters.size else None,
                    "paired_briefs": sum(map(len, deltas.values())),
                    "paired_lineages": len(deltas),
                    "lineage_pp": {k: mean(v) for k, v in sorted(deltas.items())},
                }
                # Lineages have equal weight. Inferential output is registered for
                # the single primary contrast and only with full lineage coverage.
                if (
                    mode == "fixed"
                    and metric == "conditional"
                    and (left, right) == ("nominal", "yield")
                    and len(deltas) == len(set(lineage.values()))
                    and details["paired_briefs"] == len(registered_pairs)
                ):
                    rng = np.random.default_rng(30)
                    boot = rng.choice(clusters, size=(10000, len(clusters))).mean(1)
                    flips = np.array(list(product((-1, 1), repeat=len(clusters))))
                    details["lineage_bootstrap_ci95_pp"] = np.quantile(
                        boot, (0.025, 0.975)
                    ).tolist()
                    details["lineage_sign_flip_p"] = float(
                        np.mean(np.abs(flips @ clusters) >= abs(clusters.sum()) - 1e-12)
                    )
                effects[f"{right}-{left}"] = details
            means, coverage = {}, {}
            for arm in ARMS:
                cluster_means = defaultdict(list)
                for row in brief.values():
                    if row[arm] is not None:
                        cluster_means[row["lineage"]].append(row[arm])
                means[arm] = (
                    mean(mean(v) for v in cluster_means.values())
                    if cluster_means
                    else None
                )
                coverage[arm] = sum(map(len, cluster_means.values()))
            table[metric] = {
                "means": means,
                "brief_counts": coverage,
                "by_brief": brief,
                "effects": effects,
            }
        out[mode] = table
    primary = out["fixed"]["conditional"]["effects"]["yield-nominal"]
    corroboration = out["unrestricted"]["conditional"]["effects"]["yield-nominal"]
    out["transfer_criterion_met"] = (
        primary.get("lineage_sign_flip_p", 1) <= 0.05
        and primary["pp"] > 0
        and corroboration["paired_lineages"] == len(set(lineage.values()))
        and corroboration["pp"] > 0
    )
    out["mechanisms"] = factors(rows, panel, samples=SAMPLES)
    return out
