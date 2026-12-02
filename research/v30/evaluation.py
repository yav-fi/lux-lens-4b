"""Matched fixed-path and unrestricted V3 evaluation."""

import asyncio
import json
import math
import runpy
from collections import defaultdict
from dataclasses import replace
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
from research.v30.physics import means as draw_means

EV = runpy.run_path("research/v28-eval/evaluate.py")
ARMS = EV["ARMS"]
MODES = ("fixed", "unrestricted")
SAMPLES = EV["SAMPLES"]
MAX_TOKENS = EV["MAX_TOKENS"]
PREFILL_RATE = 0.33 / 1e6
GENERATED_RATE = 1.005 / 1e6
FORMS = ("compact", "spaced", "equal_prefix")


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
            return selected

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
            token_logps = await asyncio.gather(*(probe(t) for t in tails))
            score = fixed_receipt(ex, token_logps)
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


def fixed_receipt(example, token_logps):
    return {
        **EV["fixed"](example, [sum(path) for path in token_logps]),
        "token_logps": token_logps,
    }


def forced_probabilities(row, tails):
    paths = row.get("token_logps")
    if paths is None:
        return {}
    if any(
        len(logps) != len(tail) or any(not math.isfinite(p) or p > 0 for p in logps)
        for logps, tail in zip(paths, tails, strict=True)
    ) or not np.allclose(
        [sum(path) for path in paths], row["joint_logps"], rtol=0, atol=1e-12
    ):
        raise ValueError("invalid token-level fixed-choice receipt")
    # The plan verifies that each tail ends with digit, closing brace, and stop.
    digits = np.asarray([path[-3] for path in paths]).reshape(2, 8)
    probabilities = np.exp(digits - np.logaddexp.reduce(digits, axis=1, keepdims=True))
    return dict(zip(FORMS, (*probabilities, probabilities.mean(axis=0)), strict=True))


def paired_sensitivity(table, *, equal_lineages):
    result = {}
    lineages = sorted({r["lineage"] for r in table.values()})
    for right, left in combinations(ARMS, 2):
        groups = defaultdict(list)
        paired = []
        for task, row in table.items():
            if row[left] is not None and row[right] is not None:
                groups[row["lineage"]].append(100 * (row[left] - row[right]))
                paired.append(task)
        dropped = {}
        for lineage in lineages:
            remaining = [deltas for name, deltas in groups.items() if name != lineage]
            n = sum(map(len, remaining))
            if not n:
                pp = None
            elif equal_lineages:
                pp = mean(mean(deltas) for deltas in remaining)
            else:
                pp = sum(map(sum, remaining)) / n
            dropped[lineage] = {
                "pp": pp,
                "paired_briefs": n,
                "paired_lineages": len(remaining),
            }
        result[f"{left}-{right}"] = {
            "eligible_briefs": len(table),
            "jointly_estimable_brief_ids": sorted(paired),
            "leave_one_lineage_out": dropped,
        }
    return result


def descriptive_scores(rows, metric, *, equal_lineages, contrasts_only=False):
    expected = {
        r["task"]: r["lineage"] for r in rows if r["contrast"] or not contrasts_only
    }
    orders = defaultdict(list)
    for row in rows:
        if row["task"] in expected:
            orders[row["task"], row["arm"]].append(row[metric])
    by_brief = {}
    for task, lineage in expected.items():
        values = {}
        for arm in ARMS:
            scores = orders[task, arm]
            values[arm] = (
                mean(scores) if len(scores) == 2 and None not in scores else None
            )
        by_brief[task] = {
            "lineage": lineage,
            **values,
            "differences": {
                f"{b}-{a}": 100 * (values[b] - values[a])
                if values[b] is not None and values[a] is not None
                else None
                for a, b in combinations(ARMS, 2)
            },
        }

    def aggregate(items):
        clusters = defaultdict(list)
        for lineage, value in items:
            if value is not None:
                clusters[lineage].append(value)
        if not clusters:
            return None
        if equal_lineages:
            return mean(mean(values) for values in clusters.values())
        return sum(map(sum, clusters.values())) / sum(map(len, clusters.values()))

    return {
        "means": {
            a: aggregate((r["lineage"], r[a]) for r in by_brief.values()) for a in ARMS
        },
        "by_brief": by_brief,
        "effects": {
            pair: {
                "pp": aggregate(
                    (r["lineage"], r["differences"][pair]) for r in by_brief.values()
                ),
                "paired_briefs": len(details["jointly_estimable_brief_ids"]),
                **details,
            }
            for pair, details in paired_sensitivity(
                by_brief, equal_lineages=equal_lineages
            ).items()
        },
    }


def rescore_legacy(rows, examples, draws):
    fresh = {}
    for key, example in examples.items():
        outcomes = {}
        for i, outcome in example.task["outcomes"].items():
            bits = draws[key[0]]["passes"].get(i)
            outcomes[i] = (
                {
                    **outcome,
                    "simulations": {
                        **outcome["simulations"],
                        "development": {
                            "passed": sum(bits),
                            "tested": len(bits),
                        },
                    },
                }
                if bits is not None
                else outcome
            )
        fresh[key] = replace(example, task={**example.task, "outcomes": outcomes})
    rescored = []
    for row in rows:
        key = (row["task"], row["order"])
        if row["mode"] == "fixed":
            weights = np.exp(row["joint_logps"]).reshape(2, 8).sum(0)
            weights /= weights.sum()
        else:
            weights = unrestricted_weights(row, SAMPLES)
        rescored.append(
            {
                **row,
                **EV["evaluate"](fresh[key], weights, row["validity"]),
                # Contrast eligibility was registered on the historical streams.
                "contrast": row["contrast"],
            }
        )
    return rescored


def add_yield_diagnostics(report, rows, *, equal_lineages):
    for mode in MODES:
        for metric in ("yield", "conditional"):
            table = report[mode][metric]
            extras = paired_sensitivity(
                table["by_brief"], equal_lineages=equal_lineages
            )
            for pair, details in extras.items():
                table["effects"][pair].update(details)
        # Outside the enumerated forms, fixed-path yield is unobserved. This
        # contribution counts that residual probability as zero.
        report[mode]["unconditional_yield"] = descriptive_scores(
            [
                {
                    **r,
                    "unconditional_yield": r["yield"] * r["validity"]
                    if mode == "fixed"
                    else r["yield"],
                }
                for r in rows
                if r["mode"] == mode
            ],
            "unconditional_yield",
            equal_lineages=equal_lineages,
        )
    return report


def forced_report(rows, examples, tails, *, fresh=None):
    presentations = []
    coverage = {a: 0 for a in ARMS}
    scores = defaultdict(list)
    registered_stream = "historical" if fresh is not None else "supplement_scoring"
    for row in rows:
        if row["mode"] != "fixed":
            continue
        key = (row["task"], row["order"])
        example = examples[key]
        p = forced_probabilities(row, tails)
        identity = {k: row[k] for k in ("task", "order", "arm", "lineage", "contrast")}
        presentations.append(
            {
                **identity,
                "candidate_probabilities": {
                    name: p[name].tolist() if p else None for name in FORMS
                },
            }
        )
        coverage[row["arm"]] += bool(p)
        for stream in (
            (registered_stream, "fresh") if fresh is not None else (registered_stream,)
        ):
            grades = EV["shared"].old.graded(example.task, "development")
            feasible = [g.nominal_pass for g in grades]
            build_yields = (
                draw_means(fresh[key[0]])
                if stream == "fresh"
                else {g.starter_id: g.yield_fraction for g in grades}
            )
            for form in FORMS:
                y = (
                    float(p[form] @ [build_yields.get(i, 0.0) for i in range(1, 9)])
                    if p
                    else None
                )
                nominal = float(p[form] @ feasible) if p else None
                scores[stream, form].append(
                    {
                        **identity,
                        "yield": y,
                        "nominal": nominal,
                        "conditional": y / nominal if nominal else None,
                    }
                )
    result = defaultdict(dict)
    for (stream, form), entries in scores.items():
        result[stream][form] = {
            metric: descriptive_scores(
                entries,
                metric,
                equal_lineages=fresh is None,
                contrasts_only=metric == "conditional" and fresh is not None,
            )
            for metric in ("nominal", "yield", "conditional")
        }
    return {
        "presentations_with_token_logps": coverage,
        "legacy_untouched_source": "archived joint paths; token log probabilities unavailable"
        if fresh is not None
        else None,
        "presentations": presentations,
        "scores": dict(result),
    }


def evaluation_reports(
    legacy_rows, supplement_rows, legacy, panel, pairs, tails, fresh
):
    legacy_examples = {(e.task["task_id"], e.order): e for e, _ in legacy}
    supplemental_examples = {(e.task["task_id"], e.order): e for e, _ in panel}
    contrasts = {
        e.task["task_id"]
        for e, _ in legacy
        if EV["shared"].old.contrasts(e.task, "development")
    }
    if len(contrasts) != 5 or any(
        r["contrast"] != (r["task"] in contrasts) for r in legacy_rows
    ):
        raise ValueError("legacy contrast roster differs from the registered five")
    historical = EV["consolidated"](legacy_rows)
    fresh_rows = rescore_legacy(legacy_rows, legacy_examples, fresh)
    return {
        "development": add_yield_diagnostics(
            historical, legacy_rows, equal_lineages=False
        ),
        "development_fresh": add_yield_diagnostics(
            EV["consolidated"](fresh_rows), fresh_rows, equal_lineages=False
        ),
        "supplement": add_yield_diagnostics(
            supplement_report(supplement_rows, panel, pairs),
            supplement_rows,
            equal_lineages=True,
        ),
        "forced_digit": {
            "legacy": forced_report(legacy_rows, legacy_examples, tails, fresh=fresh),
            "supplement": forced_report(supplement_rows, supplemental_examples, tails),
        },
    }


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
