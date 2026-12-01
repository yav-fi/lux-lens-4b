"""Sampled GRPO over the frozen eight-action optical selection task."""

import argparse
import asyncio
import hashlib
import json
import math
from collections import defaultdict
from functools import partial
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import tinker
import torch

from lux_frontier.tinker_backend import MODEL
from lux_frontier.v2.grading import digest, grade, submit
from lux_frontier.v2.rl import seed_for
from research.v27 import experiment as shared

ROOT = Path("outputs/v28")
GROUP = 64
TEMPERATURE = 2.0
EXPLORATION = 0.4
UNIFORM_KL = 0.025
YIELD_WEIGHT = 0.5
LR = 2e-5
RANK = 16
ADAM_BETAS = (0.9, 0.95)
GRAD_CLIP_NORM = 1.0
TTL = 7 * 86400
CAP = 3.5


def rewards(example, arm):
    """Fixed rewards in the displayed ID order."""
    task = example.task
    ids = example.original_ids
    nominal = [grade(task, submit(i), phase="training", mode="nominal") for i in ids]
    base = np.array([g.reward for g in nominal])
    feasible = np.array([g.nominal_pass for g in nominal])
    manufacturing = np.zeros_like(base)
    if arm == "yield" and feasible.any():
        yields = np.array(
            [
                grade(task, submit(i), phase="training").yield_fraction
                for i, good in zip(ids, feasible, strict=True)
                if good
            ]
        )
        manufacturing[feasible] = YIELD_WEIGHT * (yields - yields.mean())
    return base, manufacturing, feasible


def action_logprobs(datum, values):
    if tuple(values.shape) != (datum.model_input.length, 8):
        raise ValueError("Tinker returned an unexpected log-probability shape")
    row = values[-1]
    if not torch.isfinite(row).all() or row.detach().exp().sum() > 1.0001:
        raise ValueError("invalid digit log probabilities")
    return row


def group_loss(logps, base, manufacturing, feasible, uniforms):
    """Sample from the behavior policy and return a differentiable GRPO loss."""
    log_policy = (logps / TEMPERATURE).log_softmax(0)
    policy = log_policy.detach().double().exp().numpy()
    behavior = (1 - EXPLORATION) * policy + EXPLORATION / 8
    behavior /= behavior.sum()
    cdf = np.cumsum(behavior)
    cdf[-1] = 1.0
    actions = np.searchsorted(cdf, uniforms, side="right")
    counts = np.bincount(actions, minlength=8)
    ratio = (
        log_policy[actions] - log_policy.new_tensor(np.log(behavior[actions]))
    ).exp()

    base_sample, yield_sample = base[actions], manufacturing[actions]
    sampled = base_sample + yield_sample
    # Leave-one-out group centering equals mean centering times G/(G-1).
    # Each draw's baseline is independent of that draw under IID behavior sampling.
    advantage = (sampled - sampled.mean()) * (len(actions) / (len(actions) - 1))
    loss = -(ratio * log_policy.new_tensor(advantage)).mean()
    kl = -math.log(8) - log_policy.mean()
    # Estimate the manufacturing-only contribution in constrained logit space.
    yield_advantage = (yield_sample - yield_sample.mean()) * (
        len(actions) / (len(actions) - 1)
    )
    weighted = yield_advantage * ratio.detach().double().numpy() / len(actions)
    yield_gradient = (
        np.bincount(actions, weights=weighted, minlength=8) - policy * weighted.sum()
    )
    info = {
        "actions": actions.tolist(),
        "counts": counts.tolist(),
        "policy": policy.tolist(),
        "behavior": behavior.tolist(),
        "mean_reward": float(sampled.mean()),
        "reward_span": float(np.ptp(sampled)),
        "manufacturing_span": float(np.ptp(yield_sample)),
        "manufacturing_logit_gradient_l1": float(
            np.abs(yield_gradient).sum() / TEMPERATURE
        ),
        "sampled_feasible": int(feasible[actions].sum()),
        "uniform_kl": kl.detach().item(),
        "kl_logit_gradient_l1": float(
            UNIFORM_KL * np.abs(policy - 1 / 8).sum() / TEMPERATURE
        ),
    }
    return loss + UNIFORM_KL * kl, info


def objective(data, token_logps, *, batch, arm, step, diagnostics):
    total = []
    for datum, values, example in zip(data, token_logps, batch, strict=True):
        seed = seed_for("v28-group", shared.SEED, step, example.task["task_id"])
        uniforms = np.random.default_rng(seed).random(GROUP)
        loss, info = group_loss(
            action_logprobs(datum, values), *rewards(example, arm), uniforms
        )
        diagnostics.append(
            {
                **info,
                "task": example.task["task_id"],
                "epoch": example.order + 1,
                "id_map": example.original_ids,
                "seed": seed,
            }
        )
        total.append(loss)
    return torch.stack(total).mean(), {}


def score(example, raw_logps):
    tempered = np.asarray(raw_logps, dtype=float) / TEMPERATURE
    result = shared.metrics(example, tempered - np.logaddexp.reduce(tempered))
    result["digit_mass"] = float(np.exp(raw_logps).sum())
    result["raw_logps"] = list(map(float, raw_logps))
    result["untempered"] = shared.metrics(example, raw_logps)
    return result


def quote(digits, batches, panel, baseline):
    training = sum(len(e.tokens) for b in batches for e in b)
    evaluation = sum(len(e.tokens) for e in panel)
    schedule = [
        [(digest(e.task), digest(e.tokens), e.original_ids) for e in b] for b in batches
    ]
    token_usd = (2 * training + evaluation) * shared.RATE
    return {
        "model": MODEL,
        "seed": shared.SEED,
        "rank": RANK,
        "lr": LR,
        "adam_betas": list(ADAM_BETAS),
        "grad_clip_norm": GRAD_CLIP_NORM,
        "checkpoint_ttl_seconds": TTL,
        "group_size": GROUP,
        "temperature": TEMPERATURE,
        "exploration": EXPLORATION,
        "uniform_kl": UNIFORM_KL,
        "yield_weight": YIELD_WEIGHT,
        "updates": len(batches),
        "groups": sum(map(len, batches)),
        "digits": digits,
        "forward_tokens": training + evaluation,
        "forward_backward_tokens": training,
        "train_schedule": digest(schedule),
        "panel": digest([(digest(e.task), digest(e.tokens)) for e in panel]),
        "baseline": digest([baseline[e.task["task_id"], e.order] for e in panel]),
        "sources": {
            f"{p.parent.name}/{p.name}": hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (Path(__file__), Path(shared.__file__))
        },
        "versions": {
            "tinker": tinker.__version__,
            "numpy": np.__version__,
            "torch": str(torch.__version__),
        },
        "token_usd_per_arm": token_usd,
        "application_estimate_per_arm": 3 * token_usd + 0.10,
        "application_cap_per_arm": CAP,
    }


async def execute(arm, digits, batches, panel, plan):
    from tinker.auth import tinker_has_credentials

    if plan["application_estimate_per_arm"] > CAP:
        raise ValueError("quote exceeds application cap")
    if not tinker_has_credentials():
        raise ValueError("Tinker credentials unavailable")
    other = ROOT / next(a for a in shared.ARMS if a != arm) / "plan.json"
    if other.exists() and json.loads(other.read_text()) != plan:
        raise ValueError("other arm has a different frozen plan")
    path = ROOT / arm
    path.mkdir(parents=True, exist_ok=False)
    (path / "plan.json").write_text(json.dumps(plan, indent=2))
    ledger = path / "ledger.jsonl"
    start = perf_counter()
    service = tinker.ServiceClient()
    status = "errored"
    try:
        client = await service.create_lora_training_client(
            base_model=MODEL, rank=RANK, seed=shared.SEED
        )
        optimizer = tinker.AdamParams(
            learning_rate=LR,
            beta1=ADAM_BETAS[0],
            beta2=ADAM_BETAS[1],
            grad_clip_norm=GRAD_CLIP_NORM,
        )
        for step, batch in enumerate(batches, 1):
            data = [e.datum(digits, np.ones(8) / 8) for e in batch]
            diagnostics = []
            callback = partial(
                objective, batch=batch, arm=arm, step=step, diagnostics=diagnostics
            )
            shared.append(
                ledger,
                {
                    "step": step,
                    "reserved_tokens": 2 * sum(len(e.tokens) for e in batch),
                },
            )
            out = await client.forward_backward_custom(data, callback)
            if len(diagnostics) != len(batch) or not math.isfinite(
                out.metrics["loss:sum"]
            ):
                raise ValueError("incomplete GRPO gradient calculation")
            shared.append(
                ledger,
                {"gradient_step": step, "groups": diagnostics, "metrics": out.metrics},
            )
            await client.optim_step(optimizer)
            shared.append(ledger, {"updated": step})
            print(f"{arm} update {step}/{len(batches)}", flush=True)

        checkpoint = await client.save_weights_for_sampler(
            name="v28-final", ttl_seconds=TTL
        )
        shared.append(ledger, {"checkpoint": checkpoint.path, "ttl_seconds": TTL})
        for i in range(0, len(panel), shared.BATCH):
            batch = panel[i : i + shared.BATCH]
            data = [e.datum(digits, np.ones(8) / 8) for e in batch]
            shared.append(
                ledger,
                {"reserved_tokens": sum(len(e.tokens) for e in batch), "evaluation": i},
            )
            out = await client.forward(data, "cross_entropy")
            for e, datum, row in zip(batch, data, out.loss_fn_outputs, strict=True):
                values = action_logprobs(datum, row["logprobs"].to_torch()).numpy()
                shared.append(path / "evaluation.jsonl", score(e, values))
        shared.append(
            ledger, {"completed": True, "elapsed_seconds": perf_counter() - start}
        )
        status = "success"
    finally:
        await service.close(status)


def report(batches, panel, baseline, plan):
    results = {
        "base": [
            score(
                e,
                np.array(
                    [
                        p[4]
                        for p in baseline[e.task["task_id"], e.order][
                            "per_token_logps"
                        ][:8]
                    ]
                ),
            )
            for e in panel
        ]
    }
    for arm in shared.ARMS:
        path = ROOT / arm
        ledger = shared.old.p["rows"](path / "ledger.jsonl")
        if (
            json.loads((path / "plan.json").read_text()) != plan
            or not ledger[-1].get("completed")
            or [r["updated"] for r in ledger if "updated" in r]
            != list(range(1, plan["updates"] + 1))
        ):
            raise ValueError("run or dose mismatch")
        rows = shared.old.p["rows"](path / "evaluation.jsonl")
        if [(r["task"], r["order"]) for r in rows] != [
            (e.task["task_id"], e.order) for e in panel
        ]:
            raise ValueError("evaluation panel mismatch")
        results[arm] = rows
        print(
            arm,
            "token USD",
            sum(r.get("reserved_tokens", 0) for r in ledger) * shared.RATE,
            "elapsed seconds",
            round(ledger[-1]["elapsed_seconds"]),
        )
        summaries = defaultdict(list)
        groups = [g for r in ledger if "groups" in r for g in r["groups"]]
        examples = [e for batch in batches for e in batch]
        for g, e in zip(groups, examples, strict=True):
            if g["task"] != e.task["task_id"] or g["epoch"] != e.order + 1:
                raise ValueError("group schedule mismatch")
            category = shared.old.category(e.task)
            pairs = shared.old.contrasts(e.task, "training")
            observed = {i for i, n in zip(g["id_map"], g["counts"], strict=True) if n}
            replicated_pair = any({p["high"], p["low"]} <= observed for p in pairs)
            summaries[g["epoch"], category].append(
                (
                    len(observed),
                    max(g["policy"]),
                    g["reward_span"] > 0,
                    replicated_pair,
                    g["manufacturing_logit_gradient_l1"],
                    g["kl_logit_gradient_l1"],
                )
            )
        for key, records in sorted(summaries.items()):
            print(
                arm,
                key,
                len(records),
                "means of distinct actions / policy max / nonconstant reward / "
                "replicated pair observed / manufacturing gradient L1 / KL gradient L1",
                np.mean(records, axis=0).tolist(),
            )

    for arm, rows in results.items():
        for name, selected in (("T=2", rows), ("T=1", [r["untempered"] for r in rows])):
            print(
                arm,
                name,
                {
                    **{
                        m: mean(r[m] for r in selected)
                        for m in (
                            "digit_mass",
                            "feasible",
                            "expected_yield",
                            "passed",
                            "yield_regret",
                        )
                    },
                    "contrast_conditional": mean(
                        r["conditional"] for r in selected if r["contrast"]
                    ),
                },
            )
    briefs = defaultdict(list)
    for y, n in zip(results["yield"], results["nominal"], strict=True):
        if y["contrast"]:
            briefs[y["lineage"], y["task"]].append(y["conditional"] - n["conditional"])
    paired = {key: mean(values) for key, values in briefs.items()}
    if len(paired) != 5:
        raise ValueError("unexpected contrast set")
    lineages = {
        lineage: mean(
            delta for (family, _), delta in paired.items() if family == lineage
        )
        for lineage, _ in paired
    }
    primary = mean(paired.values())
    delta_yield = mean(r["expected_yield"] for r in results["yield"]) - mean(
        r["expected_yield"] for r in results["nominal"]
    )
    print("T=2 paired contrast differences", paired, "lineage differences", lineages)
    print("T=2 primary difference", primary, "overall yield difference", delta_yield)
    print(
        "advance to independent confirmation",
        primary > 0 and sum(d > 0 for d in lineages.values()) >= 2 and delta_yield >= 0,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "smoke", "run", "report"))
    parser.add_argument("--arm", choices=shared.ARMS)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.command == "run" and (not args.arm or not args.execute):
        parser.error("run requires --arm and --execute")
    digits, batches, panel, baseline = shared.prepare()
    plan = quote(digits, batches, panel, baseline)
    print(json.dumps(plan, indent=2), flush=True)
    if args.command == "run":
        asyncio.run(execute(args.arm, digits, batches, panel, plan))
    elif args.command == "report":
        report(batches, panel, baseline, plan)
    elif args.command == "smoke":
        from research.v28.smoke import check

        check(digits, batches, panel, baseline)


if __name__ == "__main__":
    main()
