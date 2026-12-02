"""V3.0 matched sampled GRPO with independently replicated manufacturing rewards."""

import argparse
import asyncio
import fcntl
import hashlib
import json
import math
import random
import re
from functools import partial
from pathlib import Path
from statistics import mean

import numpy as np
import tinker
import torch

from lux_frontier.v2.benchmark import render
from lux_frontier.v2.grading import digest, load_envelope
from lux_frontier.v2.rl import seed_for
from research.v27 import experiment as shared
from research.v28 import experiment as grpo
from research.v29.continue_run import read, write
from research.v30 import evaluation, physics
from research.v30.diagnostics import factors

ROOT = physics.ROOT
ARMS = shared.ARMS
UPDATES = 36
INTERVAL = 6
RECOVERY_TTL = 2 * 86400
MILESTONE_TTL = 30 * 86400
GAP_WEIGHT = 1.25
GAP_CAP = 0.45
BUDGET_USD = 12.0
RECOVERY_NAME = re.compile(r"v30-recovery-(006|012|018|024|030)")
ARCHIVE = Path("outputs/v28-full-development")
FREEZE = Path(__file__).with_name("freeze.json")
EVALUATION_AMENDMENT = "2026-12-02"


def rewards(example, arm, tiers):
    base, _, feasible = grpo.rewards(example, "nominal")
    bonus = np.zeros(8)
    tier = tiers.get(example.task["task_id"])
    if arm == "yield" and tier and tier["qualified"]:
        high = np.array([i in tier["high"] for i in example.original_ids])
        bonus[feasible] = high[feasible] - high[feasible].mean()
        bonus *= min(GAP_CAP, GAP_WEIGHT * tier["fresh_min_gap"])
    return base, bonus, feasible


def gradient_l1(reward, info):
    actions = np.asarray(info["actions"])
    p = np.asarray(info["policy"])
    behavior = np.asarray(info["behavior"])
    chosen = reward[actions]
    weights = (
        (chosen - chosen.mean()) * p[actions] / behavior[actions] / (len(actions) - 1)
    )
    return float(
        np.abs(
            np.bincount(actions, weights=weights, minlength=8) - p * weights.sum()
        ).sum()
        / grpo.TEMPERATURE
    )


def objective(data, token_logps, *, batch, arm, tiers, step, observations):
    losses = []
    for datum, values, (ex, form, display) in zip(
        data, token_logps, batch, strict=True
    ):
        key = ex.task["task_id"]
        seed = seed_for("v30-group", shared.SEED, step, key)
        uniforms = np.random.default_rng(seed).random(grpo.GROUP)
        base, bonus, feasible = rewards(ex, arm, tiers)
        logps = grpo.action_logprobs(datum, values)
        loss, info = grpo.group_loss(logps, base, bonus, feasible, uniforms)
        losses.append(loss)
        policy = np.asarray(info["policy"])
        train_yields = physics.yields(ex.task, "training")
        expected_yield = float(policy @ [train_yields[i] for i in ex.original_ids])
        p_feasible = float(policy @ feasible)
        t1 = shared.softmax(logps.detach().double().numpy())
        tier = tiers.get(key, {})
        covered = tier.get("qualified", False) and all(
            any(info["counts"][ex.original_ids.index(i)] for i in tier[group])
            for group in ("low", "high")
        )
        observations.append(
            {
                **info,
                "task": key,
                "epoch": ex.order,
                "format": form,
                "seed": seed,
                "id_map": ex.original_ids,
                "display": display,
                "nominal_logit_gradient_l1": gradient_l1(base, info),
                "valid_digit_mass": float(logps.detach().exp().sum()),
                "target_max_probability": float(max(policy)),
                "untempered_max_probability": float(max(t1)),
                "first_position_mass": float(policy[display[0] - 1]),
                "first_half_mass": float(policy[np.asarray(display[:4]) - 1].sum()),
                "expected_training_nominal": p_feasible,
                "expected_training_yield": expected_yield,
                "conditional_training_yield": expected_yield / p_feasible
                if p_feasible
                else None,
                "qualified_tier": tier.get("qualified", False),
                "tier_observed": covered,
            }
        )
    return torch.stack(losses).mean(), {}


def tokenize(task, candidates, renderer):
    prompt = render(dict(task, candidates=candidates), "full", format_example=True)
    return renderer.build_generation_prompt(
        [{"role": "user", "content": prompt}]
    ).to_ints()


def schedule(train, renderer, prefixes):
    roster = sorted(train, key=lambda task: task["task_id"])
    rng = random.Random(seed_for("v30-first-order", shared.SEED))
    rng.shuffle(roster)
    epochs = ([], [])
    for index, task in enumerate(roster):
        candidates = list(task["candidates"])
        rng.shuffle(candidates)
        labels = rng.sample(range(1, 9), 8)
        first = [(c, i) for c, i in zip(candidates, labels, strict=True)]
        second = [(c, (i + 3) % 8 + 1) for c, i in first[4:] + first[:4]]
        for epoch, presentation in enumerate((first, second)):
            form = (index + epoch) % 2
            shown = [dict(c, id=i) for c, i in presentation]
            original = [
                c["id"] for c, _ in sorted(presentation, key=lambda pair: pair[1])
            ]
            tokens = tokenize(task, shown, renderer) + prefixes[form]
            ex = shared.Example(task, tokens, original, epoch + 1)
            epochs[epoch].append(
                (ex, ("compact", "spaced")[form], [c["id"] for c in shown])
            )
    # Preserve the matching and the complement across epochs. Shuffle batch order
    # for epoch two so the second pass does not replay the optimizer sequence.
    batches = []
    for epoch in epochs:
        work = [epoch[i : i + shared.BATCH] for i in range(0, len(epoch), shared.BATCH)]
        rng.shuffle(work)
        batches.extend(work)
    if len(batches) != UPDATES:
        raise ValueError("unexpected update count")
    return batches


def baseline_rows(panel):
    archived = read(ARCHIVE / "rows.jsonl")
    old_plan = json.loads(Path("outputs/v29/plan.json").read_text())
    if digest(archived) != old_plan["archive"]:
        raise ValueError("historical evaluator archive changed")
    rows = [r for r in archived if r["arm"] == "untouched"]
    expected = {
        (mode, ex.task["task_id"], ex.order)
        for ex, _ in panel
        for mode in evaluation.MODES
    }
    if (
        len(rows) != len(expected)
        or {(r["mode"], r["task"], r["order"]) for r in rows} != expected
    ):
        raise ValueError("archived base panel differs from the V3 legacy panel")
    return rows


def prepare(*, require_freeze=False):
    train, dev, _ = physics.frozen_data()
    evidence = load_envelope(ROOT / "evidence.json", "evidence")
    supplemental = physics.check_evidence(train, dev, evidence)
    evidence_content = digest({k: v for k, v in evidence.items() if k != "source"})
    freeze = json.loads(FREEZE.read_text()) if FREEZE.exists() else None
    if require_freeze and freeze is None:
        raise ValueError("V3 research freeze record is unavailable")
    if freeze and freeze["evidence_content_sha256"] != evidence_content:
        raise ValueError("V3 evidence differs from the research freeze")
    legacy, tails, tokenizer, renderer = evaluation.EV["setup"]()
    baseline = baseline_rows(legacy)
    digits = [
        tokenizer.encode(str(i), add_special_tokens=False)[0] for i in range(1, 9)
    ]
    prefixes = [tails[0][:-3], tails[8][:-3]]
    if any(
        tail != prefix + [digit] + tails[0][-2:]
        for form, prefix in enumerate(prefixes)
        for digit, tail in zip(digits, tails[form * 8 : (form + 1) * 8], strict=True)
    ):
        raise ValueError("JSON digit token boundary changed")
    batches = schedule(train, renderer, prefixes)
    panel = []
    for task in supplemental:
        cs = task["candidates"]
        for offset in (0, 4):
            tokens = tokenize(task, cs[offset:] + cs[:offset], renderer)
            panel.append(
                (shared.Example(task, tokens, list(range(1, 9)), offset), tokens)
            )
    keys = {
        r["task"]["task_id"]: (r["low"], r["high"])
        for r in evidence["panel"]
        if "task" in r
    }
    training_tokens = sum(len(ex.tokens) for batch in batches for ex, _, _ in batch)
    training_usd = 2 * len(ARMS) * training_tokens * shared.RATE
    eval_usd = sum(
        arm_count * evaluation.call_quote(prompt, tails, mode)
        for cohort, arm_count in ((legacy, 2), (panel, 3))
        for _, prompt in cohort
        for mode in evaluation.MODES
    )
    plan = {
        "version": "3.0",
        "evaluation_amendment": EVALUATION_AMENDMENT,
        "model": grpo.MODEL,
        "seed": shared.SEED,
        "rank": grpo.RANK,
        "learning_rate": grpo.LR,
        "adam_betas": list(grpo.ADAM_BETAS),
        "clip_norm": grpo.GRAD_CLIP_NORM,
        "updates": UPDATES,
        "group_size": grpo.GROUP,
        "temperature": grpo.TEMPERATURE,
        "unrestricted_temperature": 1,
        "unrestricted_samples_per_order": evaluation.SAMPLES,
        "max_generated_tokens": evaluation.MAX_TOKENS,
        "exploration": grpo.EXPLORATION,
        "uniform_kl": grpo.UNIFORM_KL,
        "manufacturing_gap_weight": GAP_WEIGHT,
        "manufacturing_gap_cap": GAP_CAP,
        "training_briefs": len(train),
        "verified_tier_briefs": sum(x["qualified"] for x in evidence["tiers"].values()),
        "training_presentations": sum(map(len, batches)),
        "training_tokens_per_arm_per_pass": training_tokens,
        "legacy_briefs": len(legacy) // 2,
        "supplement_briefs": len(panel) // 2,
        "supplement_lineages": len(
            {physics.old.p["ancestry"](t) for t in supplemental}
        ),
        "evidence": digest(evidence),
        "evidence_content": evidence_content,
        "untouched_archive": digest(baseline),
        "training_schedule": digest(
            [
                [
                    (digest(ex.task), digest(ex.tokens), ex.original_ids, form, display)
                    for ex, form, display in batch
                ]
                for batch in batches
            ]
        ),
        "panels": digest(
            [
                (digest(ex.task), ex.order, digest(tokens))
                for ex, tokens in legacy + panel
            ]
        ),
        "action_digits": digits,
        "fixed_tails": tails,
        "recovery_interval": INTERVAL,
        "recovery_ttl_seconds": RECOVERY_TTL,
        "milestone_ttl_seconds": MILESTONE_TTL,
        "training_usd": training_usd,
        "evaluation_usd": eval_usd,
        "uncached_token_usd": training_usd + eval_usd,
        "token_reservation_cap_usd": BUDGET_USD,
        "rates_usd_per_million": {
            "train_per_pass": shared.RATE * 1e6,
            "eval_prefill": evaluation.PREFILL_RATE * 1e6,
            "eval_generated": evaluation.GENERATED_RATE * 1e6,
        },
        "versions": {
            "tinker": tinker.__version__,
            "numpy": np.__version__,
            "torch": str(torch.__version__),
        },
        "source_hashes": {
            p.resolve().relative_to(Path.cwd().resolve()).as_posix(): hashlib.sha256(
                p.read_bytes()
            ).hexdigest()
            for p in (
                *sorted(Path(__file__).parent.glob("*.py")),
                FREEZE.with_name("PROTOCOL.md"),
                FREEZE.with_name("EVALUATION_AMENDMENT.md"),
                Path(grpo.__file__),
                Path(shared.__file__),
                Path("research/v28-eval/evaluate.py"),
                Path("lux_frontier/v2/grading.py"),
            )
        },
    }
    if freeze and freeze["method_sha256"] != method_digest(plan):
        raise ValueError("V3 execution plan differs from the research freeze")
    if plan["uncached_token_usd"] > BUDGET_USD:
        raise ValueError("V3 quote exceeds the application reservation cap")
    return (
        plan,
        batches,
        legacy,
        panel,
        baseline,
        tokenizer,
        renderer,
        evidence["tiers"],
        keys,
        evidence["development_draws"],
    )


def method_digest(plan):
    # The evidence content is frozen. Its local optics cache provenance may
    # include the Git commit and differs across otherwise identical checkouts.
    return digest({k: v for k, v in plan.items() if k != "evidence"})


class Budget:
    def __init__(self, path):
        self.path = path
        self.spent = sum(r["max_token_usd"] for r in read(path))

    def reserve(self, usd, purpose):
        if self.spent + usd > BUDGET_USD:
            raise ValueError("V3 token reservation cap reached")
        shared.append(self.path, {**purpose, "max_token_usd": usd})
        self.spent += usd


def progress(arm):
    path = ROOT / f"{arm}-progress.json"
    return json.loads(path.read_text()) if path.exists() else {"step": 0}


def is_recovery(path, known_runs):
    if not path.startswith("tinker://"):
        return False
    parts = path.removeprefix("tinker://").split("/")
    return (
        len(parts) == 3
        and parts[0] in known_runs
        and parts[1] == "weights"
        and RECOVERY_NAME.fullmatch(parts[2]) is not None
    )


def cleanup_candidates(inventory, known_runs, protected):
    return [
        c.tinker_path
        for c in inventory
        if c.checkpoint_type == "training"
        and c.tinker_path not in protected
        and is_recovery(c.tinker_path, known_runs)
    ]


async def prune(rest):
    protected = {
        p[k]
        for arm in ARMS
        if (p := progress(arm))["step"]
        for k in ("state", "sampler")
        if k in p
    }
    runs = {r["run"] for r in read(ROOT / "training-runs.jsonl")}
    inventories = await asyncio.gather(
        *(rest.list_checkpoints(run) for run in sorted(runs))
    )
    inventory = [c for listing in inventories for c in listing.checkpoints]
    missing = protected - {c.tinker_path for c in inventory}
    if missing:
        raise ValueError("committed V3 state missing from inventory; recovery halted")
    for path in cleanup_candidates(inventory, runs, protected):
        await rest.delete_checkpoint_from_tinker_path(path)
        print(f"Deleted superseded V3 recovery state {path}", flush=True)


async def train(service, rest, arm, batches, digits, tiers, budget):
    path = ROOT / f"{arm}-progress.json"
    state = progress(arm)
    if "sampler" in state:
        return state
    if state["step"]:
        client = await service.create_training_client_from_state_with_optimizer(
            state["state"]
        )
    else:
        client = await service.create_lora_training_client(
            base_model=grpo.MODEL,
            rank=grpo.RANK,
            seed=shared.SEED,
        )
    shared.append(
        ROOT / "training-runs.jsonl", {"arm": arm, "run": str(client.model_id)}
    )
    optimizer = tinker.AdamParams(
        learning_rate=grpo.LR,
        beta1=grpo.ADAM_BETAS[0],
        beta2=grpo.ADAM_BETAS[1],
        grad_clip_norm=grpo.GRAD_CLIP_NORM,
    )
    for step in range(state["step"] + 1, UPDATES + 1):
        batch = batches[step - 1]
        budget.reserve(
            2 * sum(len(ex.tokens) for ex, _, _ in batch) * shared.RATE,
            {"arm": arm, "step": step},
        )
        data = [ex.datum(digits, np.ones(8) / 8) for ex, _, _ in batch]
        observations = []
        callback = partial(
            objective,
            batch=batch,
            arm=arm,
            tiers=tiers,
            step=step,
            observations=observations,
        )
        result = await client.forward_backward_custom(data, callback)
        if len(observations) != len(batch) or not math.isfinite(
            result.metrics["loss:sum"]
        ):
            raise ValueError("incomplete custom policy gradient")
        await client.optim_step(optimizer)
        shared.append(
            ROOT / f"{arm}-journal.jsonl", {"step": step, "groups": observations}
        )
        print(f"{arm} update {step}/{UPDATES}", flush=True)
        if step % INTERVAL == 0:
            final = step == UPDATES
            saved = await client.save_state(
                name="v30-milestone-036" if final else f"v30-recovery-{step:03d}",
                ttl_seconds=MILESTONE_TTL if final else RECOVERY_TTL,
            )
            previous = state
            state = {"step": step, "state": saved.path}
            write(path, state)
            old_path = previous.get("state")
            known_runs = {r["run"] for r in read(ROOT / "training-runs.jsonl")}
            if (
                old_path
                and old_path != saved.path
                and is_recovery(old_path, known_runs)
            ):
                await rest.delete_checkpoint_from_tinker_path(old_path)
    sampler = await client.save_weights_for_sampler(
        name="v30-milestone-036", ttl_seconds=MILESTONE_TTL
    )
    state["sampler"] = sampler.path
    write(path, state)
    return state


def training_report():
    summary = {}
    for arm in ARMS:
        journals = read(ROOT / f"{arm}-journal.jsonl")
        committed_steps = {r["step"]: r["groups"] for r in journals}
        if set(committed_steps) != set(range(1, UPDATES + 1)):
            raise ValueError("V3 optimizer history does not cover 36 updates")
        summary[arm] = {}
        for start, end in ((1, 18), (19, 36)):
            records = [
                g for step in range(start, end + 1) for g in committed_steps[step]
            ]
            fields = (
                "nominal_logit_gradient_l1",
                "manufacturing_logit_gradient_l1",
                "kl_logit_gradient_l1",
                "target_max_probability",
                "untempered_max_probability",
                "first_position_mass",
                "first_half_mass",
                "expected_training_nominal",
                "expected_training_yield",
            )
            qualified = [r for r in records if r["qualified_tier"]]
            summary[arm][f"{start}-{end}"] = {
                **{k: mean(r[k] for r in records) for k in fields},
                "presentations": len(records),
                "qualified_presentations": len(qualified),
                "tier_coverage": mean(r["tier_observed"] for r in qualified)
                if qualified
                else None,
                "valid_digit_mass_by_prefix": {
                    form: mean(
                        r["valid_digit_mass"] for r in records if r["format"] == form
                    )
                    for form in ("compact", "spaced")
                },
            }
    return summary


async def execute(
    plan, batches, legacy, panel, baseline, tokenizer, renderer, tiers, pairs, fresh
):
    from tinker.auth import tinker_has_credentials

    if not tinker_has_credentials():
        raise ValueError("Tinker credentials unavailable")
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        target = ROOT / "plan.json"
        if target.exists() and json.loads(target.read_text()) != plan:
            raise ValueError("V3 recovery plan has changed")
        write(target, plan)
        budget = Budget(ROOT / "token-reservations.jsonl")
        rest = tinker.RestClient()
        await prune(rest)
        service = tinker.ServiceClient()
        status = "errored"
        try:
            # Sequential training bounds checkpoint usage during rollover and
            # parallel evaluation shares the established sampler request limit.
            states = {
                arm: await train(
                    service, rest, arm, batches, plan["action_digits"], tiers, budget
                )
                for arm in ARMS
            }
            args = (plan["fixed_tails"], tokenizer, renderer, budget)
            older_rows = baseline + await evaluation.collect(
                service,
                ROOT / "eval-legacy",
                states,
                legacy,
                *args,
                supplement=False,
            )
            newer_rows = await evaluation.collect(
                service,
                ROOT / "eval-supplement",
                states,
                panel,
                *args,
                supplement=True,
            )
            report = {
                "plan": digest(plan),
                "training_mechanisms": training_report(),
                "token_reservations_usd": budget.spent,
                "development_mechanisms": factors(older_rows, legacy),
                **evaluation.evaluation_reports(
                    older_rows,
                    newer_rows,
                    legacy,
                    panel,
                    pairs,
                    plan["fixed_tails"],
                    fresh,
                ),
            }
            write(ROOT / "results.json", report)
            summary = report["supplement"]["fixed"]["conditional"]["effects"][
                "yield-nominal"
            ]
            print(json.dumps(summary, indent=2))
            print("Full paired results in outputs/v30/results.json")
            status = "success"
        finally:
            await service.close(status)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "smoke", "run"))
    parser.add_argument("--execute", action="store_true")
    parser.add_argument(
        "--prune-recovery",
        action="store_true",
        help="Authorize removal of superseded V3 intermediate optimizer states",
    )
    args = parser.parse_args()
    if args.command == "run" and not (args.execute and args.prune_recovery):
        parser.error("run requires --execute and --prune-recovery")
    inputs = prepare(require_freeze=args.command == "run")
    print(json.dumps(inputs[0], indent=2), flush=True)
    if args.command == "run":
        asyncio.run(execute(*inputs))
    elif args.command == "smoke":
        from research.v30.smoke import check

        check(*inputs)


if __name__ == "__main__":
    main()
