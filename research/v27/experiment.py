"""Matched eight-action reward distillation for the frozen V2.6 optical study."""

import argparse
import asyncio
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

import numpy as np
import tinker

from lux_frontier.tinker_backend import MODEL, load_renderer
from lux_frontier.v2.benchmark import render
from lux_frontier.v2.grading import digest, grade, load_envelope, submit
from research.v26 import experiment as old

ROOT = Path("outputs/v27")
ARMS = ("nominal", "yield")
BATCH = 8
RATE = 0.737 / 1_000_000
SEED = 17
BETA = 4.0


def softmax(values):
    values = np.asarray(values)
    weights = np.exp(values - values.max())
    return weights / weights.sum()


def targets(task, arm):
    nominal = [
        grade(task, submit(i), phase="training", mode="nominal") for i in range(1, 9)
    ]
    q = softmax([BETA * g.reward for g in nominal])
    good = np.array([g.nominal_pass for g in nominal])
    if arm == "yield" and good.any():
        y = np.array([g.yield_fraction for g in old.graded(task, "training")])
        q[good] = q[good].sum() * softmax(BETA * y[good])
    return q


@dataclass
class Example:
    task: dict
    tokens: list
    original_ids: list
    order: int

    def datum(self, digits, q):
        # The last supplied prefix token predicts the digit. All optical context is masked.
        n = len(self.tokens)
        ids = np.zeros((n, 8), dtype=np.int64)
        weights = np.zeros((n, 8), dtype=np.float32)
        ids[-1] = digits
        weights[-1] = q
        return tinker.Datum(
            tinker.ModelInput.from_ints(self.tokens),
            {"target_tokens": ids, "weights": weights},
        )


def prepare():
    train, dev, _ = old.data()
    frozen = load_envelope(old.v26 / "plan.json", "plan")
    # Match the archived task sets, independently of load order.
    for tasks, key in ((train, "train_digests"), (dev, "dev_digests")):
        if sorted(map(digest, tasks)) != sorted(frozen[key]):
            raise ValueError("V2.6 roster changed")
    tokenizer, renderer = load_renderer()

    def enc(s):
        return tokenizer.encode(s, add_special_tokens=False)

    prefix = enc('{"starter_id":')
    digits = [enc(str(i))[0] for i in range(1, 9)]
    for i, digit in enumerate(digits, 1):
        if enc('{"starter_id":' + str(i) + "}") != prefix + [digit] + enc("}"):
            raise ValueError("action boundary changed")
    rng = random.Random(SEED)
    batches, panel = [], []
    for epoch in range(2):
        roster = sorted(train, key=lambda t: t["task_id"])
        rng.shuffle(roster)
        examples = []
        for t in roster:
            cs = list(t["candidates"])
            rng.shuffle(cs)
            labels = rng.sample(range(1, 9), 8)
            presented = dict(
                t, candidates=[dict(c, id=i) for c, i in zip(cs, labels, strict=True)]
            )
            original = [c["id"] for _, c in sorted(zip(labels, cs, strict=True))]
            prompt = render(presented, "full", format_example=True)
            tokens = renderer.build_generation_prompt(
                [{"role": "user", "content": prompt}]
            ).to_ints()
            examples.append(Example(t, tokens + prefix, original, epoch))
        batches.extend(examples[i : i + BATCH] for i in range(0, len(examples), BATCH))
    baseline = {
        (r["task"], r["order"]): r
        for r in old.p["rows"](old.p["BASE_FIXED"])
        if r["policy"] == "untouched"
    }
    for t in dev:
        for offset in (0, 4):
            cs = t["candidates"]
            prompt = render(
                dict(t, candidates=cs[offset:] + cs[:offset]),
                "full",
                format_example=True,
            )
            tokens = renderer.build_generation_prompt(
                [{"role": "user", "content": prompt}]
            ).to_ints()
            r = baseline[t["task_id"], offset]
            if (
                digest(tokens) != r["prompt_tokens_sha256"]
                or digest(t) != r["task_sha256"]
            ):
                raise ValueError("base probe mismatch")
            panel.append(Example(t, tokens + prefix, list(range(1, 9)), offset))
    return digits, batches, panel, baseline


def metrics(ex, lp):
    lp = np.asarray(lp, dtype=float)
    if lp.shape != (8,) or not np.isfinite(lp).all() or np.exp(lp).sum() > 1.0001:
        raise ValueError("invalid digit log probabilities")
    prob = softmax(lp)
    g = old.graded(ex.task, "development")
    good = np.array([x.nominal_pass for x in g])
    y = np.array([x.yield_fraction for x in g])
    return {
        "task": ex.task["task_id"],
        "order": ex.order,
        "lineage": old.p["ancestry"](ex.task),
        "contrast": bool(old.contrasts(ex.task, "development")),
        "logps": lp.tolist(),
        "digit_mass": float(np.exp(lp).sum()),
        "feasible": float(prob @ good),
        "expected_yield": float(prob @ y),
        "passed": float(prob @ [x.final_pass for x in g]),
        "conditional": float(softmax(lp[good]) @ y[good]),
        "yield_regret": float(y.max() - prob @ y),
    }


def quote(digits, batches, panel):
    train = sum(len(e.tokens) for b in batches for e in b)
    evaluate = sum(len(e.tokens) for e in panel)
    schedule = [
        [(digest(e.task), digest(e.tokens), e.original_ids) for e in b] for b in batches
    ]
    return {
        "model": MODEL,
        "seed": SEED,
        "rank": 16,
        "lr": 2e-5,
        "beta": BETA,
        "updates": len(batches),
        "examples": sum(map(len, batches)),
        "train_tokens": train,
        "evaluation_tokens": evaluate,
        "digits": digits,
        "train_schedule": digest(schedule),
        "panel": digest([(digest(e.task), digest(e.tokens)) for e in panel]),
        "code": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "sdk": tinker.__version__,
        "token_usd": (train + evaluate) * RATE,
        "cap_estimate_usd": 3 * (train + evaluate) * RATE + 0.10,
    }


def append(path, record):
    with path.open("a") as stream:
        stream.write(json.dumps(record, allow_nan=False) + "\n")


async def execute(arm, digits, batches, panel, plan):
    if plan["cap_estimate_usd"] > 2:
        raise ValueError("exceeds $2 per-arm authorization ceiling")
    path = ROOT / arm
    path.mkdir(parents=True, exist_ok=False)
    (path / "plan.json").write_text(json.dumps(plan, indent=2))
    service = tinker.ServiceClient()
    status = "errored"
    try:
        client = await service.create_lora_training_client(
            base_model=MODEL, rank=16, seed=SEED
        )
        journal = path / "ledger.jsonl"
        for step, batch in enumerate(batches, 1):
            data = [
                e.datum(digits, targets(e.task, arm)[np.array(e.original_ids) - 1])
                for e in batch
            ]
            append(
                journal,
                {"step": step, "reserved_tokens": sum(len(e.tokens) for e in batch)},
            )
            out = await client.forward_backward(data, "cross_entropy")
            if not math.isfinite(out.metrics["loss:sum"]):
                raise ValueError("nonfinite loss")
            await client.optim_step(
                tinker.AdamParams(learning_rate=2e-5, beta1=0.9, beta2=0.95)
            )
            append(journal, {"updated": step, "metrics": out.metrics})
        checkpoint = await client.save_weights_for_sampler(
            name="v27-final", ttl_seconds=7 * 86400
        )
        append(journal, {"checkpoint": checkpoint.path})
        for i in range(0, len(panel), BATCH):
            batch = panel[i : i + BATCH]
            append(
                journal,
                {"evaluation_reserved_tokens": sum(len(e.tokens) for e in batch)},
            )
            out = await client.forward(
                [e.datum(digits, np.ones(8) / 8) for e in batch], "cross_entropy"
            )
            for e, row in zip(batch, out.loss_fn_outputs, strict=True):
                lp = row["logprobs"].to_numpy()
                if lp.shape != (len(e.tokens), 8):
                    raise ValueError("unexpected Tinker output shape")
                append(path / "evaluation.jsonl", metrics(e, lp[-1]))
        status = "success"
        append(journal, {"completed": True})
    finally:
        await service.close(status)


def report(panel, baseline, plan):
    rows = {
        "base": [
            metrics(
                e,
                [
                    p[4]
                    for p in baseline[e.task["task_id"], e.order]["per_token_logps"][:8]
                ],
            )
            for e in panel
        ]
    }
    for arm in ARMS:
        path = ROOT / arm
        if json.loads((path / "plan.json").read_text()) != plan:
            raise ValueError("run plan mismatch")
        records = old.p["rows"](path / "ledger.jsonl")
        if records[-1] != {"completed": True}:
            raise ValueError("incomplete run")
        if [r["updated"] for r in records if "updated" in r] != list(
            range(1, plan["updates"] + 1)
        ):
            raise ValueError("optimizer dose mismatch")
        reserved = sum(
            r.get("reserved_tokens", 0) + r.get("evaluation_reserved_tokens", 0)
            for r in records
        )
        print(arm, "accounted token USD", reserved * RATE)
        rows[arm] = old.p["rows"](path / "evaluation.jsonl")
        if [(r["task"], r["order"]) for r in rows[arm]] != [
            (e.task["task_id"], e.order) for e in panel
        ]:
            raise ValueError("incomplete panel")
    for arm, data in rows.items():
        print(
            arm,
            {
                m: mean(r[m] for r in data)
                for m in (
                    "digit_mass",
                    "feasible",
                    "expected_yield",
                    "passed",
                    "yield_regret",
                )
            },
            "contrast_conditional",
            mean(r["conditional"] for r in data if r["contrast"]),
        )
    deltas = defaultdict(list)
    for y, n in zip(rows["yield"], rows["nominal"], strict=True):
        if y["contrast"]:
            deltas[y["lineage"], y["task"]].append(y["conditional"] - n["conditional"])
    print("paired contrast differences", {str(k): mean(v) for k, v in deltas.items()})
    primary = mean(mean(v) for v in deltas.values())
    lineage = defaultdict(list)
    for (family, _), v in deltas.items():
        lineage[family].append(mean(v))
    all_yield = mean(r["expected_yield"] for r in rows["yield"])
    all_nominal = mean(r["expected_yield"] for r in rows["nominal"])
    advance = (
        primary > 0
        and sum(mean(v) > 0 for v in lineage.values()) >= 2
        and all_yield >= all_nominal
    )
    print(
        "primary difference",
        primary,
        "paired lineage differences",
        {k: mean(v) for k, v in lineage.items()},
    )
    print("advance to independent confirmation", advance)


def audit():
    train, dev, _ = old.data()
    train = {t["task_id"]: t for t in train}
    dev = {t["task_id"]: t for t in dev}
    print(
        "training reward categories", Counter(old.category(t) for t in train.values())
    )
    for arm in (*ARMS, "random"):
        path = old.v26 / "training" / arm / "attempt-001" / "run.json"
        run = load_envelope(path, "run")
        groups = old.p["rows"](path.with_name(run["group_journal"]))
        t = [r for r in groups if r["phase"] == "training"]
        by_step = defaultdict(list)
        for r in t:
            by_step[r["step"]].append(r)
        signal = old.learning_signal(
            train, arm, {s["step"]: s for s in run["steps"]}, by_step, [60]
        )
        print(arm, signal["total"])
        print(
            "checkpoint round/updates",
            [(c["step"], c["optimizer_updates_total"]) for c in run["checkpoints"]],
        )
        print(
            "first failed admission condition",
            Counter(
                "constant valid training reward"
                if not r["diagnostics"]["informative"]
                else "optical span"
                if r["valid_optical_reward_span"] < 0.1
                else "capacity or dose cap"
                if not r["room_for_update"]
                else "accepted"
                for r in t
            ),
        )
        for block in (
            t[:96],
            t[-96:],
            [r for r in groups if r["phase"] == "development"][-12:],
        ):
            forms = Counter()
            for r in block:
                for c in r["completions"]:
                    label = c["grade"]["error"] or c["response_text"].replace(
                        str(c["grade"]["starter_id"]), "#"
                    )
                    forms[label] += 1
            print(
                "groups/singleton-or-empty/forms",
                len(block),
                sum(r["diagnostics"]["unique_valid_actions"] <= 1 for r in block),
                forms.most_common(5),
            )
    rows = old.p["rows"](old.v26 / "posthoc-fixed-19" / "full-logprobs.jsonl")
    rows += [
        r for r in old.p["rows"](old.p["BASE_FIXED"]) if r["policy"] == "untouched"
    ]
    for arm in ARMS:
        compact = np.array(
            [r["per_token_logps"][:8] for r in rows if r["policy"] == arm]
        )
        print(
            arm,
            "median best compact log probability by token",
            np.median(compact.max(axis=1), axis=0),
        )
    base = {}
    for arm in ("untouched", *ARMS):
        values = []
        for r in rows:
            if r["policy"] != arm or r["task"] not in dev:
                continue
            t = dev[r["task"]]
            g = old.graded(t, "development")
            m = r["by_form"]["two_forms"]
            probs = np.array(m["normalized_choice_probabilities"])
            feasible = probs @ [x.nominal_pass for x in g]
            y = m["expected_simulated_yield"]
            key = (r["task"], r["order"])
            if arm == "untouched":
                base[key] = feasible, y / feasible
            f0, c0 = base[key]
            values.append(
                (
                    feasible,
                    y,
                    (feasible - f0) * (y / feasible + c0) / 2,
                    (feasible + f0) * (y / feasible - c0) / 2,
                    y / feasible if old.contrasts(t, "development") else np.nan,
                )
            )
        print(
            arm,
            "feasible/yield/feasibility gain/within gain/contrast conditional",
            np.nanmean(values, axis=0),
        )


def smoke(digits, batches):
    import torch

    # One real, tied-feasibility contrast and a policy already saturated on its worst action.
    ex = next(e for b in batches for e in b if old.category(e.task) == "pure")
    y = torch.tensor(
        [g.yield_fraction for g in old.graded(ex.task, "training")], dtype=torch.float64
    )[np.array(ex.original_ids) - 1]
    recovered = {}
    for arm in ARMS:
        q = targets(ex.task, arm)[np.array(ex.original_ids) - 1]
        d = ex.datum(digits, q)
        w = d.loss_fn_inputs["weights"].to_torch()
        assert (
            w[:-1].count_nonzero() == 0
            and d.loss_fn_inputs["target_tokens"].to_numpy()[-1].tolist() == digits
        )
        logits = torch.zeros(8, dtype=torch.float64)
        logits[y.argmin()] = 16
        logits.requires_grad_()
        loss = -(w[-1] * logits.log_softmax(0)).sum()
        loss.backward()
        np.testing.assert_allclose(
            logits.grad.numpy(), logits.detach().softmax(0).numpy() - q, atol=1e-7
        )
        best, worst = y.argmax(), y.argmin()
        assert logits.grad[best] < 0 < logits.grad[worst]
        if arm == "nominal":
            np.testing.assert_allclose(q, np.ones(8) / 8)
        else:
            assert q[best] > q[worst]
        print(
            arm,
            "best/worst target",
            q[best],
            q[worst],
            "collapsed-policy loss",
            loss.item(),
        )
        # Fit the two local categorical policies from identical collapsed logits.
        optim = torch.optim.SGD([logits], lr=2.0)
        for _ in range(36):
            optim.zero_grad()
            (-(w[-1] * logits.log_softmax(0)).sum()).backward()
            optim.step()
        recovered[arm] = (logits.detach().softmax(0) @ y).item()
    assert recovered["yield"] > recovered["nominal"] > y.min().item()
    print("one-brief fitted categorical policies, expected yield", recovered)
    for batch in batches:
        for e in batch:
            good = np.array([g.nominal_pass for g in old.graded(e.task, "training")])
            n, yq = (targets(e.task, a) for a in ARMS)
            np.testing.assert_allclose(n[~good], yq[~good])
            np.testing.assert_allclose(n[good].sum(), yq[good].sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("audit", "smoke", "plan", "run", "report"))
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.command == "audit":
        return audit()
    digits, batches, panel, base = prepare()
    plan = quote(digits, batches, panel)
    print(json.dumps(plan, indent=2))
    if args.command == "run":
        if not args.arm or not args.execute:
            parser.error("run requires --arm and --execute")
        other = ROOT / next(a for a in ARMS if a != args.arm) / "plan.json"
        if other.exists() and json.loads(other.read_text()) != plan:
            raise ValueError("other arm has a different plan")
        asyncio.run(execute(args.arm, digits, batches, panel, plan))
    elif args.command == "smoke":
        smoke(digits, batches)
        report_base = [
            metrics(
                e,
                [p[4] for p in base[e.task["task_id"], e.order]["per_token_logps"][:8]],
            )
            for e in panel
        ]
        print(
            "base contrast conditional",
            mean(r["conditional"] for r in report_base if r["contrast"]),
        )
    elif args.command == "report":
        report(panel, base, plan)


if __name__ == "__main__":
    main()
