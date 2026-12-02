"""Resume matched V2.8 GRPO and score development milestones."""

import argparse
import asyncio
import fcntl
import json
import math
import random
import runpy
from functools import partial
from pathlib import Path
from statistics import mean

import numpy as np
import tinker
from tinker_cookbook.renderers import get_text_content

from lux_frontier.v2.benchmark import render
from lux_frontier.v2.grading import digest, grade
from lux_frontier.v2.rl import seed_for
from research.v27 import experiment as shared
from research.v28 import experiment as grpo

EV = runpy.run_path("research/v28-eval/evaluate.py")
ROOT = Path("outputs/v29")
ARCHIVE = Path("outputs/v28-full-development")
ARMS = shared.ARMS
TTL = 30 * 86400
MILESTONES = (36, 72, 108)
INTERVAL = 6


def read(path):
    return shared.old.p["rows"](path) if path.exists() else []


def write(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, allow_nan=False, indent=2))
    temporary.replace(path)


def prepare():
    panel, tails, tokenizer, renderer = EV["setup"]()
    digits = [
        tokenizer.encode(str(i), add_special_tokens=False)[0] for i in range(1, 9)
    ]
    original_digits, original_batches, old_panel, original_baseline = shared.prepare()
    if original_digits != digits:
        raise ValueError("action vocabulary changed")
    original_plan = grpo.quote(digits, original_batches, old_panel, original_baseline)
    prefix = old_panel[0].tokens[len(panel[0][1]) :]
    train, _, _ = shared.old.data()
    batches = list(original_batches)
    for epoch in range(2, 6):
        rng = random.Random(seed_for("v29-presentation", shared.SEED, epoch))
        roster = sorted(train, key=lambda task: task["task_id"])
        rng.shuffle(roster)
        examples = []
        for task in roster:
            candidates = list(task["candidates"])
            rng.shuffle(candidates)
            labels = rng.sample(range(1, 9), 8)
            shown = [dict(c, id=i) for c, i in zip(candidates, labels, strict=True)]
            original = [
                c["id"] for _, c in sorted(zip(labels, candidates, strict=True))
            ]
            prompt = render(dict(task, candidates=shown), "full", format_example=True)
            tokens = renderer.build_generation_prompt(
                [{"role": "user", "content": prompt}]
            ).to_ints()
            examples.append(shared.Example(task, tokens + prefix, original, epoch))
        batches.extend(
            examples[i : i + shared.BATCH]
            for i in range(0, len(examples), shared.BATCH)
        )
    archived = read(ARCHIVE / "rows.jsonl")
    EV["consolidated"](archived)
    expected = {
        (e.task["task_id"], e.order): shared.old.p["ancestry"](e.task) for e, _ in panel
    }
    if any(expected.get((r["task"], r["order"])) != r["lineage"] for r in archived):
        raise ValueError("archived evaluation panel mismatch")
    (archive_plan,) = read(ARCHIVE / "plan.jsonl")
    origins = {}
    for arm in ARMS:
        recorded = json.loads((Path("outputs/v28") / arm / "plan.json").read_text())
        if recorded != original_plan:
            raise ValueError(f"{arm} V2.8 replay plan differs from its archived plan")
        ledger = read(Path("outputs/v28") / arm / "ledger.jsonl")
        (saved,) = [r for r in ledger if "checkpoint" in r]
        if not ledger[-1].get("completed") or sum("updated" in r for r in ledger) != 36:
            raise ValueError("expected completed 36-update origin")
        if archive_plan["checkpoints"][arm] != saved["checkpoint"]:
            raise ValueError("archived evaluation checkpoint mismatch")
        origins[arm] = saved["checkpoint"]
    training = 2 * 2 * sum(len(e.tokens) for b in batches for e in b) * shared.RATE
    evaluation = EV["quote"](panel, tails)["estimated_uncached_usd"] * 2
    plan = {
        "v28_reference_checkpoints": origins,
        "v28_replay_plan": digest(original_plan),
        "updates_per_arm": len(batches),
        "schedule": digest(
            [
                [(digest(e.task), digest(e.tokens), e.original_ids) for e in b]
                for b in batches
            ]
        ),
        "archive": digest(archived),
        "training_usd": training,
        "evaluation_usd": evaluation,
        "total_uncached_token_usd": training + evaluation,
    }
    return plan, digits, batches, panel, tails, tokenizer, renderer, archived


def recovery_inventory(checkpoints, protected):
    """Select only intermediate optimizer checkpoints from known V2.9 runs."""
    g = {c.tinker_path: c for c in checkpoints}
    missing = protected - g.keys()
    if missing:
        raise ValueError(
            f"Recorded V2.9 checkpoints missing remotely: {sorted(missing)}"
        )
    if any(
        g[path].checkpoint_type
        != ("sampler" if "/sampler_weights/" in path else "training")
        for path in protected
    ):
        raise ValueError("Recorded V2.9 checkpoint has an unexpected type")
    runs = {path.split("/")[2] for path in protected}
    redundant = []
    for c in checkpoints:
        run, _, name = c.tinker_path.removeprefix("tinker://").split("/", 2)
        step = name.removeprefix("v29-")
        if (
            run in runs
            and c.checkpoint_type == "training"
            and name.startswith("v29-")
            and step.isdecimal()
            and 0 < int(step) < max(MILESTONES)
            and int(step) % INTERVAL == 0
            and int(step) not in MILESTONES
            and c.tinker_path not in protected
        ):
            redundant.append(c)
    return sorted(redundant, key=lambda c: c.tinker_path)


async def checkpoint_preflight(rest, prune):
    protected = set()
    for arm in ARMS:
        for name in ("progress", *MILESTONES):
            path = ROOT / f"{arm}-{name}.json"
            if path.exists():
                rec = json.loads(path.read_text())
                protected.update(rec[k] for k in ("state", "sampler") if k in rec)
    runs = sorted({path.split("/")[2] for path in protected})
    inventory = await asyncio.gather(*(rest.list_checkpoints(run) for run in runs))
    redundant = recovery_inventory(
        [c for run in inventory for c in run.checkpoints], protected
    )
    if redundant:
        print(
            json.dumps(
                {
                    "redundant_recovery_checkpoints": [
                        c.tinker_path for c in redundant
                    ],
                    "redundant_bytes": sum(c.size_bytes or 0 for c in redundant),
                },
                indent=2,
            ),
            flush=True,
        )
    if prune:
        for c in redundant:
            await rest.delete_checkpoint_from_tinker_path(c.tinker_path)
            print(f"Deleted superseded recovery state {c.tinker_path}", flush=True)


async def train(service, arm, start, goal, digits, batches, prune_rest=None):
    if start["step"] == goal and "sampler" in start:
        write(ROOT / f"{arm}-{goal}.json", start)
        return start
    if start["step"] == 0:
        client = await service.create_lora_training_client(
            base_model=grpo.MODEL,
            rank=grpo.RANK,
            seed=shared.SEED,
        )
    else:
        client = await service.create_training_client_from_state_with_optimizer(
            start["state"]
        )
    optimizer = tinker.AdamParams(
        learning_rate=grpo.LR,
        beta1=grpo.ADAM_BETAS[0],
        beta2=grpo.ADAM_BETAS[1],
        grad_clip_norm=grpo.GRAD_CLIP_NORM,
    )
    for step in range(start["step"] + 1, goal + 1):
        batch = batches[step - 1]
        data = [e.datum(digits, np.ones(8) / 8) for e in batch]
        groups = []
        callback = partial(
            grpo.objective, batch=batch, arm=arm, step=step, diagnostics=groups
        )
        shared.append(
            ROOT / f"{arm}-journal.jsonl",
            {
                "reserved_step": step,
                "tokens": 2 * sum(len(e.tokens) for e in batch),
            },
        )
        out = await client.forward_backward_custom(data, callback)
        if len(groups) != len(batch) or not math.isfinite(out.metrics["loss:sum"]):
            raise ValueError("incomplete GRPO gradient calculation")
        await client.optim_step(optimizer)
        shared.append(ROOT / f"{arm}-journal.jsonl", {"step": step, "groups": groups})
        print(
            arm,
            step,
            {
                "manufacturing_gradient_l1": mean(
                    g["manufacturing_logit_gradient_l1"] for g in groups
                ),
                "max_action_probability": mean(max(g["policy"]) for g in groups),
                "distinct_actions": mean(
                    sum(n > 0 for n in g["counts"]) for g in groups
                ),
                "replicated_pair_coverage": mean(
                    any(
                        g["counts"][e.original_ids.index(p["high"])]
                        and g["counts"][e.original_ids.index(p["low"])]
                        for p in shared.old.contrasts(e.task, "training")
                    )
                    for g, e in zip(groups, batch, strict=True)
                ),
            },
            flush=True,
        )
        if step % INTERVAL == 0:
            state = await client.save_state(name=f"v29-{step}", ttl_seconds=TTL)
            previous = start
            start = {"step": step, "state": state.path}
            write(ROOT / f"{arm}-progress.json", start)
            if (
                prune_rest is not None
                and previous["step"] > 0
                and previous["step"] not in MILESTONES
            ):
                await prune_rest.delete_checkpoint_from_tinker_path(previous["state"])
                print(
                    f"{arm} pruned superseded recovery step {previous['step']}",
                    flush=True,
                )
    sampler = await client.save_weights_for_sampler(name=f"v29-{goal}", ttl_seconds=TTL)
    start["sampler"] = sampler.path
    write(ROOT / f"{arm}-progress.json", start)
    write(ROOT / f"{arm}-{goal}.json", start)
    return start


async def evaluate(service, states, panel, tails, tokenizer, renderer, goal, baseline):
    root = ROOT / f"eval-{goal}"
    root.mkdir(exist_ok=True)
    limit = asyncio.Semaphore(EV["PARALLEL"])
    pending = []
    for arm in ARMS:
        for example, prompt in panel:
            for mode in ("fixed", "unrestricted"):
                key = digest([arm, example.task["task_id"], example.order, mode])
                path = root / f"{key}.json"
                if not path.exists():
                    pending.append((arm, example, prompt, mode, path))
    clients = {
        arm: await service.create_sampling_client(model_path=states[arm]["sampler"])
        for arm in sorted({job[0] for job in pending})
    }

    async def execute(arm, example, prompt, mode, path):
        client = clients[arm]

        async def probe(tail):
            async with limit:
                lp = await client.compute_logprobs(
                    tinker.ModelInput.from_ints(prompt + tail),
                    prompt_logprobs_last_n=len(tail),
                )
            selected = lp[-len(tail) :]
            if len(lp) != len(prompt) + len(tail) or any(
                p is None or not math.isfinite(p) or p > 0 for p in selected
            ):
                raise ValueError("unaligned log probabilities")
            return sum(selected)

        async def generate(index):
            seed = seed_for(
                "v28-full-development", example.task["task_id"], example.order, index
            )
            async with limit:
                response = await client.sample(
                    tinker.ModelInput.from_ints(prompt),
                    1,
                    tinker.SamplingParams(
                        max_tokens=EV["MAX_TOKENS"],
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

        if mode == "fixed":
            row = EV["fixed"](example, await asyncio.gather(*(probe(t) for t in tails)))
        else:
            row = EV["unrestricted"](
                example,
                await asyncio.gather(*(generate(i) for i in range(EV["SAMPLES"]))),
            )
        write(
            path,
            {**row, "arm": arm, "mode": mode, "checkpoint": states[arm]["sampler"]},
        )

    for i in range(0, len(pending), 16):
        await asyncio.gather(*(execute(*job) for job in pending[i : i + 16]))
        print(
            f"Update {goal} evaluated {min(i + 16, len(pending))}/{len(pending)} pending rows",
            flush=True,
        )
    rows = [json.loads(p.read_text()) for p in sorted(root.glob("*.json"))]
    if any(r["checkpoint"] != states[r["arm"]]["sampler"] for r in rows):
        raise ValueError("milestone evaluation checkpoint mismatch")
    write(ROOT / f"results-{goal}.json", EV["consolidated"](baseline + rows))
    return rows


def compare(archived, milestones):
    rows = [r for r in archived if r["arm"] == "untouched"]
    for step, entries in [("v28-36", archived), *milestones.items()]:
        rows.extend(
            {**r, "arm": f"{r['arm']}-{step}"} for r in entries if r["arm"] in ARMS
        )
    fn = EV["consolidated"]
    original = fn.__globals__["ARMS"]
    fn.__globals__["ARMS"] = (
        "untouched",
        *(f"{a}-{s}" for s in ("v28-36", *MILESTONES) for a in ARMS),
    )
    try:
        return fn(rows)
    finally:
        fn.__globals__["ARMS"] = original


async def execute(
    plan, digits, batches, panel, tails, tokenizer, renderer, archived, *, prune
):
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        target = ROOT / "plan.json"
        if target.exists() and json.loads(target.read_text()) != plan:
            raise ValueError("continuation plan changed")
        write(target, plan)
        rest = tinker.RestClient()
        await checkpoint_preflight(rest, prune)
        service = tinker.ServiceClient()
        status = "errored"
        try:
            print(
                "V2.9 initializes both arms from the untouched model or resumes V2.9 state.",
                flush=True,
            )
            baseline = [r for r in archived if r["arm"] == "untouched"]
            milestones = {}
            for goal in MILESTONES:
                starts = {}
                for arm in ARMS:
                    saved = ROOT / f"{arm}-{goal}.json"
                    progress = ROOT / f"{arm}-progress.json"
                    source = saved if saved.exists() else progress
                    starts[arm] = (
                        json.loads(source.read_text())
                        if source.exists()
                        else {"step": 0}
                    )
                    if starts[arm]["step"] > goal:
                        raise ValueError("missing earlier milestone record")
                final = await asyncio.gather(
                    *(
                        train(
                            service,
                            a,
                            starts[a],
                            goal,
                            digits,
                            batches,
                            rest if prune else None,
                        )
                        for a in ARMS
                    )
                )
                states = dict(zip(ARMS, final, strict=True))
                milestones[goal] = await evaluate(
                    service, states, panel, tails, tokenizer, renderer, goal, baseline
                )
            result = compare(archived, milestones)
            write(ROOT / "consolidated.json", result)
            print(
                json.dumps(
                    {
                        mode: {
                            metric: {k: v for k, v in detail.items() if k != "by_brief"}
                            for metric, detail in block.items()
                        }
                        for mode, block in result.items()
                    },
                    indent=2,
                )
            )
            print("Full paired brief results: outputs/v29/consolidated.json")
            status = "success"
        finally:
            await service.close(status)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("smoke", "run"))
    parser.add_argument("--execute", action="store_true")
    parser.add_argument(
        "--prune-recovery",
        action="store_true",
        help="Authorize deletion of superseded V2.9 recovery checkpoints",
    )
    args = parser.parse_args()
    if args.command == "run" and not args.execute:
        parser.error("run requires --execute")
    inputs = prepare()
    plan, _, batches, _, _, _, _, archived = inputs
    print(json.dumps(plan, indent=2), flush=True)
    if args.command == "run":
        asyncio.run(execute(*inputs, prune=args.prune_recovery))
    else:
        assert len(batches) == 108
        for epoch in range(6):
            assert (
                len({e.task["task_id"] for b in batches for e in b if e.order == epoch})
                == 143
            )
        result = compare(archived, {goal: archived for goal in MILESTONES})
        assert len(result["fixed"]["yield"]["effects"]) == 36
        assert (
            result["fixed"]["yield"]["effects"]["yield-36-yield-v28-36"]["difference"]
            == 0
        )
        print(
            "Verified exact V2.8 replay plan, six matched epochs and 36 paired comparisons."
        )


if __name__ == "__main__":
    main()
