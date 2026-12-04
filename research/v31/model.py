"""Shared prompting and a digit-masked syntax loss for sampled GRPO."""

import json
import math
import random
from dataclasses import dataclass
from functools import partial

import numpy as np
import tinker
import torch

from lux_frontier.tinker_backend import load_renderer
from lux_frontier.v2.benchmark import render
from lux_frontier.v2.rl import seed_for
from research.v27.experiment import Example
from research.v28 import experiment as grpo
from research.v30.experiment import rewards
from research.v31.optics import SEED

FORMAT_WEIGHT = 0.10
FORMAT_GRADIENT_CAP = 0.25
FORMAT_ROWS = 2
TRAINING_SEED = 17


@dataclass(frozen=True)
class Contract:
    tokenizer: object
    renderer: object
    digits: list
    prefix: list
    tails: list

    def prompt(self, task, candidates=None, *, historical=False):
        shown = task if candidates is None else dict(task, candidates=candidates)
        if not historical:
            shown = dict(shown, profile=dict(shown["profile"], name="specified"))
        text = render(
            shown, "full" if historical else "physics", format_example=historical
        )
        if not historical:
            text += " Start with { and end after }. Use no Markdown or explanation."
        return self.renderer.build_generation_prompt(
            [{"role": "user", "content": text}]
        ).to_ints()


def contract():
    tok, renderer = load_renderer()
    (stop,) = renderer.get_stop_sequences()
    encoded = [
        tok.encode(json.dumps({"starter_id": i}), add_special_tokens=False) + [stop]
        for i in range(1, 9)
    ]
    digits = [tok.encode(str(i), add_special_tokens=False)[0] for i in range(1, 9)]
    prefix = encoded[0][:-3]
    if any(
        t != prefix + [digit] + encoded[0][-2:]
        for digit, t in zip(digits, encoded, strict=True)
    ):
        raise ValueError("JSON action is not a single stable token")
    return Contract(tok, renderer, digits, prefix, encoded)


def presentation(task, renderer, step, slot):
    rng = random.Random(
        seed_for("v31-training-presentation", SEED, step, slot, task["task_id"])
    )
    candidates = rng.sample(task["candidates"], 8)
    labels = rng.sample(range(1, 9), 8)
    mapping = [c["id"] for _, c in sorted(zip(labels, candidates, strict=True))]
    shown = [dict(c, id=i) for c, i in zip(candidates, labels, strict=True)]
    prompt = renderer.prompt(task, shown)
    return Example(task, prompt + renderer.prefix, mapping, step), prompt


def format_datum(prompt, tail, prefix_length):
    tokens = prompt + tail
    positions = list(range(len(prompt) - 1, len(tokens) - 1))
    positions.remove(len(prompt) - 1 + prefix_length)
    targets = np.zeros(len(tokens) - 1, dtype=np.int64)
    weights = np.zeros(len(tokens) - 1, dtype=np.float32)
    for p in positions:
        targets[p] = tokens[p + 1]
        weights[p] = 1
    return tinker.Datum(
        tinker.ModelInput.from_ints(tokens[:-1]),
        {"target_tokens": targets, "weights": weights},
    ), positions


@dataclass(frozen=True)
class Batch:
    examples: list
    syntax: list

    def token_counts(self):
        return (
            sum(len(x.tokens) for x in self.examples),
            sum(len(prompt) + len(tail) - 1 for prompt, tail in self.syntax),
        )

    def datums(self, renderer):
        data = [x.datum(renderer.digits, np.ones(8) / 8) for x in self.examples]
        positions = []
        for prompt, tail in self.syntax:
            item, weights = format_datum(prompt, tail, len(renderer.prefix))
            data.append(item)
            positions.append(weights)
        return data, positions


def make_batches(roster, renderer):
    tasks = {r["task"]["task_id"]: r["task"] for r in roster["train"]}
    for step, batch in enumerate(roster["schedule"], 1):
        presentations = [
            presentation(tasks[key], renderer, step, j) for j, key in enumerate(batch)
        ]
        examples = [x for x, _ in presentations]
        rng = random.Random(seed_for("v31-format", SEED, step))
        syntax = []
        for index in rng.sample(range(len(examples)), FORMAT_ROWS):
            syntax.append((presentations[index][1], renderer.tails[rng.randrange(8)]))
        yield Batch(examples, syntax)


def capped_syntax_loss(grpo_loss, logps, syntax):
    # The digit loss depends on a softmax over legal digits. Its selected
    # log-probability gradient sums to zero, canceling the full-vocab normalizer.
    gradients = torch.autograd.grad(grpo_loss, logps, retain_graph=True)
    rl_norm = math.sqrt(sum(float(g[-1].square().sum()) for g in gradients))
    # For one syntax token ||p - onehot(target)||₂ <= sqrt(2) * (1-p[target]).
    # Syntax datums have disjoint token positions and the mean normalizes them.
    upper = (
        math.sqrt(2)
        * float(torch.linalg.vector_norm(1 - syntax.detach().exp()))
        / syntax.numel()
    )
    scale = (
        min(FORMAT_WEIGHT, FORMAT_GRADIENT_CAP * rl_norm / upper)
        if upper
        else FORMAT_WEIGHT
    )
    return -scale * syntax.mean(), rl_norm, upper, scale


def objective(data, logps, *, examples, masks, tiers, arm, step, journal):
    n = len(examples)
    if len(data) != n + len(masks) or len(data) != len(logps):
        raise ValueError("missing GRPO or syntax datum")
    losses = []
    for datum, values, example in zip(data[:n], logps[:n], examples, strict=True):
        action = grpo.action_logprobs(datum, values)
        base, bonus, feasible = rewards(example, arm, tiers)
        key = example.task["task_id"]
        seed = seed_for("v31-group", TRAINING_SEED, step, key)
        uniforms = np.random.default_rng(seed).random(grpo.GROUP)
        loss, info = grpo.group_loss(action, base, bonus, feasible, uniforms)
        losses.append(loss)
        journal.append(
            dict(
                info,
                task=key,
                seed=seed,
                action_ids=example.original_ids,
                qualified=key in tiers,
                allowed_digit_mass=float(action.detach().exp().sum()),
            )
        )
    grpo_loss = torch.stack(losses).mean()
    syntax = torch.cat(
        [values[mask] for values, mask in zip(logps[n:], masks, strict=True)]
    )
    if not torch.isfinite(syntax).all() or (syntax > 0).any():
        raise ValueError("invalid syntax log probabilities")
    syntax_loss, grpo_norm, syntax_bound, weight = capped_syntax_loss(
        grpo_loss, logps[:n], syntax
    )
    metrics = {
        "v31_grpo_loss": float(grpo_loss.detach()),
        "v31_grpo_logit_norm": grpo_norm,
        "v31_syntax_weight": weight,
        "v31_syntax_bound": weight * syntax_bound,
        "v31_syntax_nll": float(-syntax.detach().mean()),
    }
    return grpo_loss + syntax_loss, metrics


def callback(examples, masks, tiers, arm, step, journal):
    return partial(
        objective,
        examples=examples,
        masks=masks,
        tiers=tiers,
        arm=arm,
        step=step,
        journal=journal,
    )
