"""Offline verification of the sampled update, syntax isolation, and inference."""

import asyncio
from itertools import product
from math import log
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import tinker
import torch

from lux_frontier.v2.grading import load_envelope
from lux_frontier.v2.optics import Lens, simulate_build
from research.v28 import experiment as grpo
from research.v31 import evaluation, experiment, model
from research.v31.lineages import archived_development
from research.v31.optics import task_geometry, trial_build
from research.v31.statistics import sign_flip


def syntax_smoke():
    renderer = model.contract()
    legacy, _ = archived_development()
    batch = next(
        model.make_batches(
            {
                "train": [{"task": t} for t in legacy[:8]],
                "schedule": [[t["task_id"] for t in legacy[:8]]],
            },
            renderer,
        )
    )
    examples = batch.examples
    datums, masks = batch.datums(renderer)
    assert sum(batch.token_counts()) == sum(d.model_input.length for d in datums)
    assert len(datums) == 10
    for datum, mask in zip(datums[-2:], masks, strict=True):
        weights = datum.loss_fn_inputs["weights"].to_numpy()
        targets = datum.loss_fn_inputs["target_tokens"].to_numpy()
        # Opening tokens, brace, and stop are the only optimization targets.
        assert set(np.flatnonzero(weights)) == set(mask)
        assert targets[mask].tolist() == renderer.prefix + renderer.tails[0][-2:]
        assert not (set(targets[mask]) & set(renderer.digits))
        digit_position = mask[len(renderer.prefix) - 1] + 1
        assert weights[digit_position] == 0 and targets[digit_position] == 0
        assert targets[mask[-1]] == renderer.renderer.get_stop_sequences()[0]
    rng = np.random.default_rng(73)
    forward = []
    for i, datum in enumerate(datums):
        inputs = datum.loss_fn_inputs["target_tokens"].to_numpy()
        raw = (
            rng.uniform(-5, -3, inputs.shape)
            if i < 8
            else rng.uniform(-3, -0.01, inputs.shape)
        )
        forward.append(tinker.TensorData.from_numpy(raw.astype(np.float32)))
    from tinker.lib.public_interfaces.training_client import TrainingClient

    receipts = []
    outcome = tinker.types.ForwardBackwardOutput(
        loss_fn_output_type="cross_entropy",
        loss_fn_outputs=[{"logprobs": x} for x in forward],
        metrics={},
    )
    signed = TrainingClient._compute_custom_loss(
        datums,
        model.callback(examples, masks, {}, "nominal", 1, receipts),
        outcome,
    )
    for i, datum in enumerate(signed.data):
        weights = datum.loss_fn_inputs["weights"].to_numpy()
        if i < 8:
            assert not weights[:-1].any() and abs(weights[-1].sum()) < 1e-6
        else:
            assert set(np.flatnonzero(weights)) == set(masks[i - 8])
    metric = signed.metrics
    assert metric["v31_syntax_weight"] <= 0.10
    assert metric["v31_syntax_bound"] <= 0.25 * metric["v31_grpo_logit_norm"] + 1e-9
    assert len(receipts) == 8 and all(len(r["actions"]) == 64 for r in receipts)
    for row in receipts:
        p = np.array(row["policy"])
        mu = np.array(row["behavior"])
        assert np.allclose(mu, 0.6 * p + 0.4 / 8)
    production_input = torch.tensor(
        [-2.0, -2.1, -3.0, -2.2, -6.0, -5.0, -2.5, -4.0], requires_grad=True
    )
    base = np.array([1.0, 1.0, 0.2, 0.4, 1.0, 0.3, 1.0, 0.4])
    bonus = np.array([0.25, -0.25, 0.0, 0.0, 0.15, 0.0, -0.15, 0.0])
    uniforms = np.random.default_rng(222).random(64)
    loss, detail = grpo.group_loss(production_input, base, bonus, base == 1, uniforms)
    observed = torch.autograd.grad(loss, production_input)[0].detach().numpy()
    selected = np.array(detail["actions"])
    scores = (base + bonus)[selected]
    advantage = (scores - scores.mean()) * 64 / 63
    pi, mu = np.array(detail["policy"]), np.array(detail["behavior"])
    w = advantage * pi[selected] / mu[selected] / 64
    expected = -(np.bincount(selected, weights=w, minlength=8) - pi * w.sum()) / 2
    expected += 0.025 * (pi - 1 / 8) / 2
    assert np.allclose(observed, expected, atol=1e-8)
    return metric


def ablation_smoke():
    legacy, _ = archived_development()
    evidence = load_envelope(Path("outputs/v30/evidence.json"), "evidence")
    selected = [
        t
        for t in legacy
        if t["profile"]["name"] in ("standard-fixed", "standard-adjusted")
    ]
    comparisons = 0
    for task in selected[:8]:
        brief, profile, designs = task_geometry(task)
        stream = evidence["development_draws"][task["task_id"]]["stream"]
        for p in list(designs.values())[:2]:
            design = Lens.model_validate(p.model_dump())
            for n in range(2):
                seed = [*stream, n]
                ordinary = simulate_build(
                    design, brief, 128, profile, seed, borderline=0.01
                )
                reference = [r["constraint"] for r in ordinary["failures"]]
                assert trial_build(design, brief, profile, seed, None) == reference
                comparisons += 1
    return comparisons


def statistics_smoke():
    values = np.asarray([0.04, -0.02, 0.12, 0.08, 0.01, 0.07])
    brute = mean(
        bool(abs(np.dot(values, signs)) >= abs(values.sum()) - 1e-12)
        for signs in product((1, -1), repeat=len(values))
    )
    assert sign_flip(values) == brute
    start = perf_counter()
    draws = 199_999
    mc = sign_flip(np.linspace(-0.02, 0.06, 32), draws=draws)
    assert mc == sign_flip(np.linspace(-0.02, 0.06, 32), draws=draws) and 0 < mc < 0.01
    return {"exact": brute, "mc32": mc, "seconds": perf_counter() - start}


def selection_smoke():
    def row(mean_yield, valid=0.97, clearance=0.99):
        return {
            "calibration": {
                a: {"yield": mean_yield, "validity": valid}
                for a in ("nominal", "yield")
            },
            "clearance": {"yield": {"forced_conditional": clearance}},
        }

    assert experiment.select_checkpoint(
        {
            32: row(0.52),
            48: row(0.529),
            64: row(0.62, valid=0.95),
        }
    ) == (32, [32, 48])
    assert experiment.select_checkpoint(
        {
            32: row(0.52, valid=0.90),
            48: row(0.54, clearance=0.90),
            64: row(0.60, valid=0.85),
        }
    ) == (64, [])


def evaluation_smoke():
    renderer = model.contract()
    legacy, _ = archived_development()
    rows = list(
        evaluation.evaluation_roster(
            experiment.metadata(legacy[:1], "legacy"),
            renderer,
            historical=True,
        )
    )

    class Sampler:
        requests = 0

        async def sample(self, prompt, num_samples, sampling_params):
            assert num_samples == 1 and sampling_params.temperature == 1
            self.requests += 1
            return SimpleNamespace(
                sequences=[
                    SimpleNamespace(
                        tokens=renderer.tails[0],
                        stop_reason="stop",
                    )
                ]
            )

        async def compute_logprobs(self, prompt, prompt_logprobs_last_n):
            assert prompt_logprobs_last_n == len(renderer.tails[0])
            self.requests += 1
            return [-log(8)] * prompt.length

    client = Sampler()

    class Service:
        @staticmethod
        async def create_sampling_client(**kwargs):
            assert kwargs == {"model_path": "test-only"}
            return client

    with TemporaryDirectory() as tmp, patch.object(evaluation, "ROOT", Path(tmp)):
        budget = experiment.Budget(Path(tmp) / "token-test.jsonl")

        async def collect():
            return await evaluation.collect(
                Service(),
                budget,
                "verification",
                rows,
                {"yield": "test-only"},
                renderer,
                samples=2,
                forced=True,
            )

        raw = asyncio.run(collect())
        assert len(raw) == 2 and client.requests == 20
        assert evaluation.means(raw)["yield"]["validity"] == 1
        assert all(abs(r["raw_digit_mass"] - 1.0) < 1e-12 for r in raw)
        reserved = budget.reserved
        assert asyncio.run(collect()) == raw
        assert budget.reserved == reserved and client.requests == 20


if __name__ == "__main__":
    print("syntax and sampled gradients:", syntax_smoke())
    print("unablated replay comparisons:", ablation_smoke())
    print("lineage inference:", statistics_smoke())
    selection_smoke()
    print("checkpoint selection: passed")
    evaluation_smoke()
    print("unrestricted, forced-digit, and resume receipts: passed")
