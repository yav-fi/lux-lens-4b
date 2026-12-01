"""Offline checks for the V2.8 likelihood path and gradient estimator."""

import math
from functools import partial
from itertools import product

import numpy as np
import torch
from tinker import ForwardBackwardOutput, TensorData, TrainingClient

from research.v28 import experiment as grpo


def check(digits, batches, panel, baseline):
    examples = [e for batch in batches for e in batch]
    pure = [e for e in examples if grpo.shared.old.category(e.task) == "pure"]
    for example in examples:
        n, zero, feasible = grpo.rewards(example, "nominal")
        y, bonus, same_feasible = grpo.rewards(example, "yield")
        np.testing.assert_array_equal(n, y)
        np.testing.assert_array_equal(feasible, same_feasible)
        assert not zero.any() and not bonus[~feasible].any()
        np.testing.assert_allclose(bonus.sum(), 0, atol=1e-12)
        if feasible.any() and (~feasible).any():
            assert (y + bonus)[feasible].min() > y[~feasible].max()
    assert all(np.ptp(grpo.rewards(e, "yield")[1]) >= 0.125 for e in pure)

    # Exhaust the two-draw joint distribution to verify the estimator in expectation.
    example = pure[0]
    base, bonus, feasible = grpo.rewards(example, "yield")
    logits = torch.linspace(-5.0, 0.0, 8, dtype=torch.float64).requires_grad_()
    lp = (logits / grpo.TEMPERATURE).log_softmax(0)
    policy = lp.exp().detach().numpy()
    behavior = (1 - grpo.EXPLORATION) * policy + grpo.EXPLORATION / 8
    midpoints = np.cumsum(behavior) - behavior / 2
    actual = torch.zeros_like(logits)
    for i, j in product(range(8), repeat=2):
        loss, row = grpo.group_loss(logits, base, bonus, feasible, midpoints[[i, j]])
        assert row["actions"] == [i, j]
        actual += behavior[i] * behavior[j] * torch.autograd.grad(loss, logits)[0]
    expected = (
        -(lp.exp() * torch.tensor(base + bonus)).sum() - grpo.UNIFORM_KL * lp.mean()
    )
    torch.testing.assert_close(
        actual, torch.autograd.grad(expected, logits)[0], atol=1e-11, rtol=0
    )

    # Execute the installed SDK's offline autograd-to-surrogate step with a real
    # rendered datum. Choose an initially collapsed policy on the lowest yield.
    datum = example.datum(digits, np.ones(8) / 8)
    collapsed = torch.full((datum.model_input.length, 8), -60.0)
    collapsed[-1, bonus.argmin()] = 0.0
    output = ForwardBackwardOutput(
        loss_fn_output_type="CrossEntropyOutput",
        loss_fn_outputs=[{"logprobs": TensorData.from_torch(collapsed)}],
        metrics={},
    )
    diagnostics = []
    callback = partial(
        grpo.objective, batch=[example], arm="yield", step=1, diagnostics=diagnostics
    )
    converted = TrainingClient._compute_custom_loss([datum], callback, output)
    weights = converted.data[0].loss_fn_inputs["weights"].to_numpy()
    np.testing.assert_array_equal(
        datum.loss_fn_inputs["target_tokens"].to_numpy()[-1], digits
    )
    assert not weights[:-1].any() and math.isfinite(converted.loss_sum)
    assert (weights[-1] > 0).any() and (weights[-1] < 0).any()
    np.testing.assert_allclose(weights[-1].sum(), 0, atol=1e-6)
    row = diagnostics[0]
    assert len(row["actions"]) == grpo.GROUP
    assert min(row["behavior"]) >= grpo.EXPLORATION / 8 - 1e-12
    assert np.count_nonzero(row["counts"]) >= 2
    assert row["manufacturing_span"] > 0
    assert weights[-1, bonus.argmin()] < 0, "KL failed to oppose saturation"
    floor = grpo.EXPLORATION / 8
    pair_probability = 1 - 2 * (1 - floor) ** grpo.GROUP + (1 - 2 * floor) ** grpo.GROUP
    # This probability bound applies even if the target policy is effectively a point mass.
    print("pair coverage probability floor", pair_probability)
    print(
        "collapsed prompt distinct sampled actions",
        np.count_nonzero(row["counts"]),
        "manufacturing span",
        row["manufacturing_span"],
        "manufacturing logit-gradient L1",
        row["manufacturing_logit_gradient_l1"],
    )
    print("pure replicated contrast presentations", len(pure))
    base_rows = [
        grpo.score(
            e,
            [p[4] for p in baseline[e.task["task_id"], e.order]["per_token_logps"][:8]],
        )
        for e in panel
    ]
    assert sum(r["contrast"] for r in base_rows) == 10
    print(
        "verified the SDK surrogate, exact expected gradient and 48 archived base presentations"
    )
