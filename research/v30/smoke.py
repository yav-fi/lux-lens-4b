"""Offline checks for the frozen V3 training and evaluation interfaces."""

from collections import defaultdict
from functools import partial
from itertools import product
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch
from tinker import ForwardBackwardOutput, TensorData, TrainingClient

from lux_frontier.v2.grading import grade, submit
from research.v28 import experiment as grpo
from research.v30 import evaluation, experiment


def check_gradient(base, bonus, feasible):
    logits = torch.linspace(-5, 0, 8, dtype=torch.float64).requires_grad_()
    lp = (logits / grpo.TEMPERATURE).log_softmax(0)
    p = lp.exp().detach().numpy()
    mu = (1 - grpo.EXPLORATION) * p + grpo.EXPLORATION / 8
    midpoints = np.cumsum(mu) - mu / 2
    actual = torch.zeros_like(logits)
    for i, j in product(range(8), repeat=2):
        loss, observations = grpo.group_loss(
            logits, base, bonus, feasible, midpoints[[i, j]]
        )
        assert observations["actions"] == [i, j]
        actual += mu[i] * mu[j] * torch.autograd.grad(loss, logits)[0]
    reference = (
        -(lp.exp() * torch.tensor(base + bonus)).sum() - grpo.UNIFORM_KL * lp.mean()
    )
    torch.testing.assert_close(
        actual, torch.autograd.grad(reference, logits)[0], atol=1e-11, rtol=0
    )


def check_surrogate(entry, digits, tiers):
    ex, _, _ = entry
    datum = ex.datum(digits, np.ones(8) / 8)
    logits = torch.full((datum.model_input.length, 8), -9.0)
    logits[-1] = torch.linspace(-9, -3, 8)
    output = ForwardBackwardOutput(
        loss_fn_output_type="CrossEntropyOutput",
        loss_fn_outputs=[{"logprobs": TensorData.from_torch(logits)}],
        metrics={},
    )
    rows = {}
    weights = {}
    for arm in experiment.ARMS:
        observations = []
        callback = partial(
            experiment.objective,
            batch=[entry],
            arm=arm,
            tiers=tiers,
            step=1,
            observations=observations,
        )
        result = TrainingClient._compute_custom_loss([datum], callback, output)
        weight = result.data[0].loss_fn_inputs["weights"].to_numpy()
        assert not weight[:-1].any()
        assert (weight[-1] > 0).any() and (weight[-1] < 0).any()
        np.testing.assert_allclose(weight[-1].sum(), 0, atol=1e-6)
        (rows[arm],) = observations
        weights[arm] = weight[-1]
    assert rows["nominal"]["actions"] == rows["yield"]["actions"]
    assert rows["nominal"]["behavior"] == rows["yield"]["behavior"]
    assert rows["nominal"]["manufacturing_logit_gradient_l1"] == 0
    assert rows["yield"]["manufacturing_logit_gradient_l1"] > 0
    assert not np.allclose(weights["nominal"], weights["yield"])


def probe_fixture(ex, tails, low, high, compact_share):
    paths = []
    for chosen, share, form in (
        (low, compact_share, tails[:8]),
        (high, 1 - compact_share, tails[8:]),
    ):
        for i, tail in enumerate(form, 1):
            path = [0.0] * len(tail)
            path[0] = float(np.log(0.8 * share))
            path[-3] = float(np.log(0.86 if i == chosen else 0.02))
            paths.append(path)
    return evaluation.fixed_receipt(ex, paths)


def check_evaluation(panel, pairs, tails):
    rows = []
    for ex, _ in panel:
        key = ex.task["task_id"]
        for arm in evaluation.ARMS:
            low, high = pairs[key]
            best = high if arm == "yield" else low
            fixed = probe_fixture(ex, tails, best, best, 0.5)
            samples = [
                vars(grade(ex.task, submit(best), phase="development"))
                for _ in range(evaluation.SAMPLES)
            ]
            unrestricted = evaluation.EV["unrestricted"](ex, samples)
            rows.extend(
                [
                    {**fixed, "arm": arm, "mode": "fixed"},
                    {**unrestricted, "arm": arm, "mode": "unrestricted"},
                ]
            )
    report = evaluation.supplement_report(rows, panel, pairs)
    fixed = report["fixed"]["conditional"]["effects"]["yield-nominal"]
    assert fixed["paired_briefs"] == len(pairs)
    assert fixed["pp"] > 0 and "lineage_sign_flip_p" in fixed
    assert (
        report["unrestricted"]["pair_probability"]["effects"]["yield-nominal"]["pp"]
        == 100
    )
    try:
        evaluation.supplement_report(rows[1:], panel, pairs)
    except ValueError:
        pass
    else:
        raise AssertionError("incomplete paired rows passed")
    return rows, report


def check_amendment(legacy, panel, baseline, pairs, tails, fresh):
    supplement_rows, registered = check_evaluation(panel, pairs, tails)
    rows = list(baseline)
    test_task = next(r["task"] for r in baseline if r["contrast"])
    for ex, _ in legacy:
        key = ex.task["task_id"]
        labels = evaluation.EV["shared"].old.graded(ex.task, "development")
        low = min(labels, key=lambda g: g.yield_fraction).starter_id
        high = max(labels, key=lambda g: g.yield_fraction).starter_id
        for arm, compact_share in (("nominal", 0.8), ("yield", 0.2)):
            fixed = probe_fixture(ex, tails, low, high, compact_share)
            samples = [
                vars(
                    grade(
                        ex.task,
                        submit(high),
                        phase="development",
                        clean=not (arm == "nominal" and key == test_task),
                    )
                )
                for _ in range(evaluation.SAMPLES)
            ]
            rows.extend(
                (
                    {**fixed, "arm": arm, "mode": "fixed"},
                    {
                        **evaluation.EV["unrestricted"](ex, samples),
                        "arm": arm,
                        "mode": "unrestricted",
                    },
                )
            )
    report = evaluation.evaluation_reports(
        rows, supplement_rows, legacy, panel, pairs, tails, fresh
    )
    primary = registered["fixed"]["conditional"]["effects"]["yield-nominal"]
    amended = report["supplement"]["fixed"]["conditional"]["effects"]["yield-nominal"]
    assert {key: amended[key] for key in primary} == primary
    assert (
        report["supplement"]["transfer_criterion_met"]
        == registered["transfer_criterion_met"]
    )
    assert all(
        detail["paired_briefs"] == len(pairs) - 3
        for detail in amended["leave_one_lineage_out"].values()
    )
    original = evaluation.EV["consolidated"](rows)
    for mode in evaluation.MODES:
        assert (
            report["development"][mode]["yield"]["by_brief"]
            == original[mode]["yield"]["by_brief"]
        )
        historical = report["development"][mode]["conditional"]["by_brief"]
        fresh_scores = report["development_fresh"][mode]["conditional"]["by_brief"]
        assert len(historical) == 5 and historical.keys() == fresh_scores.keys()
    forced = report["forced_digit"]["legacy"]
    assert forced["presentations_with_token_logps"] == {
        "untouched": 0,
        "nominal": 48,
        "yield": 48,
    }
    for row in forced["presentations"]:
        p = row["candidate_probabilities"]
        if row["arm"] == "untouched":
            assert all(value is None for value in p.values())
        else:
            np.testing.assert_allclose([sum(value) for value in p.values()], 1.0)
            np.testing.assert_allclose(
                p["equal_prefix"], np.mean([p["compact"], p["spaced"]], axis=0)
            )
    forced_effects = forced["scores"]["fresh"]["equal_prefix"]["yield"]["effects"]
    assert forced_effects["yield-nominal"]["pp"] == 0
    assert forced_effects["yield-untouched"]["pp"] is None
    assert (
        report["development"]["fixed"]["yield"]["effects"]["yield-nominal"][
            "difference"
        ]
        > 0
    )
    historical_fixed = report["development"]["fixed"]
    np.testing.assert_allclose(
        historical_fixed["unconditional_yield"]["means"]["yield"],
        0.8 * historical_fixed["yield"]["means"]["yield"],
    )
    paired = report["development_fresh"]["unrestricted"]["conditional"]["effects"][
        "yield-nominal"
    ]
    assert paired["eligible_briefs"] == 5
    assert test_task not in paired["jointly_estimable_brief_ids"]
    scored = report["development_fresh"]["unrestricted"]["unconditional_yield"][
        "by_brief"
    ]
    assert scored[test_task]["nominal"] == 0
    chosen = next(
        r["responses"][0]["starter_id"]
        for r in rows
        if (r["task"], r["arm"], r["mode"]) == (test_task, "yield", "unrestricted")
    )
    bits = fresh[test_task]["passes"][str(chosen)]
    assert scored[test_task]["yield"] == sum(bits) / len(bits)


def check_recovery():
    run = "new-v30:train:0"

    def state(run, name, path="weights", kind="training"):
        return SimpleNamespace(
            tinker_path=f"tinker://{run}/{path}/{name}", checkpoint_type=kind
        )

    superseded = state(run, "v30-recovery-006")
    latest = state(run, "v30-recovery-012")
    protected = {latest.tinker_path}
    inventory = [
        superseded,
        latest,
        state(run, "v30-milestone-036"),
        state(run, "v29-6"),
        state("unrelated", "v30-recovery-006"),
        state(run, "v30-recovery-006", "sampler_weights", "sampler"),
    ]
    assert experiment.cleanup_candidates(inventory, {run}, protected) == [
        superseded.tinker_path
    ]
    with TemporaryDirectory() as tmp:
        path = experiment.Path(tmp) / "receipts.jsonl"
        experiment.Budget(path).reserve(0.25, {"arm": "nominal"})
        assert experiment.Budget(path).spent == 0.25


def check(
    plan, batches, legacy, panel, baseline, tokenizer, renderer, tiers, pairs, fresh
):
    by_task = defaultdict(list)
    eligible = {}
    for batch in batches:
        for entry in batch:
            ex, form, display = entry
            assert len(set(display)) == 8
            base, zero, good = experiment.rewards(ex, "nominal", tiers)
            common, bonus, same = experiment.rewards(ex, "yield", tiers)
            np.testing.assert_array_equal(base, common)
            np.testing.assert_array_equal(good, same)
            assert not zero.any() and not bonus[~good].any()
            np.testing.assert_allclose(bonus.sum(), 0, atol=1e-12)
            if (~good).any():
                assert (base + bonus)[good].min() > base[~good].max()
            ids = [ex.original_ids[i - 1] for i in display]
            by_task[ex.task["task_id"]].append((form, ids, display))
            if (
                tiers.get(ex.task["task_id"], {}).get("qualified")
                and form not in eligible
            ):
                eligible[form] = entry
    assert len(by_task) == plan["training_briefs"]
    for (form, first, digits_a), (other, second, digits_b) in by_task.values():
        assert form != other and first[4:] + first[:4] == second
        assert [(i + 3) % 8 + 1 for i in digits_a[4:] + digits_a[:4]] == digits_b
    for entry in eligible.values():
        check_surrogate(entry, plan["action_digits"], tiers)
    assert set(eligible) == {"compact", "spaced"}
    check_gradient(*experiment.rewards(eligible["spaced"][0], "yield", tiers))
    assert len(baseline) == 2 * len(legacy) and len(panel) == 2 * len(pairs)
    assert len(tokenizer) > max(plan["action_digits"]) and renderer.get_stop_sequences()
    check_amendment(legacy, panel, baseline, pairs, plan["fixed_tails"], fresh)
    check_recovery()
    print(
        "Verified reward ordering, schedules, SDK digit masks, exact GRPO expectation, "
        "unchanged primary scoring, prefix isolation, fresh rescoring, and recovery boundaries."
    )
