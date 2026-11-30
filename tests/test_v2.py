"""Regression coverage for the V2 grading, optics and training boundaries."""

import asyncio
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import runpy
import subprocess

import numpy as np
import pytest

from lux_frontier.grpo import Completion, rl_arrays
from lux_frontier.v2.artifacts import export_harbor, snapshot
from lux_frontier.v2.benchmark import Protocol, refine, render, requirements, validate_splits
from lux_frontier.v2.evaluation import evaluate
from lux_frontier.v2.grading import PHASES, VERSION, grade, submit
from lux_frontier.v2.optics import (
    PROFILES, InvalidBuild, build_optic, draw, focus_position, measurements, reference,
)
from lux_frontier.v2.rl import Settings, assess_group, inference, train
from lux_frontier.v2.validation import compare_sensor_traces


@pytest.fixture(scope="module")
def optical():
    p = reference("CookeTriplet")
    pr = PROFILES["standard-adjusted"]
    brief = requirements(p, pr, (1, 0., .022, 0., .13, .025, .68), "optical-example")
    initial = measurements(p, brief, 16)
    return p, pr, brief, initial


@pytest.fixture
def task(optical):
    p, pr, brief, initial = optical
    candidates = [dict(id=k, identity=f"design-{k}", prescription=p.model_dump(mode="json"), initial=initial,
                       sensitivity={"focus": None}) for k in range(1, 9)]
    return dict(version=VERSION, task_id="optical-example", brief=brief.model_dump(mode="json"), profile=pr.record(),
                protocol=Protocol(evaluations=3, pupil_samples=16).model_dump(mode="json"),
                yield_target=.75, candidates=candidates, split="train", group="one", cohort="one",
                construction={"families": ["A", "E"]}, capability=True,
                outcomes={str(k): dict(nominal_pass=k in (1, 2, 3), near_miss=.49,
                    simulations={phase: dict(passed=(8 if k == 1 else 4 if k == 2 else 0), tested=8)
                                 for phase in PHASES} if k in (1, 2, 3) else {})
                          for k in range(1, 9)})


@pytest.mark.parametrize("response", [
    '["starter_id",1]', '{"starter_id":true}', '{"starter_id":1.0}', '{"starter_id":"1"}',
    '{"starter_ids":[1,2]}', '{"starter_id":1,"starter_id":2}', '{"starter_id":1,"other":2}',
    '```json\n{"starter_id":1}\n```', '{"starter_id":1} extra', '{"starter_id":-1}', '{"starter_id":19}',
])
def test_invalid_responses_are_never_repaired(task, response):
    result = grade(task, response)
    assert result.starter_id is None and result.error and not result.reward


def test_nominal_and_yield_rewards_are_ordered_and_truncation_is_zero(task):
    rewards = [grade(task, submit(k)).reward for k in range(1, 5)]
    assert rewards == sorted(rewards, reverse=True)
    assert rewards[2] > rewards[3] > 0
    assert grade(task, submit(1)).final_pass
    assert grade(task, submit(1), clean=False).reward == 0
    task["outcomes"]["1"]["simulations"] = {}
    nominal = grade(task, submit(1), mode="nominal")
    assert nominal.reward == 1 and nominal.yield_fraction == 0
    with pytest.raises(ValueError, match="phase is unavailable"):
        grade(task, submit(1))


def test_prompt_hides_optical_results_and_has_no_anchored_answer(task):
    task["outcomes"] = {"secret": "DO NOT EXPOSE"}
    for representation in ("summary", "full", "physics"):
        prompt = render(task, representation)
        assert '"starter_id"' in prompt and "DO NOT EXPOSE" not in prompt and '{"starter_id":' not in prompt
        assert "Candidate 4 |" in prompt
        assert ("signed radii" in prompt) == (representation != "summary")
        assert ("Probe changes" in prompt) == (representation == "physics")


def test_leakage_rejects_disjoint_local_ids_with_shared_lineage(task):
    other = dict(task, task_id="different", split="test", group="new", cohort="new")
    other["candidates"] = [dict(c, id=c["id"]+10, identity="other"+c["identity"]) for c in task["candidates"]]
    with pytest.raises(ValueError, match="split leakage"):
        validate_splits([task, other])


def test_refinement_architecture_and_budget_and_independent_real_rays(optical):
    p, _, brief, _ = optical
    protocol = Protocol(evaluations=7, pupil_samples=16)
    result = refine(p, brief, protocol)
    assert len(result["trajectory"]) == protocol.evaluations
    chosen = result["final"]["prescription"]
    assert tuple(map(tuple, chosen["glasses"])) == p.glasses
    assert chosen["stop_surface"] == p.stop_surface
    assert chosen["stop_diameter_mm"] == p.stop_diameter_mm
    assert abs(chosen["sensor_z_mm"]-p.sensor_z_mm) <= .5
    assert len(compare_sensor_traces(p, build_optic(p)[0])) == 3
    with pytest.raises(InvalidBuild, match="nonpositive"):
        build_optic(p.model_copy(update={"sensor_z_mm": 1.}))


def test_measurement_promotes_mtf_near_cutoff(optical, monkeypatch):
    from lux_frontier.v2 import optics

    p, _, brief, _ = optical
    real_measure = optics.measure_optic
    calls = []

    def observed(*args, **kwargs):
        calls.append(kwargs["pupil_samples"])
        return real_measure(*args, **kwargs)

    monkeypatch.setattr(optics, "measure_optic", observed)
    screen = measurements(p, brief, 128)
    mtf = screen["metrics"]["mtf"][0]["mtf_fraction"]
    threshold = brief.mtf_thresholds[0].model_copy(update={"minimum_mtf_fraction": mtf})
    at_cutoff = brief.model_copy(update={"mtf_thresholds": (threshold, *brief.mtf_thresholds[1:])})
    checked = measurements(p, at_cutoff, 128, borderline=.01)
    assert calls == [128, 128, 256]
    assert checked["trace"]["pupil_samples"] == 256
    assert checked["trace"]["boundary_check"]["screen_mtf"][0] == mtf


def test_assembly_focus_is_bounded_and_agrees_with_an_explicit_rebuild(optical):
    p, profile, brief, _ = optical
    errors = draw(p, profile, [17291, 123, 4, 1])
    lens, geometry = build_optic(p, errors)
    shift, _ = focus_position(lens, p, profile)
    assert abs(shift) <= profile.focus_travel_mm
    assert shift / profile.focus_increment_mm == pytest.approx(round(shift / profile.focus_increment_mm))
    lens.image_surface.geometry.cs.z = p.sensor_z_mm+shift
    measured = measurements(p, brief, 16, optic=(lens, geometry), focus=shift)
    rebuilt = measurements(p, brief, 16, errors=errors, focus=shift)
    assert measured["metrics"] == rebuilt["metrics"]
    assert measured["throughput"] == rebuilt["throughput"]
    assert errors == draw(p, profile, [17291, 123, 4, 1])
    assert errors != draw(p, profile, [17291, 123, 3, 1])


def test_replay_preserves_real_sensor_coordinates_and_calibrated_mtf(optical):
    p, _, brief, _ = optical
    content = snapshot(p, brief, 16, curves=True)
    assert len(content["surface_geometry"]) == len(p.radii_mm)
    for trace in content["traces"]:
        intersections = np.asarray([point for point in trace["sensor_intersections_mm"] if point is not None])
        assert intersections.size > 0
        assert np.allclose(intersections[:, 2], p.sensor_z_mm)
        assert trace["sensor_intersections_mm"] == trace["surface_nodes_mm"][-1]
    for row in content["measured_with_curves"]["trace"]["field_mapping"]:
        assert np.all(np.diff(row["curve"]["frequency_lp_per_mm"]) > 0)
        assert row["curve"]["mtf"][0] == pytest.approx(1)


def completion(action, clean=True):
    answer = submit(action)
    return Completion(answer, answer, [int(action), 99], [-.3, -.2], "stop", clean)


def test_group_detects_malformed_only_and_ignores_invalid_samples(task):
    bad = completion(1, False)
    _, adv, stats = assess_group(task, [completion(1), bad], "training", "yield")
    assert stats["malformed_only"] and not stats["informative"] and adv == [0., 0.]
    _, adv, stats = assess_group(task, [completion(1), completion(3), bad], "training", "yield")
    assert stats["informative"] and stats["unique_valid_actions"] == 2 and stats["invalid"] == 1
    assert adv == pytest.approx([.475, -.475, 0.])


class LocalBackend:
    def __init__(self, settings, fail_update=None):
        self.settings = settings
        self.weights = 0
        self.calls = 0
        self.fail_update = fail_update
        self.updates = 0
        self.resumed = False

    async def initialize(self, training, resume=None):
        assert training
        assert resume is None or "training_state" in resume
        if resume:
            self.resumed = True
            self.weights = resume["step"]

    def encode(self, prompt):
        assert "starter_id" in prompt
        return [42, 40]

    async def sample(self, prompt, count, seed):
        self.calls += 1
        if count == 1:
            return [completion(1)]
        if self.calls == 2:
            return [completion(1)]*count
        if self.calls == 3:
            return [completion(1), completion(3, False)]
        return [completion(1), completion(3)]

    async def probe(self, prompt, response):
        return [-.6+.05*self.weights, -.2]

    async def update(self, examples):
        self.updates += 1
        if self.updates == self.fail_update:
            raise RuntimeError("simulated remote failure")
        for args in examples:
            arrays = rl_arrays(*args)
            assert arrays["advantages"][0] == 0
        self.weights += 1
        return {"step": self.weights}

    async def save(self, index):
        return {"training_state": f"local://{index}/state", "sampler_weights": f"local://{index}/sample", "step": index}

    async def refresh_sampler(self):
        pass

    async def reload_checkpoint(self, checkpoint):
        self.weights = checkpoint["step"]

    async def close(self, status):
        pass


def test_dynamic_sampling_update_probe_and_resumption(task, tmp_path):
    settings = Settings(steps=2, groups_per_step=1, group_size=2, minimum_groups=1,
                        max_attempts_per_step=3, sampling="batched", eval_samples=1, eval_briefs=1,
                        eval_every=2, checkpoint_every=1, curriculum=((0., {"A": 1.}),))
    dev = dict(task, split="development", task_id="dev-example")
    failed = tmp_path/"failed.json"
    backend = LocalBackend(settings, fail_update=2)
    with pytest.raises(RuntimeError, match="simulated remote failure"):
        asyncio.run(train(settings, [task], [dev], failed, backend=backend))
    record = json.loads(failed.read_text())["run"]
    assert record["status"] == "failed"
    assert record["checkpoints"][0]["step"] == 1
    assert record["steps"][0] == dict(step=1, attempted=3, accepted=1, rejected=2, updated=True, metrics={"step": 1})
    journal = [json.loads(line) for line in (tmp_path/record["group_journal"]).read_text().splitlines()]
    assert Counter(r["phase"] for r in journal)["training"] == 4
    new_backend = LocalBackend(settings)
    result = asyncio.run(train(settings, [task], [dev], tmp_path/"resume.json", backend=new_backend, resume=failed))
    assert new_backend.resumed and result["status"] == "completed"
    assert result["probes"][0]["max_abs_delta"] > 0
    assert result["checkpoint_reload_probe"]["max_abs_delta"] == 0
    assert [x["step"] for x in result["checkpoints"]] == [2]


def test_scheduled_checkpoint_and_recovery_before_next_save(task, tmp_path):
    class ConstantBackend(LocalBackend):
        async def sample(self, prompt, count, seed):
            return [completion(1)] * count

        async def save(self, index):
            return dict(await super().save(index), stored_weight=self.weights)

        async def reload_checkpoint(self, checkpoint):
            self.weights = checkpoint["stored_weight"]

    settings = Settings(steps=2, group_size=2, groups_per_step=1, max_attempts_per_step=3,
                        eval_samples=1, sampling="batched", checkpoint_every=1,
                        eval_every=2, curriculum=((0., {"A": 1.}),))
    dev = dict(task, split="development", task_id="dev-example")
    first, retried, final = (tmp_path/name for name in ("first.json", "retry.json", "final.json"))
    for path, fail_update, resume in ((first, 2, None), (retried, 1, first)):
        with pytest.raises(RuntimeError, match="simulated remote failure"):
            asyncio.run(train(settings, [task], [dev], path, backend=LocalBackend(settings, fail_update),
                              resume=resume, save_scheduled=True))
    interrupted = json.loads(retried.read_text())["run"]
    assert interrupted["checkpoints"] == [] and interrupted["original_checkpoint"]["step"] == 1
    result = asyncio.run(train(settings, [task], [dev], final, backend=ConstantBackend(settings),
                               resume=retried, save_scheduled=True))
    assert result["status"] == "completed" and result["optimizer_updates"] == 0
    assert [c["step"] for c in result["checkpoints"]] == [2]
    assert result["prior_sampled_completions"] == interrupted["sampled_completions"]+interrupted["prior_sampled_completions"]


def test_update_cap_survives_resume_and_preserves_matched_rollouts(task, tmp_path):
    class InformativeBackend(LocalBackend):
        async def sample(self, prompt, count, seed):
            self.calls += 1
            if self.calls == 5 and self.fail_update:
                raise RuntimeError("simulated interruption")
            return [completion(1), completion(3)] if count == 2 else [completion(1)]

        async def save(self, index):
            return dict(await super().save(index), stored_weight=self.weights)

        async def reload_checkpoint(self, checkpoint):
            self.weights = checkpoint["stored_weight"]

    settings = Settings(steps=3, group_size=2, groups_per_step=1, max_attempts_per_step=3,
                        matched_attempts=True, sampling="batched", eval_samples=1,
                        checkpoint_every=1, eval_every=3, curriculum=((0., {"A": 1.}),))
    dev = dict(task, split="development", task_id="dev-example")
    first, resumed = tmp_path/"interrupted.json", tmp_path/"resumed.json"
    exploration = [[1.4, 1.65, 1.4], [1.5, 1.7, 1.5], [1.55, 1.75, 1.55]]
    with pytest.raises(RuntimeError, match="simulated interruption"):
        asyncio.run(train(settings, [task], [dev], first, backend=InformativeBackend(settings, fail_update=2),
                          save_scheduled=True, update_limit=1, exploration=exploration, optimizer_milestones=(1,)))
    record = json.loads(first.read_text())["run"]
    assert record["optimizer_updates"] == record["checkpoints"][0]["optimizer_updates_total"] == 1
    assert record["checkpoints"][0]["optimizer_milestone"] == 1
    result = asyncio.run(train(settings, [task], [dev], resumed, backend=InformativeBackend(settings),
                               resume=first, save_scheduled=True, update_limit=1, exploration=exploration,
                               optimizer_milestones=(1,)))
    assert result["status"] == "completed" and result["checkpoint_reload_probe"]["max_abs_delta"] == 0
    assert result["attempted"] == 6 and result["accepted"] == result["optimizer_updates"] == 0
    assert all(r["skipped"] == "optimizer update cap reached" for r in result["steps"])
    assert [c["optimizer_updates_total"] for c in result["checkpoints"]] == [1, 1]
    groups = [json.loads(line) for line in (tmp_path/result["group_journal"]).read_text().splitlines()]
    assert [g["temperature"] for g in groups if g["phase"] == "training"] == exploration[1] + exploration[2]


def test_matched_evaluation_uses_highest_common_prespecified_optimizer_dose():
    harness = runpy.run_path("research/matched40/pilot.py")
    evaluation_dose = harness["evaluation_dose"]
    saved = {arm: {12: {}, 30: {"optimizer_milestone": 30}, 36: {"optimizer_milestone": 36}}
             for arm in ("yield", "nominal", "random")}
    evaluation_dose.__globals__.update(
        OPTIMIZER_MILESTONES=(30, 36), STEPS=(12,),
        retained=lambda arm: ([(None, {"status": "completed"})], saved[arm]),
    )
    assert evaluation_dose() == 36
    saved["nominal"].pop(36)
    assert evaluation_dose() == 30
    saved["nominal"].pop(30)
    assert evaluation_dose() is None


def test_v26_signal_attributes_only_confirmed_updates_through_selected_checkpoint(task, monkeypatch):
    experiment = runpy.run_path("research/v26/experiment.py")
    pure = dict(task, task_id="pure", group="pure-pool", outcomes={
        str(i): {"nominal_pass": True, "simulations": {phase: {"passed": i, "tested": 8} for phase in PHASES}}
        for i in range(1, 9)
    }, candidates=[dict(c, prescription=dict(c["prescription"], sensor_z_mm=20+c["id"])) for c in task["candidates"]])
    mixed = task

    def group(t, starters, advantages, temperature=1.4):
        return {"task_id": t["task_id"], "accepted_for_update": True, "temperature": temperature,
                "completions": [{"grade": {"starter_id": i if i else None, "error": None if i else "invalid",
                                           "nominal_pass": t["outcomes"].get(str(i), {}).get("nominal_pass", False)},
                                 "advantage": a} for i, a in zip(starters, advantages, strict=True)]}

    groups = {11: [group(pure, [1, 8], [-.5, .5])], 12: [group(pure, [1, 8], [-.5, .5])],
              13: [group(mixed, [1, 2, 4, 0], [.8, 0, -.8, 1], 1.65)],
              14: [group(pure, [2, 5], [-.5, .5])]}
    steps = {i: {"updated": True} for i in (12, 13, 14)}
    checkpoints = {13: {"optimizer_milestone": 2}, 14: {"optimizer_milestone": 3}}
    monkeypatch.setitem(experiment["p"], "retained",
                        lambda *a, **kw: ([(None, {"status": "running"})], checkpoints, {}, steps, groups))
    training = {t["task_id"]: t for t in (pure, mixed)}
    report = experiment["signal_report"](training, ("yield", "random"), shared_updates=2)
    yield_report = report["yield"]
    total = yield_report["total"]
    assert yield_report["through_round"] == 13 and total["replicated_pair_sampled"] == 3
    assert total["replicated_pair_sampled_nonzero_group"] == 2 and total["nonzero_examples"] == 4
    assert total["distinct_pure_physical_pools"] == 1 and total["distinct_pure_prescriptions_with_nonzero_advantage"] == 2
    assert total["nonzero_groups_by_exposure"] == {"manufacturing_only": 1, "both": 1, "nominal_only": 0, "neither": 0}
    assert total["manufacturing_reward_groups"] == 2 and report["random"]["total"]["manufacturing_reward_groups"] == 0
    assert {tuple(r["checkpoint_interval"]) for r in yield_report["breakdown"] if r["checkpoint_interval"]} == {(1, 12), (13, 13)}
    assert experiment["signal_report"](training, ("yield",))["yield"]["total"]["nonzero_groups"] == 3


def test_retained_ignores_uncommitted_journal_tail(tmp_path, monkeypatch):
    retained = runpy.run_path("research/matched40/pilot.py")["retained"]
    log = tmp_path/"groups.jsonl"
    log.write_text('{"phase":"training","step":1}\n{"phase":')
    run = {"group_journal": log.name, "group_count": 1, "checkpoints": [], "evaluations": [], "steps": []}
    monkeypatch.setitem(retained.__globals__, "history", lambda _: ([], [(tmp_path/"run.json", run)]))
    assert retained("yield", include_groups=True)[-1] == {1: [{"phase": "training", "step": 1}]}


def test_harbor_runs_the_same_verifier_and_keeps_rewards_out_of_agent_context(task, tmp_path):
    root = tmp_path/"harbor"
    export_harbor([task], root, phase="training")
    folder = root/task["task_id"]
    assert not (folder/"environment"/"cache.json").exists()
    expected = Path("lux_frontier/v2/grading.py").read_bytes()
    assert (folder/"tests"/"grading.py").read_bytes() == expected
    answer = tmp_path/"answer.json"
    reward = tmp_path/"reward.txt"
    for response in (submit(2), '{"starter_id":2,"starter_id":1}', ""):
        answer.write_text(response)
        subprocess.run(["python3", str(folder/"tests"/"grading.py"), str(folder/"tests"/"cache.json"),
                        str(answer), str(reward)], check=True)
        assert float(reward.read_text()) == pytest.approx(grade(task, response, phase="training").reward)


def test_matched_arms_share_training_orders_and_rollout_counts(task, tmp_path):
    settings = Settings(steps=2, group_size=2, max_attempts_per_step=3, groups_per_step=1,
                        matched_attempts=True, shuffle_training=True, min_optical_reward_span=.10,
                        sampling="batched", eval_samples=1, curriculum=((0., {"A": 1.}),))
    dev = dict(task, split="development", task_id="dev-example")
    arms = []
    for mode in ("yield", "random"):
        arm = settings.model_copy(update={"mode": mode})
        record = asyncio.run(train(arm, [task], [dev], tmp_path/f"{mode}.json", backend=LocalBackend(arm)))
        path = tmp_path/record["group_journal"]
        groups = [row for line in path.read_text().splitlines() if (row := json.loads(line))["phase"] == "training"]
        assert record["attempted"] == 6 and record["sampled_completions"] == 14
        assert all(g["valid_optical_reward_span"] >= .10 for g in groups if g["accepted_for_update"])
        arms.append([(g["task_id"], g["requests"], g["candidate_order"], g["prompt_sha256"]) for g in groups])
    assert arms[0] == arms[1]
    assert len({tuple(row[2]) for row in arms[0]}) > 1


def test_inference_records_feed_matched_evaluation_with_exact_prompt_hash(task, tmp_path):
    class Sampler(LocalBackend):
        async def initialize(self, training, *, checkpoint):
            assert not training and checkpoint is None

        async def sample(self, prompt, count, seed):
            return [completion(2)]*count

    evaluation_task = dict(task, split="test")
    for row in evaluation_task["outcomes"].values():
        row["failures"] = [] if row["nominal_pass"] else [{"constraint": "mtf[0]"}]
    settings = Settings(eval_samples=2)
    record = asyncio.run(inference(settings, [evaluation_task], tmp_path/"sample.json", backend=Sampler(settings)))
    assert record["execution_backend"] == "offline_injected_backend"
    assert len(record["by_task_reward_samples"][task["task_id"]]["physics/separate/1.25"]) == 2
    result = evaluate([evaluation_task], phase="final", predictions={"fixture": record})
    scores = result["overall"]["methods"]["fixture"]
    assert scores["mean"]["yield_fraction"] == .5
    assert scores["mean"]["regret"] == pytest.approx(.475)
    assert scores["paired_vs_reference"]["regret"]["ci95"] is None
    record["responses"][0]["prompt_sha256"] = "different-prompt"
    with pytest.raises(ValueError, match="did not match"):
        evaluate([evaluation_task], phase="final", predictions={"fixture": record})

    development = dict(evaluation_task, split="development")
    rotated = Settings(eval_samples=1, position_offsets=(0, 4))
    record = asyncio.run(inference(rotated, [development], tmp_path/"rotated.json", backend=Sampler(rotated)))
    orders = [row["candidate_order"] for row in record["responses"]]
    assert orders[1] == orders[0][4:] + orders[0][:4]
    result = evaluate([development], phase="development", predictions={"fixture": record})
    assert result["development_pass_by_permutation"] == {"0": {"fixture": 0.}, "4": {"fixture": 0.}}
    record["responses"].pop()
    with pytest.raises(ValueError, match="incomplete or mismatched permutation matrix"):
        evaluate([development], phase="development", predictions={"fixture": record})
