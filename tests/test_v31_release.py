"""Offline regression tests for the separate V3.1 release runner."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tinker")
pytest.importorskip("tinker_cookbook")

from safetensors.torch import load_file, save_file

from lux_frontier.v2.grading import load_envelope
from lux_frontier.v2.optics import Requirements
from release import hosted


def test_hosted_replay_recovers_export_and_report(tmp_path, monkeypatch):
    original, portable, ev = hosted.original, hosted.portable, hosted.ev
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "outputs/v31"
    remote = root / "remote"
    remote.mkdir(parents=True)
    monkeypatch.setattr(original, "ROOT", root)
    monkeypatch.setattr(original, "REMOTE", remote)

    fused = "model.layers.0.linear_attn.in_proj_qkv"
    split = [fused.removesuffix(portable.FUSED) + name for name in portable.SPLIT]
    monkeypatch.setattr(
        portable, "layout", lambda: ({fused: (3, 2)}, {name: (1, 2) for name in split})
    )
    rank = original.grpo.RANK
    weights = {}
    for index, name in enumerate(split, 1):
        weights[portable.key(name, "A")] = torch.full((rank, 2), float(index))
        weights[portable.key(name, "B")] = torch.full((1, rank), float(index + 1))
    config = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "r": rank,
        "lora_alpha": rank * 2,
        "bias": "none",
        "fan_in_fan_out": False,
        "lora_dropout": 0,
        "rank_pattern": {},
        "alpha_pattern": {},
        "use_rslora": False,
        "use_dora": False,
        "use_qalora": False,
        "lora_bias": False,
        "base_model_name_or_path": None,
    }

    def download(url, path):
        if path.name == portable.CONFIG:
            path.write_text(json.dumps(config))
        else:
            save_file(weights, path)  # Provider fixture has no safetensors metadata.

    monkeypatch.setattr(original, "download_file", download)
    steps = [32, 48, 64]

    async def train(service, arm, batches, tiers, budget, contract):
        budget.reserve(1, arm)
        return {
            str(step): {
                "optimizer": f"{arm}/optimizer/{step}",
                "sampler": f"{arm}/sampler/{step}",
            }
            for step in steps
        }

    monkeypatch.setattr(original, "train", train)

    async def save_external(name, **kwargs):
        return SimpleNamespace(
            path=f"tinker://12345678-1234-1234-1234-123456789abc:train:1/external_weights/{name}"
        )

    rest = SimpleNamespace(
        get_weights_info_by_tinker_path=AsyncMock(
            return_value=SimpleNamespace(
                base_model=original.MODEL,
                lora_rank=rank,
                is_lora=True,
            )
        ),
        get_external_weights_urls=AsyncMock(
            return_value=SimpleNamespace(
                urls={portable.CONFIG: "mock-config", portable.WEIGHTS: "mock-weights"},
            )
        ),
    )
    service = SimpleNamespace(
        create_rest_client=lambda: rest,
        create_training_client_from_state=AsyncMock(
            return_value=SimpleNamespace(
                save_weights_external=save_external,
            )
        ),
    )
    capacity = AsyncMock(
        return_value=SimpleNamespace(effective_rate_usd_per_gigabyte_month=0, data=[])
    )
    order = []

    async def remaining(service, budget, spec):
        name, _, checkpoints, _, samples, forced = spec
        order.append(name)
        budget.reserve(1, name)
        if name == "confirmation":
            assert checkpoints == {
                "nominal": "nominal/sampler/32",
                "yield": "yield/sampler/32",
                "untouched": original.MODEL,
            }
            assert samples == 24 and forced
            assert rest.get_external_weights_urls.await_count == 2
        return [
            {
                "arm": arm,
                "lineage": "fixture",
                "yield": 0.9,
                "validity": 1,
                "forced_conditional": 0.99,
                "task": "legacy",
            }
            for arm in checkpoints
        ]

    monkeypatch.setattr(hosted.recovery, "remaining", remaining)
    monkeypatch.setattr(ev, "legacy_report", lambda rows: {"count": len(rows)})
    fresh_scores = []

    def score_row(row, task):
        fresh_scores.append(
            task["outcomes"]["1"]["simulations"]["development"]["passed"]
        )
        return row

    monkeypatch.setattr(ev, "score_row", score_row)
    brief = {
        "brief_id": "fixture",
        "target_focal_length_mm": 30.0,
        "focal_length_tolerance_mm": 1.0,
        "max_first_surface_to_sensor_mm": 40.0,
        "target_f_number": 4.0,
        "f_number_tolerance": 0.2,
        "minimum_simulated_yield_fraction": 0.6,
        "manufacturing_tolerance_profile_ref": {"uri": "fixture", "revision": "1"},
        "mtf_thresholds": [
            {
                "field_angle_deg": [0.0, 0.0],
                "wavelength_um": 0.55,
                "orientation": "sagittal",
                "spatial_frequency_lp_per_mm": 50.0,
                "minimum_mtf_fraction": 0.3,
            }
        ],
    }

    def report(rows, records):
        assert isinstance(records[0]["task"]["brief"], Requirements)
        return {"targets": {"rows": len(rows)}}

    monkeypatch.setattr(ev, "independent_report", report)
    evidence = tmp_path / "outputs/v30/evidence.json"
    evidence.parent.mkdir()
    original.freeze.write_once(
        evidence,
        {"development_draws": {"legacy": {"passes": {"1": [True, True]}}}},
        "evidence",
    )

    legacy = {
        "task_id": "legacy",
        "outcomes": {"1": {"simulations": {"development": {"passed": 1, "tested": 2}}}},
    }
    bundle = (
        {"steps": steps, "model": original.MODEL, "rank": rank},
        {"tiers": {}},
        [],
        None,
        [{"task": legacy}],
        [],
        [],
        [],
        [{"task": {"brief": brief}}],
    )
    budget = original.Budget(remote / "reservations.jsonl")
    result = asyncio.run(hosted.execute(bundle, service, budget, capacity))
    assert order == [
        f"{cohort}-{step}" for step in steps for cohort in ("calibration", "clearance")
    ] + ["legacy", "confirmation"]
    assert result["selection"]["step"] == 32
    assert result["confirmation"]["targets"]["rows"] == 3
    assert result["reserved_token_usd"] == 10
    assert fresh_scores == [2, 2]
    assert legacy["outcomes"]["1"]["simulations"]["development"]["passed"] == 1
    for arm, receipt in result["exports"].items():
        factors = load_file(
            portable.export_root(arm, 32) / "portable" / portable.WEIGHTS
        )
        delta = factors[portable.key(fused, "B")] @ factors[portable.key(fused, "A")]
        expected = torch.cat(
            [
                weights[portable.key(name, "B")] @ weights[portable.key(name, "A")]
                for name in split
            ]
        )
        torch.testing.assert_close(delta, expected)
        assert (
            receipt["fused_rank"] == 48
            and receipt["revision"] == portable.BASE_REVISION
        )
    assert result == load_envelope(remote / "results.json", "report")
    assert asyncio.run(hosted.execute(bundle, None, budget, None)) == result
    with pytest.raises(ValueError, match="reservation cap"):
        budget.reserve(original.CAP, "over-budget")


def test_hosted_authorization_precedes_service(tmp_path, monkeypatch):
    freeze = tmp_path / "freeze.json"
    hosted.original.freeze.write_once(freeze, {"example": 1}, "plan")
    monkeypatch.setattr(hosted.original, "FREEZE", freeze)
    client = Mock()
    monkeypatch.setattr(hosted.original.tinker, "ServiceClient", client)
    monkeypatch.setattr("sys.argv", ["hosted", "--authorize", "incorrect"])
    with pytest.raises(SystemExit, match="2"):
        hosted.main()
    client.assert_not_called()
