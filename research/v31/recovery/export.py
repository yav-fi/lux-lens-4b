"""Convert the selected Tinker Qwen3.5 adapter to stock Transformers/PEFT."""

import asyncio
import json
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from huggingface_hub import try_to_load_from_cache
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoModelForCausalLM

from research.v31 import experiment as original

BASE_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
CONFIG = "adapter_config.json"
WEIGHTS = "adapter_model.safetensors"
PREFIX = "base_model.model."
SPLIT = ("in_proj_q", "in_proj_k", "in_proj_v")
FUSED = "in_proj_qkv"
DIRECT = {
    "gate_proj",
    "up_proj",
    "down_proj",
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_z",
    "out_proj",
}


def base_config_sha():
    path = try_to_load_from_cache(original.MODEL, "config.json", revision=BASE_REVISION)
    if not isinstance(path, str):
        raise FileNotFoundError(
            "the pinned public Qwen configuration must be available offline"
        )
    return original.fingerprint(Path(path))


@lru_cache(maxsize=1)
def layout():
    cfg = AutoConfig.from_pretrained(
        original.MODEL,
        revision=BASE_REVISION,
        local_files_only=True,
        trust_remote_code=False,
    ).text_config
    with torch.device("meta"):
        base = AutoModelForCausalLM.from_config(cfg, attn_implementation="eager")
    expected = {
        name: tuple(module.weight.shape)
        for name, module in base.named_modules()
        if isinstance(module, torch.nn.Linear)
        and (
            name == "lm_head"
            or name.startswith("model.layers.")
            and name.rsplit(".", 1)[-1] in DIRECT | {FUSED}
        )
    }
    q = cfg.linear_num_key_heads * cfg.linear_key_head_dim
    v = cfg.linear_num_value_heads * cfg.linear_value_head_dim
    raw = {}
    for name, (out_size, in_size) in expected.items():
        if name.endswith("." + FUSED):
            if out_size != 2 * q + v:
                raise ValueError("unexpected Qwen3.5 fused projection layout")
            for suffix, size in zip(SPLIT, (q, q, v), strict=True):
                raw[name.removesuffix(FUSED) + suffix] = size, in_size
        else:
            raw["model.unembed_tokens" if name == "lm_head" else name] = (
                out_size,
                in_size,
            )
    return expected, raw


def key(name, factor):
    return f"{PREFIX}{name}.lora_{factor}.weight"


def raw_adapter(root):
    config = json.loads((root / CONFIG).read_text())
    expected = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "r": original.grpo.RANK,
        "lora_alpha": 2 * original.grpo.RANK,
        "bias": "none",
        "fan_in_fan_out": False,
        "lora_dropout": 0,
        "rank_pattern": {},
        "alpha_pattern": {},
        "use_rslora": False,
        "use_dora": False,
        "use_qalora": False,
        "lora_bias": False,
        "modules_to_save": None,
        "target_parameters": None,
        "alora_invocation_tokens": None,
    }
    if (
        any(config.get(k) != v for k, v in expected.items())
        or config.get("base_model_name_or_path") not in (None, original.MODEL)
        or config.get("revision") not in (None, BASE_REVISION)
    ):
        raise ValueError("unsupported external base model, rank, or LoRA configuration")
    with safe_open(root / WEIGHTS, framework="pt", device="cpu") as source:
        metadata = source.metadata() or {}
        if any(
            metadata.get(k) not in (None, original.MODEL)
            for k in ("base_model", "base_model_name_or_path")
        ):
            raise ValueError("external tensor metadata names a different base model")
    weights = load_file(root / WEIGHTS, device="cpu")
    expected_shapes = {}
    for name, (out_size, in_size) in layout()[1].items():
        expected_shapes[key(name, "A")] = (original.grpo.RANK, in_size)
        expected_shapes[key(name, "B")] = (out_size, original.grpo.RANK)
    if weights.keys() != expected_shapes.keys() or any(
        t.dtype != torch.float32
        or tuple(t.shape) != expected_shapes[name]
        or not torch.isfinite(t).all()
        for name, t in weights.items()
    ):
        raise ValueError(
            "raw tensor keys, dimensions, rank, dtype or finiteness failed validation"
        )
    return config, weights


def portable_adapter(root, item):
    portable = root / "portable"
    raw_hashes = {
        name: original.fingerprint(root / name)
        for name in (CONFIG, WEIGHTS, "external.json")
    }
    external = json.loads((root / "external.json").read_text())["path"]
    context = dict(
        item,
        external_checkpoint=external,
        raw_files=raw_hashes,
        base=original.MODEL,
        revision=BASE_REVISION,
        trained_rank=original.grpo.RANK,
    )
    if portable.exists():
        receipt = json.loads((portable / "receipt.json").read_text())
        if (
            any(receipt.get(k) != v for k, v in context.items())
            or set(receipt["files"]) != {CONFIG, WEIGHTS}
            or any(
                original.fingerprint(portable / name) != sha
                for name, sha in receipt["files"].items()
            )
        ):
            raise ValueError("existing portable export failed verification")
        return receipt

    config, raw = raw_adapter(root)
    targets = layout()[0]
    rank = original.grpo.RANK
    converted = {}
    for name in targets:
        if name.endswith("." + FUSED):
            qkv = [name.removesuffix(FUSED) + suffix for suffix in SPLIT]
            # Concatenation and block diagonal preserve each original B @ A exactly.
            converted[key(name, "A")] = torch.cat([raw[key(n, "A")] for n in qkv])
            converted[key(name, "B")] = torch.block_diag(
                *(raw[key(n, "B")] for n in qkv)
            )
        else:
            source = "model.unembed_tokens" if name == "lm_head" else name
            for factor in ("A", "B"):
                converted[key(name, factor)] = raw[key(source, factor)]
    config.update(
        base_model_name_or_path=original.MODEL,
        revision=BASE_REVISION,
        inference_mode=True,
        target_modules=sorted(targets),
        rank_pattern={FUSED: 3 * rank},
        alpha_pattern={FUSED: 3 * config["lora_alpha"]},
    )
    with TemporaryDirectory(dir=root) as stage:
        output = Path(stage) / "portable"
        output.mkdir()
        original.write_json(output / CONFIG, config)
        save_file(converted, output / WEIGHTS, metadata={"format": "pt"})
        with safe_open(output / WEIGHTS, framework="pt", device="cpu") as saved:
            if set(saved.keys()) != set(converted) or any(
                not torch.equal(saved.get_tensor(name), t)
                for name, t in converted.items()
            ):
                raise ValueError("portable safetensors failed round-trip verification")
        receipt = dict(
            context,
            fused_rank=3 * rank,
            modules=len(targets),
            files={
                name: original.fingerprint(output / name) for name in (CONFIG, WEIGHTS)
            },
        )
        original.write_json(output / "receipt.json", receipt)
        output.rename(portable)
    return receipt


def export_root(arm, step):
    return original.ROOT / "permanent" / f"{arm}-{step:03d}"


def checked_external(root, arm, step):
    path = json.loads((root / "external.json").read_text())["path"]
    parsed = original.tinker.ParsedCheckpointTinkerPath.from_tinker_path(path)
    if parsed.checkpoint_id != f"external_weights/v31-{arm}-selected-{step:03d}":
        raise ValueError("unexpected external checkpoint path")
    return path


async def export(service, arm, step, item):
    root = export_root(arm, step)
    external = root / "external.json"
    if not external.exists():
        client = await service.create_training_client_from_state(item["optimizer"])
        result = await client.save_weights_external(
            f"v31-{arm}-selected-{step:03d}", ttl_seconds=original.MILESTONE_TTL
        )
        root.mkdir(parents=True, exist_ok=True)
        original.write_json(external, {"path": result.path})
    path = checked_external(root, arm, step)
    if any(not (root / name).exists() for name in (CONFIG, WEIGHTS)):
        urls = (await service.create_rest_client().get_external_weights_urls(path)).urls
        if CONFIG not in urls or {k for k in urls if k.endswith(".safetensors")} != {
            WEIGHTS
        }:
            raise ValueError("unsupported external export file layout")
        for name in (CONFIG, WEIGHTS):
            if not (root / name).exists():
                await asyncio.to_thread(original.download_file, urls[name], root / name)
    return portable_adapter(root, item)
