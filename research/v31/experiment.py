"""Assemble a reproducible V3.1 plan and gate all remote execution."""

import argparse
import asyncio
import fcntl
import json
import math
from hashlib import file_digest
from http.client import HTTPException
from pathlib import Path
from statistics import mean
from urllib.parse import urlparse
from urllib.request import urlopen

import tinker

from lux_frontier.tinker_backend import MODEL
from lux_frontier.v2.benchmark import write_json
from lux_frontier.v2.grading import digest, load_envelope
from research.v28 import experiment as grpo
from research.v31 import evaluation as ev
from research.v31 import freeze, model
from research.v31.lineages import archived_development
from research.v31.optics import ROOT

CAP = 60.0
REMOTE = ROOT / "remote"
FREEZE = ROOT / "freeze.json"
RECOVERY_INTERVAL = 8
RECOVERY_TTL = 48 * 3600
MILESTONE_TTL = 30 * 86400


def fingerprint(path):
    with path.open("rb") as fp:
        return file_digest(fp, "sha256").hexdigest()


def metadata(tasks, stratum):
    return [
        {
            "task": t,
            "lineage": t["candidates"][0]["prescription"]["ancestry"],
            "stratum": stratum,
            "representative": True,
        }
        for t in tasks
    ]


def prepare():
    roster = load_envelope(ROOT / "roster.json", "roster")
    scoring = load_envelope(ROOT / "scoring.json", "scoring")
    audited = load_envelope(ROOT / "lineages.json", "audit")
    parent_layouts = {
        r["id"]: repr((r["signs"], r["stop"])) for r in audited["parents"]
    }
    contract = model.contract()
    legacy_tasks, clearance_tasks = archived_development()
    calibration = freeze.apply_scoring(roster, scoring, "calibration")
    confirmation = freeze.apply_scoring(roster, scoring, "confirmation")
    for row in confirmation:
        row["coarse"] = parent_layouts[row["lineage"]]
    legacy = list(
        ev.evaluation_roster(
            metadata(legacy_tasks, "legacy"), contract, historical=True
        )
    )
    clearance = list(
        ev.evaluation_roster(
            metadata(clearance_tasks, "clearance"), contract, historical=True
        )
    )
    calibration_rows = list(ev.evaluation_roster(calibration, contract))
    confirmation_rows = list(ev.evaluation_roster(confirmation, contract))
    baseline = ev.baseline_archive(legacy)
    recorded_base = [
        json.loads(line)
        for line in Path(
            "outputs/v23/matched/development-fixed-choice/full-logprobs.jsonl",
        )
        .read_text()
        .splitlines()
    ]
    recorded_base = {
        (r["task"], r["order"]): r for r in recorded_base if r["policy"] == "untouched"
    }
    for r in legacy:
        check = recorded_base[r["task"]["task_id"], r["order"]]
        if (digest(r["prompt"]), digest(r["task"])) != (
            check["prompt_tokens_sha256"],
            check["task_sha256"],
        ):
            raise ValueError("historical unrestricted baseline prompt changed")
    batches = list(model.make_batches(roster, contract))
    if len(batches) != freeze.UPDATES or any(
        len(b.examples) != freeze.BATCH for b in batches
    ):
        raise ValueError("unexpected training dose")
    train_tok, syntax_tok = map(
        sum, zip(*(b.token_counts() for b in batches), strict=True)
    )

    def quote(rows, arms, samples, forced):
        return arms * sum(
            ev.row_quote(r["prompt"], contract.tails, samples, forced) for r in rows
        )

    costs = {
        "grpo": 4 * train_tok * grpo.shared.RATE,
        "syntax": 4 * syntax_tok * grpo.shared.RATE,
        "calibration": len(freeze.STEPS)
        * quote(calibration_rows, 2, ev.CALIBRATION_SAMPLES, False),
        "clearance": len(freeze.STEPS) * quote(clearance, 2, 0, True),
        "legacy": quote(legacy, 2, ev.LEGACY_SAMPLES, False),
        "confirmation": quote(confirmation_rows, 3, ev.CONFIRMATION_SAMPLES, True),
    }
    source = (
        *sorted(Path(__file__).parent.glob("*.py")),
        Path(__file__).with_name("PROTOCOL.md"),
        Path(grpo.__file__),
        Path("research/v30/experiment.py"),
        Path("lux_frontier/v2/grading.py"),
        Path("lux_frontier/v2/benchmark.py"),
        Path("lux_frontier/v2/optics.py"),
        Path("lux_frontier/tinker_backend.py"),
        Path("uv.lock"),
    )
    plan = {
        "version": "3.1",
        "model": MODEL,
        "model_seed": model.TRAINING_SEED,
        "rank": grpo.RANK,
        "group": grpo.GROUP,
        "temperature": grpo.TEMPERATURE,
        "mixture_uniform": grpo.EXPLORATION,
        "uniform_kl": grpo.UNIFORM_KL,
        "lr": grpo.LR,
        "steps": list(freeze.STEPS),
        "roster": digest(roster),
        "scoring": digest(scoring),
        "lineage_audit": digest(audited),
        "sources": {str(p): fingerprint(p) for p in source},
        "train_schedule": digest(
            [
                [
                    (x.task["task_id"], digest(x.tokens), x.original_ids)
                    for x in b.examples
                ]
                for b in batches
            ]
        ),
        "prompts": {
            k: digest(
                [(r["task"]["task_id"], r["order"], digest(r["prompt"])) for r in rows]
            )
            for k, rows in (
                ("legacy", legacy),
                ("clearance", clearance),
                ("calibration", calibration_rows),
                ("confirmation", confirmation_rows),
            )
        },
        "untouched_archive": digest(baseline),
        "syntax_weight": model.FORMAT_WEIGHT,
        "syntax_logit_grpo_fraction": model.FORMAT_GRADIENT_CAP,
        "syntax_tails": contract.tails,
        "costs": costs,
        "total_uncached_usd": sum(costs.values()),
        "token_cap_usd": CAP,
        "confirmation_lineages": len(confirmation_rows) // 8,
    }
    if plan["total_uncached_usd"] > CAP:
        raise ValueError("uncached token quote exceeds $60")
    return (
        plan,
        roster,
        batches,
        contract,
        legacy,
        clearance,
        baseline,
        calibration_rows,
        confirmation_rows,
    )


class Budget:
    def __init__(self, path):
        self.path = path
        self.reserved = (
            sum(json.loads(line)["usd"] for line in path.read_text().splitlines())
            if path.exists()
            else 0.0
        )

    def reserve(self, cost, purpose):
        if self.reserved + cost > CAP:
            raise ValueError("V3.1 would exceed its $60 token reservation cap")
        with self.path.open("a") as fp:
            fp.write(json.dumps({"purpose": purpose, "usd": cost}) + "\n")
        self.reserved += cost


def saved_state(path):
    return (
        json.loads(path.read_text()) if path.exists() else {"step": 0, "milestones": {}}
    )


async def train(service, arm, batches, tiers, budget, contract):
    directory = REMOTE / arm
    directory.mkdir(parents=True, exist_ok=True)
    progress = directory / "progress.json"
    state = saved_state(progress)
    if (
        state["step"] == freeze.UPDATES
        and "sampler" in state["milestones"][str(freeze.UPDATES)]
    ):
        return state["milestones"]
    if state["step"]:
        client = await service.create_training_client_from_state_with_optimizer(
            state["optimizer"]
        )
    else:
        client = await service.create_lora_training_client(
            base_model=MODEL,
            rank=grpo.RANK,
            seed=model.TRAINING_SEED,
        )
    asynchronous = tinker.AdamParams(
        learning_rate=grpo.LR,
        beta1=grpo.ADAM_BETAS[0],
        beta2=grpo.ADAM_BETAS[1],
        grad_clip_norm=grpo.GRAD_CLIP_NORM,
    )

    async def sampler(step):
        milestone = state["milestones"][str(step)]
        if "sampler" not in milestone:
            saved = await client.save_weights_for_sampler(
                f"v31-{arm}-{step:03d}", ttl_seconds=MILESTONE_TTL
            )
            milestone["sampler"] = saved.path
            write_json(progress, state)

    if state["step"] in freeze.STEPS:
        await sampler(state["step"])
    for step in range(state["step"] + 1, freeze.UPDATES + 1):
        batch = batches[step - 1]
        examples = batch.examples
        data, masks = batch.datums(contract)
        budget.reserve(
            2 * sum(d.model_input.length for d in data) * grpo.shared.RATE,
            {"arm": arm, "update": step},
        )
        journal = []
        result = await client.forward_backward_custom(
            data,
            model.callback(examples, masks, tiers, arm, step, journal),
        )
        if len(journal) != len(examples) or not math.isfinite(
            result.metrics["loss:sum"]
        ):
            raise ValueError("incomplete loss or invalid sampled update")
        await client.optim_step(asynchronous)
        write_json(
            directory / f"update-{step:03d}.json",
            {"groups": journal, "metrics": result.metrics},
        )
        if step % RECOVERY_INTERVAL == 0:
            ttl = MILESTONE_TTL if step in freeze.STEPS else RECOVERY_TTL
            optimizer = await client.save_state(
                f"v31-{arm}-{step:03d}", ttl_seconds=ttl
            )
            state.update(step=step, optimizer=optimizer.path)
            if step in freeze.STEPS:
                state["milestones"][str(step)] = {"optimizer": optimizer.path}
            write_json(progress, state)
            if step in freeze.STEPS:
                await sampler(step)
        print(f"{arm} GRPO update {step}/{freeze.UPDATES}", flush=True)
    return state["milestones"]


def select_checkpoint(scores):
    def pooled(row):
        return mean(r["yield"] for r in row["calibration"].values())

    eligible = [
        step
        for step, row in scores.items()
        if all(
            r["validity"] >= freeze.VALIDITY_FLOOR for r in row["calibration"].values()
        )
        and row["clearance"]["yield"]["forced_conditional"] >= freeze.CLEARANCE_FLOOR
    ]
    candidate = eligible or list(scores)
    highest = max(pooled(scores[s]) for s in candidate)
    return min(
        s for s in candidate if pooled(scores[s]) >= highest - freeze.EARLY_GAP
    ), eligible


def download_file(url, path):
    if urlparse(url).scheme != "https":
        raise ValueError("checkpoint downloads require HTTPS")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    try:
        with urlopen(url, timeout=120) as response, temporary.open("wb") as fp:
            if urlparse(response.url).scheme != "https":
                raise ValueError("checkpoint download redirected off HTTPS")
            while block := response.read(1024 * 1024):
                fp.write(block)
        temporary.replace(path)
    except (OSError, HTTPException, ValueError):
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"checkpoint download failed for {path.name}") from None


async def permanent_adapter(service, arm, step, item):
    from safetensors import safe_open

    root = ROOT / "permanent" / f"{arm}-{step:03d}"
    root.mkdir(parents=True, exist_ok=True)
    receipt_path = root / "receipt.json"
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        if receipt["sampler"] != item["sampler"] or any(
            fingerprint(root / path) != sha for path, sha in receipt["files"].items()
        ):
            raise ValueError(f"exported {arm} adapter failed integrity check")
        return receipt
    checkpoint_path = root / "external.json"
    if checkpoint_path.exists():
        checkpoint = json.loads(checkpoint_path.read_text())["path"]
    else:
        client = await service.create_training_client_from_state(item["optimizer"])
        exported = await client.save_weights_external(
            f"v31-{arm}-selected-{step:03d}",
            ttl_seconds=MILESTONE_TTL,
        )
        checkpoint = exported.path
        write_json(checkpoint_path, {"path": checkpoint})
    urls = (
        await service.create_rest_client().get_external_weights_urls(checkpoint)
    ).urls
    files = {}
    for relative, url in sorted(urls.items()):
        key = Path(relative)
        if (
            key.is_absolute()
            or ".." in key.parts
            or key.name in ("receipt.json", "external.json")
        ):
            raise ValueError("invalid external checkpoint filename")
        if not (root / key).exists():
            await asyncio.to_thread(download_file, url, root / key)
        files[relative] = fingerprint(root / key)
    configs = [path for path in files if Path(path).name == "adapter_config.json"]
    weights = [path for path in files if path.endswith(".safetensors")]
    if len(configs) != 1 or not weights:
        raise ValueError(
            "portable export did not produce a LoRA config and safetensors"
        )
    config = json.loads((root / configs[0]).read_text())
    if config.get("base_model_name_or_path") != MODEL or config.get("r") != grpo.RANK:
        raise ValueError("external adapter has unexpected base model or rank")
    for name in weights:
        with safe_open(root / name, framework="pt", device="cpu") as fp:
            if not any("lora" in k.lower() for k in fp):
                raise ValueError("external adapter has no LoRA tensors")
    receipt = {
        "base": MODEL,
        "rank": grpo.RANK,
        "sampler": item["sampler"],
        "optimizer": item["optimizer"],
        "external_checkpoint": checkpoint,
        "files": files,
    }
    write_json(receipt_path, receipt)
    return receipt


async def execute(bundle):
    plan, roster, batches, contract, legacy, clearance, baseline, cal, confirm = bundle
    service = tinker.ServiceClient()
    budget = Budget(REMOTE / "reservations.jsonl")
    states = {
        a: await train(service, a, batches, roster["tiers"], budget, contract)
        for a in ("nominal", "yield")
    }
    selection_path = REMOTE / "selection.json"
    if selection_path.exists():
        selection = load_envelope(selection_path, "selection")
        if selection["freeze"] != digest(plan):
            raise ValueError("saved selection does not match the authorized freeze")
        step = selection["step"]
        if selection["checkpoints"] != {
            a: items[str(step)]["sampler"] for a, items in states.items()
        }:
            raise ValueError("saved selection refers to different sampler checkpoints")
    else:
        scores = {}
        for step in freeze.STEPS:
            checkpoints = {
                a: items[str(step)]["sampler"] for a, items in states.items()
            }
            scores[step] = {
                "calibration": ev.means(
                    await ev.collect(
                        service,
                        budget,
                        f"calibration-{step}",
                        cal,
                        checkpoints,
                        contract,
                        samples=ev.CALIBRATION_SAMPLES,
                        forced=False,
                    )
                ),
                "clearance": ev.means(
                    await ev.collect(
                        service,
                        budget,
                        f"clearance-{step}",
                        clearance,
                        checkpoints,
                        contract,
                        samples=0,
                        forced=True,
                    )
                ),
            }
        step, eligible = select_checkpoint(scores)
        selection = {
            "freeze": digest(plan),
            "step": step,
            "eligible": eligible,
            "scores": {str(k): v for k, v in scores.items()},
            "checkpoints": {
                a: items[str(step)]["sampler"] for a, items in states.items()
            },
        }
        freeze.write_once(selection_path, selection, "selection")
    checkpoints = {
        a: milestones[str(step)]["sampler"] for a, milestones in states.items()
    }
    exports = {
        arm: await permanent_adapter(service, arm, step, milestones[str(step)])
        for arm, milestones in states.items()
    }
    rows = await ev.collect(
        service,
        budget,
        "legacy",
        legacy,
        checkpoints,
        contract,
        samples=ev.LEGACY_SAMPLES,
        forced=False,
    )
    archived = ev.legacy_report(rows + baseline)
    legacy_evidence = load_envelope(Path("outputs/v30/evidence.json"), "evidence")
    fresh = {r["task"]["task_id"]: r["task"] for r in legacy}
    for key, task in fresh.items():
        for i, bits in legacy_evidence["development_draws"][key]["passes"].items():
            task["outcomes"][i]["simulations"]["development"] = {
                "passed": sum(bits),
                "tested": len(bits),
            }
    fresh_stats = ev.legacy_report(
        [ev.score_row(r, fresh[r["task"]]) for r in rows + baseline]
    )
    confirmation_rows = await ev.collect(
        service,
        budget,
        "confirmation",
        confirm,
        {"untouched": MODEL, **checkpoints},
        contract,
        samples=ev.CONFIRMATION_SAMPLES,
        forced=True,
    )
    report = {
        "plan": plan,
        "selection": selection,
        "exports": exports,
        "legacy": archived,
        "legacy_fresh": fresh_stats,
        "confirmation": ev.independent_report(confirmation_rows, confirm),
        "reserved_token_usd": budget.reserved,
    }
    freeze.write_once(REMOTE / "results.json", report, "report")
    print(json.dumps(report["confirmation"]["targets"], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "freeze", "execute"))
    parser.add_argument("--authorization", metavar="FREEZE_SHA256")
    args = parser.parse_args()
    if args.action == "execute" and not args.authorization:
        parser.error(
            "execution requires separate authorization for the exact frozen plan"
        )
    bundle = prepare()
    plan = bundle[0]
    if args.action == "plan":
        print(json.dumps(plan, indent=2))
    elif args.action == "freeze":
        freeze.write_once(FREEZE, plan, "plan")
        print(
            f"Frozen plan {digest(plan)}; uncached token quote ${plan['total_uncached_usd']:.2f}"
        )
    else:
        frozen = load_envelope(FREEZE, "plan")
        if plan != frozen or args.authorization != digest(frozen):
            raise ValueError("explicit approval must match the unchanged frozen plan")
        REMOTE.mkdir(parents=True, exist_ok=True)
        with (REMOTE / "run.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            asyncio.run(execute(bundle))


if __name__ == "__main__":
    main()
