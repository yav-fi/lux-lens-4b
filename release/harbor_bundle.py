"""Export the sealed V3.1 training schedule and confirmation panel to Harbor."""

import argparse
import shlex
from collections import Counter
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

from lux_frontier.v2 import grading
from lux_frontier.v2.benchmark import write_json
from release.harbor.verify import score
from research.v30.experiment import rewards
from research.v31 import evaluation, freeze, model
from research.v31.optics import ROOT, write_envelope

ASSETS = Path(__file__).with_name("harbor")

TRAIN = ("manufacturing-aware", "nominal-only", "original-continuous")
EVAL = ("confirmation-yield",)
DOCKER = "FROM python:3.12-slim\nWORKDIR /app\n"
TASK = """version = "1.0"

[metadata]
domain = "optical-engineering"
split = "{split}"
scoring = "{mode}"

[verifier]
environment_mode = "separate"
timeout_sec = 60

[agent]
timeout_sec = 300

[environment]
build_timeout_sec = 600
cpus = 1
memory_mb = 1024
storage_mb = 1024
"""
TEST = """#!/bin/sh
set -eu
cd "$(dirname "$0")"
mkdir -p "${LUX_VERIFIER_DIR:-/logs/verifier}"
python3 verify.py cache.json "${LUX_SUBMISSION:-/logs/artifacts/submission.json}" \
    "${LUX_VERIFIER_DIR:-/logs/verifier}/reward.txt" "$@"
"""


def checksum(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


class PromptCapture:
    """Capture the content passed to the real renderer by the frozen contract."""

    def build_generation_prompt(self, messages):
        self.text = messages[0]["content"]
        return self

    def to_ints(self):
        return []


def export_task(root, split, record, task, prompt, mapping, **metadata):
    original = record["task"]
    task_id = original["task_id"]
    modes = TRAIN if split == "train" else EVAL
    phase = "training" if split == "train" else "development"
    outcomes = {
        str(i): task["outcomes"][str(original_id)] for i, original_id in mapping.items()
    }
    cache = {
        "task": {
            **{k: task[k] for k in ("version", "yield_target")},
            "outcomes": outcomes,
        },
        "mapping": {str(i): original_id for i, original_id in mapping.items()},
        "phase": phase,
        "modes": modes,
        "tier": metadata.pop("tier", None),
        "profile": task["profile"],
        "draw_record": metadata.pop("draw_record", None),
    }
    ids = sorted(mapping)
    if split == "train":
        example = SimpleNamespace(task=original, original_ids=[mapping[i] for i in ids])
        tiers = {task_id: cache["tier"]} if cache["tier"] else {}
        base, bonus, _ = rewards(example, "yield", tiers)
        expected = {
            TRAIN[0]: base + bonus,
            TRAIN[1]: base,
            TRAIN[2]: [
                grading.grade(task, grading.submit(mapping[i]), phase=phase).reward
                for i in ids
            ],
        }
    else:
        responses = [{"starter_id": mapping[i]} for i in ids]
        expected = {
            EVAL[0]: [
                evaluation.score_row({"responses": [{**r, "error": None}]}, task)[
                    "yield"
                ]
                for r in responses
            ]
        }
    for mode, values in expected.items():
        actual = [score(cache, grading.submit(i), mode) for i in ids]
        np.testing.assert_allclose(actual, values, rtol=0, atol=1e-12)
        for bad in ("{", '{"starter_id":99}', '{"starter_id":1,"starter_id":2}', ""):
            assert score(cache, bad, mode) == 0
    best = max(ids, key=lambda i: (expected[modes[0]][i - 1], -i))
    folder = root / split / task_id
    for name in ("environment", "tests", "solution"):
        (folder / name).mkdir(parents=True, exist_ok=False)
    files = {
        "instruction.md": prompt
        + "\n\nSave the JSON object to `/logs/artifacts/submission.json`.\n",
        "task.toml": TASK.format(split=split, mode=modes[0]),
        "environment/Dockerfile": DOCKER,
        "tests/Dockerfile": DOCKER
        + "COPY grading.py verify.py cache.json test.sh /tests/\n",
        "tests/grading.py": Path(grading.__file__).read_text(),
        "tests/verify.py": (ASSETS / "verify.py").read_text(),
        "tests/test.sh": TEST,
        "solution/solve.sh": '#!/bin/sh\nset -eu\nsubmission="${LUX_SUBMISSION:-/logs/artifacts/submission.json}"\nmkdir -p "$(dirname "$submission")"\n'
        + "printf '%s\\n' "
        + shlex.quote(grading.submit(best))
        + ' > "$submission"\n',
    }
    for name, content in files.items():
        path = folder / name
        path.write_text(content, encoding="utf-8")
        if name.endswith(".sh"):
            path.chmod(0o755)
    write_envelope(folder / "tests/cache.json", cache, "grading")
    return {
        "task_id": task_id,
        "split": split,
        "source_task_sha256": grading.digest(original),
        "pool_sha256": grading.digest(
            sorted(c["identity"] for c in original["candidates"])
        ),
        "profile": original["profile"]["name"],
        "draw_phase": phase,
        "modes": modes,
        "prompt_sha256": grading.digest(prompt),
        "mapping": mapping,
        "candidate_identities": {
            c["id"]: c["identity"] for c in original["candidates"]
        },
        "files": {
            str(p.relative_to(folder)): checksum(p)
            for p in sorted(folder.rglob("*"))
            if p.is_file()
        },
        **metadata,
    }


def export(root):
    roster = grading.load_envelope(ROOT / "roster.json", "roster")
    scoring = grading.load_envelope(ROOT / "scoring.json", "scoring")
    plan = grading.load_envelope(ROOT / "freeze.json", "plan")
    if (grading.digest(roster), grading.digest(scoring)) != (
        plan["roster"],
        plan["scoring"],
    ):
        raise ValueError("roster or scoring differs from the original experiment seal")
    capture = PromptCapture()
    renderer = model.Contract(None, capture, [], [], [])
    train = {r["task"]["task_id"]: r for r in roster["train"]}
    if len(train) != len(roster["train"]):
        raise ValueError("training profile IDs must be unique")
    entries = []
    for step, batch in enumerate(roster["schedule"], 1):
        for slot, task_id in enumerate(batch):
            row = train[task_id]
            task = row["task"]
            example, _ = model.presentation(task, renderer, step, slot)
            entries.append(
                export_task(
                    root,
                    "train",
                    row,
                    task,
                    capture.text,
                    dict(enumerate(example.original_ids, 1)),
                    update=step,
                    slot=slot,
                    route=row["route"],
                    tier=roster["tiers"].get(task_id),
                    display_order=[
                        int(line.split()[1])
                        for line in capture.text.splitlines()
                        if line.startswith("Candidate ")
                    ],
                )
            )
    for scored, row in zip(
        freeze.apply_scoring(roster, scoring, "confirmation"),
        roster["confirmation"],
        strict=True,
    ):
        task = scored["task"]
        candidates = task["candidates"]
        renderer.prompt(task, candidates[4:] + candidates[:4])
        alternate = capture.text
        renderer.prompt(task)
        entries.append(
            export_task(
                root,
                "evaluation",
                row,
                task,
                capture.text,
                {c["id"]: c["id"] for c in candidates},
                stratum=row["stratum"],
                lineage=row["lineage"],
                representative=row["representative"],
                display_order=[c["id"] for c in candidates],
                alternate_order=[c["id"] for c in candidates[4:] + candidates[:4]],
                alternate_prompt_sha256=grading.digest(alternate),
                draw_record=scoring["outcomes"][task["task_id"]],
            )
        )
    expected = Counter(train=512, evaluation=96)
    if Counter(e["split"] for e in entries) != expected:
        raise ValueError("unexpected frozen split size")
    write_json(
        root / "manifest.json",
        {
            "schema": 1,
            "sources": {
                p: checksum(ROOT / p)
                for p in ("freeze.json", "roster.json", "scoring.json")
            },
            "freeze_sha256": grading.digest(plan),
            "counts": {
                split: {
                    "profile_tasks": expected[split],
                    "physical_pools": len(
                        {e["pool_sha256"] for e in entries if e["split"] == split}
                    ),
                    "by_type": dict(
                        Counter(
                            e.get("route") or e["stratum"]
                            for e in entries
                            if e["split"] == split
                        )
                    ),
                }
                for split in expected
            },
            "tasks": entries,
        },
    )
    for source in (ASSETS / "README.md", Path("LICENSE")):
        (root / source.name).write_bytes(source.read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as work:
        root = Path(work)
        export(root)
        with ZipFile(args.output, "x", ZIP_DEFLATED, compresslevel=9) as archive:
            for file in sorted(root.rglob("*")):
                if file.is_file():
                    member = ZipInfo(str(file.relative_to(root)))
                    member.create_system = 3
                    member.external_attr = (
                        0o100000 | (file.stat().st_mode & 0o777)
                    ) << 16
                    archive.writestr(
                        member,
                        file.read_bytes(),
                        compress_type=ZIP_DEFLATED,
                        compresslevel=9,
                    )
    checksum_file = args.output.with_suffix(args.output.suffix + ".sha256")
    checksum_file.write_text(f"{checksum(args.output)}  {args.output.name}\n")


if __name__ == "__main__":
    main()
