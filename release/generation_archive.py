"""Package local V3.1 task-production evidence omitted by the closed archive."""

import argparse
import gzip
import json
import tarfile
from hashlib import file_digest
from io import BytesIO
from pathlib import Path

V31 = Path("outputs/v31")
HISTORICAL = (
    "v23/pilot",
    "v24/new-train",
    "v24/precision-train",
    "v26/expansion-002",
    "v26/expansion-003",
)
GENERATORS = (
    ".",
    "calibrated",
    "targeted",
    "margins",
    "margins-recheck",
    "margins-spacer",
    "shape-power",
    "focus-depth",
    "expansion",
    "expansion-spacer",
    "amended",
)


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def inventory():
    paths = {
        V31 / "cpu-host-2026-12-04" / name
        for name in ("parity.tgz", "parity.tgz.sha256", "parity-check.txt")
    }
    paths.update(
        Path(name)
        for name in (
            "outputs/v26/expanded/plan.json",
            "outputs/v26/expanded/expanded-data.json",
            "outputs/v30/evidence.json",
            "outputs/v24/optical-screen.json",
            "LICENSE",
            "release/GENERATION.md",
            "release/generation-selection.json",
        )
    )
    missing = []
    for gen in GENERATORS:
        root = V31 / gen
        paths.update(root.glob("*.py"))
        paths.update(root.glob("*.json"))
        for stage in ("train", "calibration", "confirmation"):
            group = root / stage
            if not group.is_dir():
                continue
            paths.update(group.glob("*.json"))
            proposals = sorted((group / "proposals").glob("*.json"))
            paths.update(proposals)
            paths.update((group / "replay-data").glob("*.json"))
            for file in proposals:
                proposal = json.loads(file.read_bytes())["proposal"]
                for profile in proposal.get("profiles") or ():
                    key = profile["task"]["task_id"]
                    replay = group / "replay-data" / f"{key}.json"
                    if not replay.is_file():
                        missing.append(str(replay))
    for name in HISTORICAL:
        root = Path("outputs") / name
        manifest = root / "manifest.json"
        paths.add(manifest)
        for entry in json.loads(manifest.read_bytes())["manifest"]["task_index"]:
            if entry["split"] not in ("train", "development"):
                raise ValueError("historical roster includes an unauthorized split")
            key = entry["id"]
            paths.add(root / "tasks" / f"{key}.json")
            replay = root / "replay-data" / f"{key}.json"
            if replay.is_file():
                paths.add(replay)
            else:
                missing.append(str(replay))
    return sorted(paths), sorted(set(missing))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    paths, missing = inventory()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    manifest = {}
    with (
        args.output.open("xb") as output,
        gzip.GzipFile(
            fileobj=output, filename="", mode="wb", compresslevel=1, mtime=0
        ) as stream,
        tarfile.open(fileobj=stream, mode="w|") as archive,
    ):
        for path in paths:
            info = tarfile.TarInfo(str(path))
            info.size = path.stat().st_size
            with path.open("rb") as data:
                archive.addfile(info, data)
                data.seek(0)
                manifest[str(path)] = file_digest(data, "sha256").hexdigest()
        report = json.dumps(
            {"files": manifest, "missing_replays": missing}, indent=2
        ).encode()
        info = tarfile.TarInfo("generation-manifest.json")
        info.size = len(report)
        archive.addfile(info, BytesIO(report))
    args.output.with_suffix(args.output.suffix + ".sha256").write_text(
        f"{sha(args.output)}  {args.output.name}\n"
    )
    print(f"{len(paths)} files; {len(missing)} missing replay files")
    for path in missing[:10]:
        print(path)


if __name__ == "__main__":
    main()
