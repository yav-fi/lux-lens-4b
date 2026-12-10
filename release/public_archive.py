"""Build a publication copy from the sealed V3.1 archive and its inventory."""

import argparse
import json
import tarfile
from hashlib import file_digest
from io import BytesIO
from pathlib import Path

from lux_frontier.v2.grading import digest, load_envelope

# Historical notes with public-facing text edits. The original tar remains local.
NOTES = (
    "research/v2-log.md",
    "research/v21-log.md",
    "research/v30/REPRODUCTION.md",
)
ADDITIONS = {
    "THIRD_PARTY.md": "THIRD_PARTY.md",
    "release/models/LICENSE-APACHE-2.0": "release/models/LICENSE-APACHE-2.0",
    "release/models/QWEN-NOTICE.md": "release/models/QWEN-NOTICE.md",
}


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def build(source, receipt, output):
    manifest = load_envelope(receipt, "release")
    if sha(source) != manifest["archive_sha256"]:
        raise ValueError("closed archive differs from the original receipt")
    files = {}
    inventory = "V31_ARCHIVE_MANIFEST.json"
    with tarfile.open(source) as old, tarfile.open(output, "x") as public:
        members = old.getmembers()
        if {m.name for m in members} != {*manifest["files"], inventory} or len(
            members
        ) != len(manifest["files"]) + 1:
            raise ValueError(
                "closed archive inventory differs from the original receipt"
            )
        for member in members:
            name = member.name
            path = Path(name)
            if not member.isfile() or path.is_absolute() or ".." in path.parts:
                raise ValueError(f"unexpected closed-archive member: {name}")
            if name == inventory:
                with old.extractfile(member) as stream:
                    embedded = json.load(stream)
                if any(
                    embedded.get(k) != manifest[k]
                    for k in ("hashes", "files", "source_head")
                ):
                    raise ValueError(
                        "embedded closed-archive inventory differs from the original receipt"
                    )
                continue
            expected = manifest["files"][name]
            with old.extractfile(member) as stream:
                if (
                    member.size != expected["size_bytes"]
                    or file_digest(stream, "sha256").hexdigest() != expected["sha256"]
                ):
                    raise ValueError(f"closed-archive checksum mismatch: {name}")
                if name in NOTES:
                    continue
                stream.seek(0)
                public.addfile(member, stream)
                files[name] = expected
        for name, path in sorted(
            {
                **{name: name for name in NOTES},
                **{path: name for name, path in ADDITIONS.items()},
            }.items()
        ):
            data = Path(path).read_bytes()
            member = tarfile.TarInfo(name)
            member.size = len(data)
            public.addfile(member, BytesIO(data))
            files[name] = {"size_bytes": len(data), "sha256": sha(Path(path))}

        embedded = {
            **embedded,
            "files": files,
            "original_archive_sha256": manifest["archive_sha256"],
        }
        data = json.dumps(embedded, indent=2).encode() + b"\n"
        member = tarfile.TarInfo(inventory)
        member.size = len(data)
        public.addfile(member, BytesIO(data))

    public_manifest = {
        **manifest,
        "archive": output.name,
        "archive_sha256": sha(output),
        "archive_size_bytes": output.stat().st_size,
        "original_archive_sha256": manifest["archive_sha256"],
        "original_manifest_sha256": sha(receipt),
        "replaced_public_notes": {name: manifest["files"][name] for name in NOTES},
        "files": files,
    }
    output.with_name("public-reproduction-manifest.json").write_text(
        json.dumps(
            {"release": public_manifest, "sha256": digest(public_manifest)}, indent=2
        )
        + "\n"
    )
    output.with_suffix(output.suffix + ".sha256").write_text(
        f"{public_manifest['archive_sha256']}  {output.name}\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.source, args.receipt, args.output)


if __name__ == "__main__":
    main()
