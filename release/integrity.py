"""Verify the closed-archive file inventory using its original release receipt."""

import argparse
from hashlib import file_digest
from pathlib import Path

from lux_frontier.v2.grading import load_envelope


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    manifest = load_envelope(args.manifest, "release")
    for name, expected in manifest["files"].items():
        path = Path(name)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"unsafe manifest path: {path}")
        with path.open("rb") as stream:
            actual = file_digest(stream, "sha256").hexdigest()
        if (
            actual != expected["sha256"]
            or path.stat().st_size != expected["size_bytes"]
        ):
            raise ValueError(f"mismatched SHA-256: {path}")
    print(f"Verified {len(manifest['files'])} archive members.")


if __name__ == "__main__":
    main()
