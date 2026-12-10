"""Stage the verified portable adapter files and per-arm model cards."""

import json
import shutil
from hashlib import file_digest
from pathlib import Path

from lux_frontier.v2.grading import load_envelope

ROOT = Path("outputs/v31")
ASSETS = Path(__file__).with_name("models")


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def main():
    manifest = load_envelope(ROOT / "release/adapter-freeze.json", "release")
    for arm, role, summary in (
        ("yield", "manufacturing-aware", "83.97% yield and 99.78% JSON validity"),
        ("nominal", "nominal-only", "82.19% yield and 99.89% JSON validity"),
    ):
        source = ROOT / "permanent" / f"{arm}-032"
        portable = source / "portable"
        receipt = json.loads((portable / "receipt.json").read_bytes())
        if receipt["revision"] != manifest["base_revision"]:
            raise ValueError("pinned base revision differs from release manifest")
        for directory, checksums in (
            (source, receipt["raw_files"]),
            (portable, receipt["files"]),
        ):
            for filename, expected in checksums.items():
                path = directory / filename
                if (
                    sha(path) != expected
                    or manifest["files"][str(path)]["sha256"] != expected
                ):
                    raise ValueError(f"adapter checksum mismatch: {path}")
        if (
            sha(portable / "receipt.json")
            != manifest["files"][str(portable / "receipt.json")]["sha256"]
        ):
            raise ValueError("export receipt differs from release manifest")
        out = ROOT / "release" / "huggingface" / f"lux-lens-4b-{role}-v3.1"
        out.mkdir(parents=True, exist_ok=True)
        for filename in receipt["files"]:
            shutil.copyfile(portable / filename, out / filename)
        for filename in (
            "load_adapter.py",
            "requirements.txt",
            "LICENSE-APACHE-2.0",
            "QWEN-NOTICE.md",
        ):
            shutil.copyfile(ASSETS / filename, out / filename)
        shutil.copyfile("LICENSE", out / "LICENSE")
        public_receipt = {
            k: v
            for k, v in receipt.items()
            if k not in ("sampler", "optimizer", "external_checkpoint")
        }
        public_receipt["original_receipt_sha256"] = sha(portable / "receipt.json")
        (out / "receipt.json").write_text(json.dumps(public_receipt, indent=2) + "\n")
        extra = (
            "Primary adapter with a certified manufacturing tier bonus."
            if arm == "yield"
            else ("Matched experimental control with nominal rewards only.")
        )
        card = (ASSETS / "MODEL_CARD.md").read_text()
        (out / "README.md").write_text(
            card.replace("{{arm}}", role)
            .replace("{{role}}", extra)
            .replace("{{summary}}", summary)
        )
        files = sorted(p for p in out.iterdir() if p.name != "SHA256SUMS")
        (out / "SHA256SUMS").write_text("".join(f"{sha(p)}  {p.name}\n" for p in files))
        print(out)


if __name__ == "__main__":
    main()
