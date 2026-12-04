"""Extend verified local routes in bounded, reproducible proposal batches."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from pathlib import Path
from time import perf_counter

from lux_frontier.v2.benchmark import provenance
from lux_frontier.v2.grading import digest, load_envelope
from research.v31 import calibrated, margins, optics, shape_probe, targeted
from research.v31.freeze import strict_profile_reversal, write_once

ROOT = optics.ROOT / "expansion"


def factory(parent, index, route, representative, *, guard_spacer):
    if representative or route in ("alignment", "focus"):
        return calibrated.part_specs(parent, index, route, representative)
    if route == "shape":
        return shape_probe.factory(parent, index, route, representative)
    if route == "disagreement":
        return targeted.prescriptions(parent, index, route, representative)
    return margins.prescriptions(
        parent, index, route, representative, guard_spacer=guard_spacer
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "confirmation"))
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--guard-spacer", action="store_true")
    args = parser.parse_args()
    if not (args.start >= 0 and 1 <= args.count <= 100 and 1 <= args.workers):
        parser.error("specify a valid range of at most 100 proposals")
    audit = load_envelope(optics.ROOT / "lineages.json", "audit")
    parents = [p for p in audit["parents"] if p["eligible"]]
    source = digest(
        [
            provenance()["source_hashes"],
            digest(audit),
            Path(__file__).read_text(),
            *(
                Path(m.__file__).read_text()
                for m in (calibrated, margins, optics, shape_probe, targeted)
            ),
        ]
    )
    root = optics.ROOT / "expansion-spacer" if args.guard_spacer else ROOT
    offset = (62_000 if args.guard_spacer else 60_000) if args.stage == "train" else 0
    out = root / args.stage
    records = out / "proposals"
    records.mkdir(parents=True, exist_ok=True)
    receipt = root / f"{args.stage}-{args.start:05d}-{args.count:05d}.json"
    if receipt.exists():
        print(load_envelope(receipt, "summary"))
        return
    rows = []
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {}
        for index in range(args.start + offset, args.start + offset + args.count):
            path = records / f"{index:05d}.json"
            if path.exists():
                row = load_envelope(path, "proposal")
                if row["source"] != source:
                    raise ValueError(f"recipe changed since {path}")
                rows.append(row)
            else:
                pending = pool.submit(
                    calibrated.run,
                    args.stage,
                    index,
                    out,
                    parents,
                    source,
                    partial(factory, guard_spacer=args.guard_spacer),
                )
                futures[pending] = path
        for future in as_completed(futures):
            row = future.result()
            write_once(futures[future], row, "proposal")
            rows.append(row)
            print(f"{args.stage} {len(rows)}/{args.count} {row['route']}", flush=True)
    result = optics.summarize(rows, perf_counter() - started)
    result["strict_crossings"] = sum(
        strict_profile_reversal(r.get("profiles", [])) for r in rows
    )
    write_once(receipt, result, "summary")
    print(result)


if __name__ == "__main__":
    main()
