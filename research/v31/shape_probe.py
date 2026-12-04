"""Train-only check of robustness to stronger cancelling element powers."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

from lux_frontier.v2.benchmark import provenance
from lux_frontier.v2.grading import digest, load_envelope
from lux_frontier.v2.optics import PROFILES, build_optic, paraxial_matrix
from research.v31 import calibrated, optics
from research.v31.freeze import write_once

ROOT = optics.ROOT / "shape-power"


def factory(parent, index, route, _representative):
    profiles = (calibrated.SHAPE_PROCESS.name,)
    PROFILES[profiles[0]] = calibrated.SHAPE_PROCESS

    def pool(magnitude):
        positives = sum(p for p in parent["powers"] if p > 0)
        alternate = dict(
            parent,
            powers=[
                -magnitude if p < 0 else p * (1 + magnitude) / positives
                for p in parent["powers"]
            ],
        )
        return optics.pool_for(alternate, route, index, True)

    mild = pool(0.22)
    strong = pool(0.94)
    optic, _ = build_optic(mild[-1])
    focal = paraxial_matrix(mild[-1], optic)["efl_mm"]
    starters = [calibrated.scaled(design, focal) for design in strong[:4] + mild[4:]]
    return starters, profiles, (1, 0.0, 0.0029, 0.0, 0.14, 0.15, 0.42), {}


def main():
    audited = load_envelope(optics.ROOT / "lineages.json", "audit")
    parents = [p for p in audited["parents"] if p["eligible"]]
    source = digest(
        [
            provenance()["source_hashes"],
            digest(audited),
            *(Path(m.__file__).read_text() for m in (calibrated, optics)),
            Path(__file__).read_text(),
        ]
    )
    store = ROOT / "train"
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=3) as workers:
        futures = [
            workers.submit(
                calibrated.run, "diagnostic", i, store, parents, source, factory
            )
            for i in (40_000, 40_005, 40_010, 40_015)
        ]
        rows = []
        for future in futures:
            row = future.result()
            write_once(
                store / "proposals" / f"{row['index']:05d}.json", row, "proposal"
            )
            rows.append(row)
    summary = optics.summarize(rows, perf_counter() - started)
    write_once(ROOT / "diagnostic.json", summary, "summary")
    print(summary)


if __name__ == "__main__":
    main()
