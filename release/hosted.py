"""Explicitly authorized, isolated hosted replay of the frozen V3.1 method."""

import argparse
import asyncio

from lux_frontier.v2.grading import digest, load_envelope
from research.v31 import experiment
from research.v31.release.readout import rebuilt_bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authorize", required=True, metavar="FROZEN_PLAN_SHA256")
    args = parser.parse_args()
    if experiment.REMOTE.exists() or (experiment.ROOT / "permanent").exists():
        parser.error(
            "use a fresh replay workspace without outputs/v31/remote or outputs/v31/permanent"
        )
    plan = load_envelope(experiment.FREEZE, "plan")
    if args.authorize != digest(plan):
        parser.error("authorization does not match the original frozen plan")
    asyncio.run(experiment.execute(rebuilt_bundle()))


if __name__ == "__main__":
    main()
