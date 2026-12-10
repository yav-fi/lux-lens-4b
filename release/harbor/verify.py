"""Standard-library verifier, isolated in the Harbor verifier image."""

import argparse
import json
import math
from pathlib import Path

if __package__:
    from lux_frontier.v2.grading import (
        MAX_RESPONSE_BYTES,
        grade,
        load_envelope,
        unique_object,
    )
else:
    from grading import MAX_RESPONSE_BYTES, grade, load_envelope, unique_object


def clearance_conditional(task, response, phase):
    try:
        if len(response.encode("utf-8")) > MAX_RESPONSE_BYTES:
            return 0.0
        payload = json.loads(response, object_pairs_hook=unique_object)
        if not isinstance(payload, dict) or set(payload) != {"forced_logps"}:
            return 0.0
        logps = payload["forced_logps"]
        if (
            not isinstance(logps, list)
            or len(logps) != 8
            or any(
                type(p) not in (int, float) or not math.isfinite(p) or p > 0
                for p in logps
            )
        ):
            return 0.0
    except (ValueError, OverflowError, RecursionError):
        return 0.0
    eligible = [
        (logps[int(i) - 1], row["simulations"][phase])
        for i, row in task["outcomes"].items()
        if row["nominal_pass"]
    ]
    if not eligible:
        return 0.0
    peak = max(logp for logp, _ in eligible)
    weights = [math.exp(logp - peak) for logp, _ in eligible]
    return sum(
        w * row["passed"] / row["tested"] for w, (_, row) in zip(weights, eligible)
    ) / sum(weights)


def score(cache, response, mode):
    phase = cache["phase"]
    task = cache["task"]
    if mode == "clearance-forced-conditional":
        return clearance_conditional(task, response, phase)
    if mode.startswith("legacy-fresh-"):
        task = {**task, "outcomes": cache["fresh_outcomes"]}
    if mode == "original-continuous":
        return grade(task, response, phase=phase).reward
    if mode.endswith(("-yield", "-pass")) or mode in (
        "clearance-action",
        "json-validity",
        "nominal-feasibility",
    ):
        result = grade(task, response, phase=phase)
        if mode == "json-validity":
            return float(result.starter_id is not None)
        if mode == "nominal-feasibility":
            return float(result.nominal_pass)
        if mode.endswith("-pass"):
            return float(result.final_pass)
        return result.yield_fraction

    result = grade(cache["task"], response, mode="nominal")
    if mode == "nominal-only" or not result.nominal_pass or not cache["tier"]:
        return result.reward
    high = cache["tier"]["high"]
    feasible = sum(row["nominal_pass"] for row in cache["task"]["outcomes"].values())
    magnitude = min(0.45, 1.25 * cache["tier"]["fresh_min_gap"])
    original_id = cache["mapping"][str(result.starter_id)]
    return result.reward + magnitude * ((original_id in high) - len(high) / feasible)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("submission", type=Path)
    parser.add_argument("reward", type=Path)
    parser.add_argument("--mode")
    args = parser.parse_args()
    cache = load_envelope(args.cache, "grading")
    mode = args.mode or cache["modes"][0]
    if mode not in cache["modes"]:
        parser.error("mode unavailable for this task")
    try:
        with args.submission.open("rb") as stream:
            raw = stream.read(MAX_RESPONSE_BYTES + 1)
        response = raw.decode() if len(raw) <= MAX_RESPONSE_BYTES else ""
    except (FileNotFoundError, IsADirectoryError, UnicodeError):
        response = ""
    args.reward.write_text(f"{score(cache, response, mode):.17g}\n")


if __name__ == "__main__":
    main()
