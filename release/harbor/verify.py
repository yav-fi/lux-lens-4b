"""Standard-library verifier, isolated in the Harbor verifier image."""

import argparse
from pathlib import Path

if __package__:
    from lux_frontier.v2.grading import MAX_RESPONSE_BYTES, grade, load_envelope
else:
    from grading import MAX_RESPONSE_BYTES, grade, load_envelope


def score(cache, response, mode):
    phase = cache["phase"]
    if mode == "original-continuous":
        return grade(cache["task"], response, phase=phase).reward
    if mode == "confirmation-yield":
        return grade(cache["task"], response, phase=phase).yield_fraction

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
