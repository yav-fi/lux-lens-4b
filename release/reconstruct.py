"""Re-select the sealed curriculum and replay an independent physics stream."""

import json
from pathlib import Path
from unittest.mock import patch

from lux_frontier.v2.grading import load_envelope
from research.v31 import freeze
from research.v31.optics import ROOT, simulated


def main():
    selection = json.loads(
        Path(__file__).with_name("generation-selection.json").read_bytes()
    )
    late = set(selection["amended_train_proposals_completed_after_roster_write"])
    original = freeze.proposals

    def at_freeze(stage, root):
        rows = original(stage, root)
        if stage == "train" and root == ROOT / "amended":
            return [row for row in rows if row["index"] not in late]
        return rows

    with patch.object(freeze, "proposals", at_freeze):
        freeze.select("amended")
    roster = load_envelope(ROOT / "roster.json", "roster")
    scoring = load_envelope(ROOT / "scoring.json", "scoring")
    task = roster["confirmation"][0]["task"]
    task_id = task["task_id"]
    expected = scoring["outcomes"][task_id]
    action = min(map(int, expected["passes"]))
    stream, rows = simulated(
        task, "v31-independent-scoring", freeze.SCORE_DRAWS, ids=[action]
    )
    if (
        stream != expected["stream"]
        or [r["passed"] for r in rows[action]] != expected["passes"][str(action)]
    ):
        raise ValueError(
            f"physics replay differs from sealed draws for {task_id}, candidate {action}"
        )
    print(
        f"Exact independent scoring stream reproduced for {task_id}, candidate {action}."
    )


if __name__ == "__main__":
    main()
