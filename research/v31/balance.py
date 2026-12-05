"""Select the amended curriculum with exact coverage and exposure constraints."""

from collections import Counter
from math import ceil, floor

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

ROUTES = ("shape", "alignment", "focus", "disagreement", "reversal")
MODES = ("aperture", "shape", "focus", "geometry")


def mode_exposure(route, profile):
    audit = profile.get("ablation", {})
    optical = audit.get("optical_failures", 0)
    dominant = {
        family
        for family, counts in audit.get("rescues", {}).items()
        if counts["optical"] >= 4 and 2 * counts["optical"] >= optical
    }
    dominant.add(route)
    return {
        "aperture": "alignment" in dominant
        or audit.get("failures", {}).get("pupil_throughput", 0) > 0,
        "shape": "shape" in dominant,
        "focus": "focus" in dominant,
        "geometry": optical < 0.6 * audit.get("fragile_failures", 0),
    }


def choose(options, new_slots, total_slots, old_mixed, *, reward_floor=120):
    n = len(options)
    parents = sorted({r["parent"] for r in options})
    size = n + len(parents) + 1
    distance = size - 1
    rows = []

    def add(values, *, low=-np.inf, high=np.inf):
        rows.append((values, low, high))

    def metrics(key, route=None):
        return {
            i: r[key]
            for i, r in enumerate(options)
            if route is None or r["route"] == route
        }

    add(metrics("slots"), low=new_slots, high=new_slots)
    add(metrics("reward"), low=reward_floor)
    add(
        metrics("mixed"),
        low=ceil(0.35 * total_slots) - old_mixed,
        high=floor(0.55 * total_slots) - old_mixed,
    )
    for mode in MODES:
        add(
            {i: row["modes"][mode] for i, row in enumerate(options)},
            high=new_slots // 2,
        )
    add(metrics("crossing"), low=1)
    for route in ROUTES:
        members = {i: 1 for i, r in enumerate(options) if r["route"] == route}
        add(
            members,
            low=len(members)
            if route == "focus"
            else (24 if route == "reversal" else 8),
            high=64 if route == "reversal" else np.inf,
        )
        add(metrics("slots", route), high=floor(0.35 * new_slots))
        if route != "focus":
            add(metrics("reward", route), low=1)

    for i, parent in enumerate(parents, n):
        matching = {j: -1 for j, row in enumerate(options) if row["parent"] == parent}
        add(matching | {i: 1}, high=0)
    add(metrics("mixed") | {distance: -1}, high=0.42 * total_slots - old_mixed)
    add(
        {i: -v for i, v in metrics("mixed").items()} | {distance: -1},
        high=old_mixed - 0.42 * total_slots,
    )

    matrix = lil_matrix((len(rows), size))
    for i, (values, _, _) in enumerate(rows):
        for j, value in values.items():
            matrix[i, j] = value
    _, low, high = zip(*rows, strict=True)
    # Favor reward-bearing examples and broad parent coverage; the small
    # distance cost guides feasible selections toward 42% nominal signal.
    reward = np.array([r["reward"] for r in options])
    tie = 1e-5 * np.arange(n) / max(1, n)
    objective = np.r_[
        -reward + tie,
        np.full(len(parents), -0.8),
        0.08,
    ]
    bounds = Bounds(np.zeros(size), np.r_[np.ones(distance), total_slots])
    result = milp(
        objective,
        integrality=np.r_[np.ones(distance), 0],
        bounds=bounds,
        constraints=LinearConstraint(matrix.tocsr(), low, high),
        options={"time_limit": 20},
    )
    if result.x is None:
        raise ValueError(
            f"no curriculum satisfies the amended balance constraints: {result.message}"
        )
    solution = np.r_[np.rint(result.x[:distance]), result.x[distance]]
    exposure = matrix @ solution
    if np.any(exposure < np.asarray(low) - 1e-6) or np.any(
        exposure > np.asarray(high) + 1e-6
    ):
        raise ValueError("curriculum solver did not return a feasible selection")
    selected = [o for o, x in zip(options, solution[:n], strict=True) if x]
    return selected, {
        "physical_by_route": dict(Counter(r["route"] for r in selected)),
        "focus_parents": len({r["parent"] for r in selected if r["route"] == "focus"}),
        "training_parents": len({r["parent"] for r in selected}),
        "shared_mode_presentations": {
            mode: sum(r["modes"][mode] for r in selected) for mode in MODES
        },
        "solver_optimal": result.success,
    }
