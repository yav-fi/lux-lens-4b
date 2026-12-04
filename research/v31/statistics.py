"""Paired, lineage-level inference for the preregistered V3.1 endpoint."""

from collections import defaultdict
from statistics import mean

import numpy as np

SEED = 311203
SIGN_DRAWS = 199_999
BOOTSTRAPS = 10_000


def sign_flip(differences, *, seed=SEED, draws=SIGN_DRAWS):
    values = np.asarray(differences, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("expected one finite difference per lineage")
    observed = abs(values.sum())
    exact = len(values) <= 16
    count = 2 ** len(values) if exact else draws
    rng = np.random.default_rng(seed)
    tail = 0
    for start in range(0, count, 4096):
        stop = min(start + 4096, count)
        if exact:
            codes = np.arange(start, stop, dtype=np.uint32)
            bits = (codes[:, None] >> np.arange(len(values), dtype=np.uint32)) & 1
            signs = bits.astype(np.int8) * 2 - 1
        else:
            signs = (
                rng.integers(0, 2, (stop - start, len(values)), dtype=np.int8) * 2 - 1
            )
        tail += np.count_nonzero(np.abs(signs @ values) >= observed - 1e-12)
    return float(tail / count if exact else (tail + 1) / (count + 1))


def interval(lineages, *, seed=SEED):
    rng = np.random.default_rng(seed)
    blocks = defaultdict(list)
    for row in lineages.values():
        blocks[row["stratum"]].append(row["pp"])
    totals = np.zeros(BOOTSTRAPS)
    for block in blocks.values():
        totals += rng.choice(block, size=(BOOTSTRAPS, len(block)), replace=True).sum(1)
    return np.quantile(totals / len(lineages), (0.025, 0.975)).tolist()


def lineages_from(rows, left, right, metric, *, subset=None, lineage_key="lineage"):
    arms = defaultdict(lambda: defaultdict(list))
    strata = {}
    for row in rows:
        if subset is None or subset(row):
            key = row[lineage_key], row["task"]
            if row[metric] is not None:
                arms[key][row["arm"]].append(row[metric])
            strata[key[0]] = row["stratum"] if lineage_key == "lineage" else "all"
    grouped = defaultdict(list)
    for (lineage, _), values in arms.items():
        if left in values and right in values:
            if len(values[left]) != 2 or len(values[right]) != 2:
                raise ValueError("paired evaluation requires two complete orders")
            grouped[lineage].append(100 * (mean(values[left]) - mean(values[right])))
    return {
        k: {"pp": mean(v), "stratum": strata[k], "briefs": len(v)}
        for k, v in sorted(grouped.items())
    }


def effect(
    rows, left, right, metric, *, subset=None, test=False, lineage_key="lineage"
):
    lineages = lineages_from(
        rows, left, right, metric, subset=subset, lineage_key=lineage_key
    )
    values = [r["pp"] for r in lineages.values()]
    result = {"pp": mean(values) if values else None, "lineages": lineages}
    if test and values:
        result.update(p=sign_flip(values), ci95_pp=interval(lineages))
    return result


def confirmation(rows):
    comparison = effect(rows, "yield", "nominal", "yield", test=True)
    follows = comparison["pp"] > 0 and comparison["p"] <= 0.05
    base = effect(rows, "yield", "untouched", "yield", test=follows)
    strata = sorted({r["stratum"] for r in rows})
    leave = {
        name: effect(
            rows,
            "yield",
            "nominal",
            "yield",
            subset=lambda r, label=name: r["representative"] or r["stratum"] != label,
        )
        for name in strata
    }
    return {
        "primary": comparison,
        "base": base,
        "base_test_eligible": follows,
        "representative": effect(
            rows, "yield", "nominal", "yield", subset=lambda r: r["representative"]
        ),
        "mechanisms": {
            name: effect(
                rows,
                "yield",
                "nominal",
                "yield",
                subset=lambda r, label=name: (
                    not r["representative"] and r["stratum"] == label
                ),
            )
            for name in strata
        },
        "leave_one_challenge_stratum_out": leave,
        "layout_sensitivity": effect(
            rows, "yield", "nominal", "yield", lineage_key="coarse", test=True
        ),
        "forced_conditional": effect(rows, "yield", "nominal", "forced_conditional"),
    }
