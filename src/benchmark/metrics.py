"""Recall and latency metrics.

SIFT1M contains duplicate vectors, so distance ties at the k-th position are real (review fix #8).
`recall_tie_aware` counts an approximate result as a hit when its true distance is within the
exact k-th distance, so a correct answer is not penalised for picking a different tied row.
Set-based recall is kept as a secondary metric.
"""
from __future__ import annotations

import numpy as np

REL_EPS = 1e-5
ABS_EPS = 1e-4


def recall_tie_aware(approx_dists, exact_dists, k: int = 10) -> float:
    """Fraction of the k slots filled with rows at least as close as the exact k-th neighbour.

    If fewer than k rows match the filter, the denominator is the number of exact results
    (instances flagged `short_truth`); returns nan when there is no exact result at all.
    """
    exact = np.asarray(exact_dists, dtype=np.float64)[:k]
    if len(exact) == 0:
        return float("nan")
    thr = exact[-1] * (1 + REL_EPS) + ABS_EPS
    approx = np.asarray(approx_dists, dtype=np.float64)[:k]
    hits = int((approx <= thr).sum())
    return min(hits, len(exact)) / len(exact)


def recall_set(approx_ids, exact_ids, k: int = 10) -> float:
    exact = list(exact_ids)[:k]
    if not exact:
        return float("nan")
    return len(set(list(approx_ids)[:k]) & set(exact)) / len(exact)


def summarize_latencies(ms) -> dict:
    a = np.asarray(ms, dtype=np.float64)
    q1, med, q3, p95 = np.percentile(a, [25, 50, 75, 95])
    return {"median_ms": med, "mean_ms": a.mean(), "p95_ms": p95, "iqr_ms": q3 - q1,
            "min_ms": a.min(), "max_ms": a.max(), "n": len(a)}
