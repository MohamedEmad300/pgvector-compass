"""Policy summaries with query-group bootstrap confidence intervals.

Definitions
  query latency    median of the 5 timed repetitions of the chosen strategy (benchmark measurement)
  overhead         feature extraction + model inference (0 for fixed policies and the planner)
  end-to-end       query latency + overhead
  success          chosen run used the expected plan and recall@10 >= target
  regret           end-to-end latency - oracle query latency  (oracle pays no overhead: idealised)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

STRATS = ["P1_exact", "P2_hnsw", "P3_ivfflat"]


def bootstrap_ci(values: np.ndarray, groups: np.ndarray, stat=np.mean, n_boot: int = 2000, seed: int = 0):
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    by_group = {g: values[groups == g] for g in uniq}
    stats = []
    for _ in range(n_boot):
        sample = rng.choice(uniq, size=len(uniq), replace=True)
        stats.append(stat(np.concatenate([by_group[g] for g in sample])))
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return [float(lo), float(hi)]


def summarize(name: str, df: pd.DataFrame, query_lat, success, overhead, oracle_lat,
              choices=None, labels=None, seed: int = 0, note: str = "") -> dict:
    query_lat = np.asarray(query_lat, float)
    overhead = np.broadcast_to(np.asarray(overhead, float), query_lat.shape)
    e2e = query_lat + overhead
    success = np.asarray(success, bool)
    groups = df.query_id.to_numpy()
    regret = e2e - np.asarray(oracle_lat, float)
    out = {
        "method": name, "note": note, "n_instances": int(len(df)), "n_query_groups": int(len(np.unique(groups))),
        "success_rate": float(success.mean()),
        "success_rate_ci95": bootstrap_ci(success.astype(float), groups, seed=seed),
        "e2e_mean_ms": float(e2e.mean()), "e2e_mean_ms_ci95": bootstrap_ci(e2e, groups, seed=seed),
        "e2e_median_ms": float(np.median(e2e)), "e2e_p95_ms": float(np.percentile(e2e, 95)),
        "query_mean_ms": float(query_lat.mean()), "query_median_ms": float(np.median(query_lat)),
        "overhead_mean_ms": float(overhead.mean()), "overhead_p95_ms": float(np.percentile(overhead, 95)),
        "regret_mean_ms": float(regret.mean()), "regret_median_ms": float(np.median(regret)),
        "regret_p95_ms": float(np.percentile(regret, 95)),
    }
    if choices is not None:
        ch = pd.Series(list(choices))
        out["selection_frequency"] = {k: float(v) for k, v in ch.value_counts(normalize=True).items()}
    if labels is not None and choices is not None:
        lab = np.asarray(labels)
        ch = np.asarray(list(choices))
        out["accuracy"] = float((lab == ch).mean())
        cm = pd.crosstab(pd.Series(lab, name="label"), pd.Series(ch, name="predicted"))
        out["confusion_matrix"] = {r: {c: int(cm.loc[r, c]) for c in cm.columns} for r in cm.index}
    return out


def by_group_table(df: pd.DataFrame, method: str, query_lat, success, overhead) -> pd.DataFrame:
    t = df[["instance_id", "query_id", "family", "target_sel"]].copy()
    t["method"] = method
    t["query_lat_ms"] = np.asarray(query_lat, float)
    t["e2e_ms"] = t.query_lat_ms + np.broadcast_to(np.asarray(overhead, float), t.query_lat_ms.shape)
    t["success"] = np.asarray(success, bool)
    return t
