"""Load raw run files and attach ground truth + recall.

Ground truth for an instance is the P1 exact result from the same phase; the `defaults` phase
uses the P1 result from `main` (same instance, same frozen data).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.benchmark.metrics import recall_set, recall_tie_aware
from src.common import RESULTS_RAW


def _parse_list(s, typ):
    if not isinstance(s, str) or not s.strip():
        return []
    return [typ(x) for x in s.split()]


def load_runs(phase: str) -> pd.DataFrame:
    path = RESULTS_RAW / f"runs_{phase}.csv"
    df = pd.read_csv(path, dtype={"ids": str, "dists": str, "lat_ms": str, "index_names": str})
    df["valid"] = df["valid"].astype(str).str.lower().eq("true")
    df["consistent"] = df["consistent"].astype(str).str.lower().eq("true")
    df["id_list"] = df["ids"].map(lambda s: _parse_list(s, int))
    df["dist_list"] = df["dists"].map(lambda s: _parse_list(s, float))
    df["latencies"] = df["lat_ms"].map(lambda s: [float(x) for x in str(s).split(";")])
    return df


def with_recall(df: pd.DataFrame, truth: pd.DataFrame | None = None, k: int = 10) -> pd.DataFrame:
    truth = df if truth is None else truth
    gt = truth[truth.strategy == "P1_exact"].drop_duplicates("instance_id").set_index("instance_id")
    out = df.copy()
    rt, rs, short = [], [], []
    for row in out.itertuples(index=False):
        if row.instance_id not in gt.index:
            rt.append(np.nan); rs.append(np.nan); short.append(np.nan)
            continue
        g = gt.loc[row.instance_id]
        rt.append(recall_tie_aware(row.dist_list, g.dist_list, k))
        rs.append(recall_set(row.id_list, g.id_list, k))
        short.append(len(g.id_list) < k)
    out["recall"] = rt
    out["recall_set"] = rs
    out["short_truth"] = short
    return out
