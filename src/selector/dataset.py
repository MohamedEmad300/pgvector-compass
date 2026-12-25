"""Per-instance table: features + measured latency/recall per strategy + label."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.benchmark.results import load_runs, with_recall
from src.benchmark.workload import FilterSpec, load_attributes, load_instances, load_test
from src.common import DATA_PROC, load_config
from src.features.store import FeatureStore

STRATS = ["P1_exact", "P2_hnsw", "P3_ivfflat"]


def make_label(lat: dict, ok: dict, tol: float, pref: list[str]) -> tuple[str, list[str]]:
    """Fastest strategy meeting the recall target; ties within `tol` broken by `pref` order.
    Exact is the fallback when no strategy is eligible."""
    elig = [s for s in pref if ok.get(s, False)]
    if not elig:
        return "P1_exact", []
    best = min(lat[s] for s in elig)
    tied = [s for s in elig if lat[s] <= best * (1 + tol)]
    return next(s for s in pref if s in tied), elig


def feature_store(cfg: dict | None = None) -> FeatureStore:
    cfg = cfg or load_config()
    return FeatureStore(load_attributes(), cfg["clustering"]["neighbourhood_cells"])


def compute_features(inst: pd.DataFrame, store: FeatureStore, test_vectors: np.ndarray,
                     timing_reps: int = 20) -> pd.DataFrame:
    rows = []
    for r in inst.to_dict("records"):
        spec, q = FilterSpec.from_row(r), test_vectors[r["query_id"]]
        times = []
        for _ in range(timing_reps):
            f = store.extract(q, spec)
            times.append(f.extract_ms)
        d = f.as_dict()
        d["feature_ms"] = float(np.median(times))
        d["instance_id"] = r["instance_id"]
        rows.append(d)
    return pd.DataFrame(rows)


def build_feature_dataset(cfg: dict | None = None, tie_tolerance: float | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    target = cfg["workload"]["recall_target"]
    tol = cfg["labels"]["tie_tolerance"] if tie_tolerance is None else tie_tolerance
    pref = cfg["labels"]["tie_preference"]

    runs = with_recall(load_runs("main"))
    runs["ok"] = runs.valid & (runs.recall >= target)
    piv = runs.pivot_table(index="instance_id", columns="strategy",
                           values=["median_ms", "recall", "ok", "valid"], aggfunc="first")
    piv.columns = [f"{a}__{b}" for a, b in piv.columns]
    piv = piv.reset_index()
    complete = piv[[f"median_ms__{s}" for s in STRATS]].notna().all(axis=1)
    piv = piv[complete]

    inst = load_instances()
    df = inst.merge(piv, on="instance_id", how="inner")
    feats = compute_features(df, feature_store(cfg), load_test(cfg))
    df = df.merge(feats.drop(columns=["family"]), on="instance_id")

    labels, eligible = [], []
    for r in df.to_dict("records"):
        lat = {s: r[f"median_ms__{s}"] for s in STRATS}
        ok = {s: bool(r[f"ok__{s}"]) for s in STRATS}
        lab, el = make_label(lat, ok, tol, pref)
        labels.append(lab)
        eligible.append("|".join(el))
    df["label"] = labels
    df["eligible"] = eligible
    df["est_sel_abs_err"] = (df.est_sel - df.actual_sel).abs()
    df["planner_est_sel"] = df.instance_id.map(
        runs.drop_duplicates("instance_id").set_index("instance_id").planner_est_rows) / 1_000_000
    df.drop(columns=["clusters"]).to_parquet(DATA_PROC / "feature_dataset.parquet", index=False)
    return df


def load_feature_dataset() -> pd.DataFrame:
    return pd.read_parquet(DATA_PROC / "feature_dataset.parquet")
