"""Decision Tree training with GroupKFold (grouped by query id) on the TRAINING partition only.

Model selection objective is not accuracy: it is the mean *penalised latency* of the policy on the
validation fold, where a choice that misses the recall target is charged its own latency plus the
latency of an exact re-execution (the cost of noticing and falling back). Accuracy is reported
as a diagnostic.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.tree import DecisionTreeClassifier

STRATS = ["P1_exact", "P2_hnsw", "P3_ivfflat"]


def outcome_arrays(df: pd.DataFrame):
    lat = df[[f"median_ms__{s}" for s in STRATS]].to_numpy(float)
    ok = df[[f"ok__{s}" for s in STRATS]].to_numpy(bool)
    return lat, ok


def policy_outcomes(df: pd.DataFrame, choices) -> pd.DataFrame:
    """Per-instance query latency / success / penalised cost for chosen strategies."""
    lat, ok = outcome_arrays(df)
    idx = np.array([STRATS.index(c) for c in choices])
    rows = np.arange(len(df))
    q_lat = lat[rows, idx]
    success = ok[rows, idx]
    return pd.DataFrame({"query_lat_ms": q_lat, "success": success,
                         "penalised_ms": q_lat + np.where(success, 0.0, lat[:, 0])}, index=df.index)


def param_grid(cfg: dict) -> list[dict]:
    g = cfg["selector"]["grid"]
    return [dict(max_depth=d, min_samples_leaf=m, class_weight=w)
            for d, m, w in itertools.product(g["max_depth"], g["min_samples_leaf"], g["class_weight"])]


def make_tree(params: dict, seed: int) -> DecisionTreeClassifier:
    return DecisionTreeClassifier(random_state=seed, **params)


def cross_validate(train: pd.DataFrame, features: list[str], cfg: dict) -> pd.DataFrame:
    seed, n_folds = cfg["seed"], cfg["selector"]["cv_folds"]
    X, y, groups = train[features].to_numpy(float), train["label"].to_numpy(), train["query_id"].to_numpy()
    rows = []
    for params in param_grid(cfg):
        for fold, (tr, va) in enumerate(GroupKFold(n_splits=n_folds).split(X, y, groups)):
            clf = make_tree(params, seed).fit(X[tr], y[tr])
            pred = clf.predict(X[va])
            out = policy_outcomes(train.iloc[va], pred)
            rows.append({**{k: str(v) for k, v in params.items()}, "fold": fold,
                         "accuracy": float((pred == y[va]).mean()),
                         "success_rate": float(out.success.mean()),
                         "mean_query_ms": float(out.query_lat_ms.mean()),
                         "mean_penalised_ms": float(out.penalised_ms.mean()),
                         "n_val": len(va)})
    return pd.DataFrame(rows)


def select_params(cv: pd.DataFrame) -> dict:
    keys = ["max_depth", "min_samples_leaf", "class_weight"]
    agg = cv.groupby(keys).mean_penalised_ms.mean().reset_index()
    agg["depth_num"] = agg.max_depth.astype(int)
    best = agg.sort_values(["mean_penalised_ms", "depth_num"]).iloc[0]
    cw = None if best.class_weight in ("None", "nan") else best.class_weight
    return {"max_depth": int(best.max_depth), "min_samples_leaf": int(best.min_samples_leaf), "class_weight": cw}


def fit(train: pd.DataFrame, features: list[str], params: dict, seed: int) -> DecisionTreeClassifier:
    return make_tree(params, seed).fit(train[features].to_numpy(float), train["label"].to_numpy())
