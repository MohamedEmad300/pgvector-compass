"""Deterministic workload generation: query selection, train/test split and filter families.

Filter families
  random          r < s                      (independent of vector location)
  correlated      cluster_id IN (clusters nearest the query, accumulated to ~s*N rows)
  anticorrelated  cluster_id IN (clusters farthest from the query, accumulated to ~s*N rows)

Correlated families cannot hit the target exactly (cluster granularity), so the actual
matching-row count and selectivity are recorded for every instance.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import h5py
import numpy as np
import pandas as pd

from src.common import DATA_PROC, DATA_RAW, load_config

FAMILIES = ("random", "correlated", "anticorrelated")


# ---------------------------------------------------------------- dataset access
def dataset_path(cfg: dict | None = None):
    cfg = cfg or load_config()
    return DATA_RAW / cfg["dataset"]["file"]


def load_train(cfg: dict | None = None) -> np.ndarray:
    with h5py.File(dataset_path(cfg), "r") as f:
        return np.asarray(f["train"], dtype=np.float32)


def load_test(cfg: dict | None = None) -> np.ndarray:
    with h5py.File(dataset_path(cfg), "r") as f:
        return np.asarray(f["test"], dtype=np.float32)


def load_attributes() -> dict:
    z = np.load(DATA_PROC / "attributes.npz")
    return {k: z[k] for k in z.files}


# ---------------------------------------------------------------- filters
@dataclass
class FilterSpec:
    family: str
    target_sel: float
    r_lt: float | None = None
    clusters: list[int] = field(default_factory=list)

    def sql(self) -> tuple[str, object]:
        """WHERE fragment (named placeholder %(f)s) and its parameter value."""
        if self.family == "random":
            return "r < %(f)s::real", float(self.r_lt)
        return "cluster_id = ANY(%(f)s::smallint[])", list(map(int, self.clusters))

    def mask(self, r: np.ndarray, cluster_id: np.ndarray) -> np.ndarray:
        """Row mask with exactly the SQL semantics (float32 comparison, like `real`)."""
        if self.family == "random":
            return r < np.float32(self.r_lt)
        return np.isin(cluster_id, np.asarray(self.clusters, dtype=cluster_id.dtype))

    def to_dict(self) -> dict:
        return {"family": self.family, "target_sel": self.target_sel, "r_lt": self.r_lt,
                "clusters": list(map(int, self.clusters))}

    @classmethod
    def from_row(cls, row) -> "FilterSpec":
        clusters = row["clusters"]
        clusters = [] if clusters is None else [int(c) for c in clusters]
        r_lt = row["r_lt"]
        r_lt = None if r_lt is None or (isinstance(r_lt, float) and np.isnan(r_lt)) else float(r_lt)
        return cls(row["family"], float(row["target_sel"]), r_lt, clusters)


def select_clusters(q: np.ndarray, centroids: np.ndarray, sizes: np.ndarray,
                    target_count: float, nearest: bool, tol: float = 0.10) -> np.ndarray:
    """Deterministic greedy fill: walk clusters nearest-first (or farthest-first) and take each
    cluster that keeps the row count <= target*(1+tol); stop once count >= target.

    Taking whole clusters in strict order overshoots badly at 0.1% (cluster sizes 300-3600 vs a
    1000-row target); skipping oversized clusters keeps the filter near/far from the query while
    staying within ~tol of the target. Falls back to the single closest-in-size cluster among
    the first 10 if nothing fits."""
    d = ((centroids - q[None, :]) ** 2).sum(axis=1)
    order = np.argsort(d, kind="stable")
    if not nearest:
        order = order[::-1]
    hi = target_count * (1 + tol)
    # Locality window: never look further than ~2x the clusters a strict in-order fill would need,
    # so filling a small remainder cannot pull in clusters from the other side of the space.
    strict = int(np.searchsorted(np.cumsum(sizes[order]), target_count)) + 1
    chosen, cum = [], 0
    for c in order[: 2 * strict + 10]:
        if cum + sizes[c] <= hi:
            chosen.append(int(c))
            cum += int(sizes[c])
            if cum >= target_count:
                break
    if not chosen:
        head = order[:10]
        chosen = [int(head[np.argmin(np.abs(sizes[head] - target_count))])]
    return np.sort(np.asarray(chosen))


def make_filter(q: np.ndarray, family: str, s: float, attrs: dict) -> FilterSpec:
    if family == "random":
        return FilterSpec("random", s, r_lt=float(s))
    n = len(attrs["cluster_id"])
    clusters = select_clusters(q, attrs["filter_centroids"], attrs["cluster_sizes"], s * n,
                               nearest=(family == "correlated"))
    return FilterSpec(family, s, clusters=clusters.tolist())


# ---------------------------------------------------------------- queries and split
def select_queries(cfg: dict, n_test_vectors: int) -> pd.DataFrame:
    rng = np.random.default_rng(cfg["seed"])
    qids = np.sort(rng.choice(n_test_vectors, size=cfg["queries"]["n_queries"], replace=False))
    perm = rng.permutation(len(qids))
    n_train = int(round(cfg["queries"]["train_fraction"] * len(qids)))
    split = np.empty(len(qids), dtype=object)
    split[perm[:n_train]] = "train"
    split[perm[n_train:]] = "test"
    df = pd.DataFrame({"query_id": qids, "split": split})
    train_ids = df.loc[df.split == "train", "query_id"].to_numpy()
    tuning = set(rng.choice(train_ids, size=cfg["queries"]["tuning_queries"], replace=False).tolist())
    df["tuning"] = df.query_id.isin(tuning)
    return df


def build_instances(cfg: dict, queries: pd.DataFrame, test_vectors: np.ndarray, attrs: dict) -> pd.DataFrame:
    rows = []
    r, cid = attrs["r"], attrs["cluster_id"]
    n = len(r)
    for qrow in queries.itertuples(index=False):
        q = test_vectors[qrow.query_id]
        for fam in cfg["workload"]["families"]:
            for s in cfg["workload"]["selectivities"]:
                spec = make_filter(q, fam, s, attrs)
                count = int(spec.mask(r, cid).sum())
                rows.append({
                    "instance_id": f"q{qrow.query_id:05d}_{fam[:4]}_{s:g}",
                    "query_id": int(qrow.query_id), "split": qrow.split, "tuning": bool(qrow.tuning),
                    "family": fam, "target_sel": s, "r_lt": spec.r_lt, "clusters": spec.clusters,
                    "n_clusters": len(spec.clusters), "actual_count": count, "actual_sel": count / n,
                })
    return pd.DataFrame(rows)


def load_instances() -> pd.DataFrame:
    return pd.read_parquet(DATA_PROC / "instances.parquet")
