"""Selector features computed from precomputed in-memory statistics (review fixes #1 and #4).

Neighbourhood definition (independent of any filter):
  the query's `neighbourhood_cells` nearest centroids of an INDEPENDENT k-means partition
  (256 cells, different seed) — not the 1000-cluster partition used to build the
  correlated / anti-correlated filters, so the local rate is not tautological.

Statistics (built once, like a fine-grained pg_statistic):
  cluster_sizes[c]          rows per filter cluster
  cell_cluster[cell, c]     rows of filter cluster c inside neighbourhood cell `cell`
  r_hist / cell_r_hist      cumulative histograms of r (1000 equal-width bins), global and per cell

Features
  est_sel          global filter rate estimated from the statistics
  local_rate       filter rate inside the query's neighbourhood cells
  corr_ratio       local_rate / est_sel
Feature extraction never touches the database, so it costs microseconds rather than a round trip.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from src.benchmark.workload import FilterSpec

R_BINS = 1000
RATE_FLOOR = 1e-6          # floor before taking logs (empty / zero-rate neighbourhoods)
RATIO_FLOOR = 1.0 / 1024


@dataclass
class Features:
    est_sel: float
    local_rate: float
    corr_ratio: float
    family: str
    extract_ms: float = float("nan")

    def vector(self, names: list[str]) -> list[float]:
        return [getattr(self, "_f_" + n)() for n in names]

    # derived, log-scaled feature columns
    def _f_log_est_sel(self):
        return float(np.log10(max(self.est_sel, RATE_FLOOR)))

    def _f_log_local_rate(self):
        return float(np.log10(max(self.local_rate, RATE_FLOOR)))

    def _f_log2_corr_ratio(self):
        return float(np.log2(max(self.corr_ratio, RATIO_FLOOR)))

    def _f_family_random(self):
        return float(self.family == "random")

    def _f_family_correlated(self):
        return float(self.family == "correlated")

    def as_dict(self) -> dict:
        return {"est_sel": self.est_sel, "local_rate": self.local_rate, "corr_ratio": self.corr_ratio,
                "log_est_sel": self._f_log_est_sel(), "log_local_rate": self._f_log_local_rate(),
                "log2_corr_ratio": self._f_log2_corr_ratio(), "family": self.family,
                "feature_ms": self.extract_ms}


class FeatureStore:
    def __init__(self, attrs: dict, neighbourhood_cells: int = 4):
        self.m = neighbourhood_cells
        self.cell_centroids = attrs["cell_centroids"].astype(np.float32)
        self.cell_c2 = (self.cell_centroids ** 2).sum(1)
        n_cells = len(self.cell_centroids)
        n_clusters = len(attrs["filter_centroids"])
        cid = attrs["cluster_id"].astype(np.int64)
        cell = attrs["cell_id"].astype(np.int64)
        r = attrs["r"]
        self.n = len(r)
        self.cluster_sizes = np.bincount(cid, minlength=n_clusters).astype(np.int64)
        self.cell_sizes = np.bincount(cell, minlength=n_cells).astype(np.int64)
        self.cell_cluster = np.zeros((n_cells, n_clusters), dtype=np.int32)
        np.add.at(self.cell_cluster, (cell, cid), 1)
        rb = np.minimum((r * R_BINS).astype(np.int64), R_BINS - 1)
        h = np.zeros((n_cells, R_BINS), dtype=np.int64)
        np.add.at(h, (cell, rb), 1)
        self.cell_r_cum = np.concatenate([np.zeros((n_cells, 1), np.int64), np.cumsum(h, 1)], 1)
        self.r_cum = self.cell_r_cum.sum(0)

    # -------------------------------------------------------------- helpers
    def neighbourhood(self, q: np.ndarray) -> np.ndarray:
        d = self.cell_c2 - 2.0 * (self.cell_centroids @ q)
        return np.argpartition(d, self.m)[: self.m]

    @staticmethod
    def _cum_at(cum: np.ndarray, s: float) -> np.ndarray:
        """Rows with r < s from cumulative histogram(s), linear interpolation inside a bin."""
        x = min(max(s, 0.0), 1.0) * R_BINS
        b = int(min(np.floor(x), R_BINS - 1))
        frac = x - b
        return cum[..., b] + frac * (cum[..., b + 1] - cum[..., b])

    # -------------------------------------------------------------- main entry
    def extract(self, q: np.ndarray, spec: FilterSpec) -> Features:
        t0 = time.perf_counter()
        cells = self.neighbourhood(np.asarray(q, dtype=np.float32))
        local_n = self.cell_sizes[cells].sum()
        if spec.family == "random":
            est = float(self._cum_at(self.r_cum, spec.r_lt)) / self.n
            local = float(self._cum_at(self.cell_r_cum[cells], spec.r_lt).sum()) / max(local_n, 1)
        else:
            cl = np.asarray(spec.clusters, dtype=np.int64)
            est = float(self.cluster_sizes[cl].sum()) / self.n
            local = float(self.cell_cluster[np.ix_(cells, cl)].sum()) / max(local_n, 1)
        ratio = local / est if est > 0 else 0.0
        ms = (time.perf_counter() - t0) * 1000.0
        return Features(est, local, ratio, spec.family, ms)
