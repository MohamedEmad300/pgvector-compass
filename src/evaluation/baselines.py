"""Heuristic baselines, tuned on TRAINING instances only with the same penalised-latency objective
used for Decision Tree model selection."""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from src.selector.train import STRATS, policy_outcomes

ANN = ["P2_hnsw", "P3_ivfflat"]


def _thresholds(x: pd.Series, n: int = 40) -> np.ndarray:
    return np.unique(np.quantile(x.to_numpy(float), np.linspace(0, 1, n)))


class SelectivityThreshold:
    """exact if log_est_sel <= t, else a fixed ANN strategy."""
    name = "selectivity_threshold"

    def fit(self, train: pd.DataFrame):
        best = None
        for t, ann in itertools.product(np.r_[-np.inf, _thresholds(train.log_est_sel)], ANN):
            self.t, self.ann = t, ann
            cost = policy_outcomes(train, self.predict(train)).penalised_ms.mean()
            if best is None or cost < best[0]:
                best = (cost, t, ann)
        _, self.t, self.ann = best
        return self

    def predict(self, df: pd.DataFrame) -> list[str]:
        return np.where(df.log_est_sel.to_numpy() <= self.t, "P1_exact", self.ann).tolist()

    def params(self) -> dict:
        return {"log_est_sel_threshold": float(self.t), "ann_strategy": self.ann}


class SelectivityCorrelation:
    """exact if log_est_sel <= t1; otherwise a_hi if log2_corr_ratio > t2 else a_lo."""
    name = "selectivity_correlation_heuristic"

    def fit(self, train: pd.DataFrame):
        best = None
        t1s = np.r_[-np.inf, _thresholds(train.log_est_sel, 25)]
        t2s = _thresholds(train.log2_corr_ratio, 15)
        for t1, t2, a_hi, a_lo in itertools.product(t1s, t2s, STRATS, STRATS):
            self.t1, self.t2, self.a_hi, self.a_lo = t1, t2, a_hi, a_lo
            cost = policy_outcomes(train, self.predict(train)).penalised_ms.mean()
            if best is None or cost < best[0]:
                best = (cost, t1, t2, a_hi, a_lo)
        _, self.t1, self.t2, self.a_hi, self.a_lo = best
        return self

    def predict(self, df: pd.DataFrame) -> list[str]:
        sel = df.log_est_sel.to_numpy()
        ratio = df.log2_corr_ratio.to_numpy()
        out = np.where(ratio > self.t2, self.a_hi, self.a_lo)
        return np.where(sel <= self.t1, "P1_exact", out).tolist()

    def params(self) -> dict:
        return {"log_est_sel_threshold": float(self.t1), "log2_corr_ratio_threshold": float(self.t2),
                "above_ratio": self.a_hi, "below_ratio": self.a_lo}


def oracle_choices(df: pd.DataFrame) -> list[str]:
    """Fastest strategy that meets the recall target (exact if none); no tie tolerance."""
    lat = df[[f"median_ms__{s}" for s in STRATS]].to_numpy(float)
    ok = df[[f"ok__{s}" for s in STRATS]].to_numpy(bool)
    masked = np.where(ok, lat, np.inf)
    idx = np.where(np.isfinite(masked).any(1), masked.argmin(1), 0)
    return [STRATS[i] for i in idx]
