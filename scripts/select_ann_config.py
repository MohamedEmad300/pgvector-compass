"""Freeze ANN parameters from the tuning phase (training queries only).

Rule (predeclared, see config/benchmark.yaml -> tuning):
  1. For each config: success = fraction of tuning instances with valid plan and recall@10 >= target.
  2. Eligible = configs with success >= best_success - success_slack.
  3. Choose the eligible config with the lowest median of per-instance median latency.
If even the best config fails the recall target on some instances, that is reported, not hidden.

Usage: python scripts/select_ann_config.py
"""
import _bootstrap  # noqa: F401

import re

import pandas as pd

from src.benchmark.results import load_runs, with_recall
from src.common import RESULTS_META, RESULTS_PROC, load_config, now_iso, write_json


def parse_params(config_id: str) -> dict:
    m = re.search(r"\[(.*)\]", config_id)
    out = {}
    for kv in (m.group(1).split(",") if m else []):
        key, val = kv.split("=")
        out[key] = float(val) if "." in val else int(val)
    return out


def main():
    cfg = load_config()
    target, slack = cfg["workload"]["recall_target"], cfg["tuning"]["success_slack"]
    runs = with_recall(load_runs("tuning"))
    runs["ok"] = runs.valid & (runs.recall >= target)
    summary = (runs.groupby(["strategy", "config_id"])
               .agg(success=("ok", "mean"), median_latency_ms=("median_ms", "median"),
                    mean_latency_ms=("median_ms", "mean"), mean_recall=("recall", "mean"),
                    invalid_plans=("valid", lambda v: int((~v).sum())), n=("ok", "size"))
               .reset_index())
    by_sel = (runs.groupby(["config_id", "family", "target_sel"]).ok.mean().unstack("target_sel"))
    summary.to_csv(RESULTS_PROC / "tuning_summary.csv", index=False)
    by_sel.to_csv(RESULTS_PROC / "tuning_success_by_selectivity.csv")

    frozen = {"rule": __doc__.split("Rule")[1].split("Usage")[0].strip(), "created": now_iso(),
              "recall_target": target, "success_slack": slack}
    for strat in ("P2_hnsw", "P3_ivfflat"):
        s = summary[summary.strategy == strat]
        best = s.success.max()
        elig = s[s.success >= best - slack].sort_values("median_latency_ms")
        choice = elig.iloc[0]
        params = parse_params(choice.config_id)
        if strat == "P2_hnsw":
            params.setdefault("scan_mem_multiplier", cfg["tuning"]["hnsw_grid"].get("scan_mem_multiplier", 2))
        frozen[strat] = {"config_id": choice.config_id, "params": params,
                         "tuning_success": float(choice.success),
                         "tuning_median_latency_ms": float(choice.median_latency_ms),
                         "best_success_any_config": float(best),
                         "eligible_configs": elig.config_id.tolist()}
    write_json(RESULTS_META / "ann_config.json", frozen)
    pd.set_option("display.width", 200)
    print(summary.sort_values(["strategy", "median_latency_ms"]).to_string(index=False))
    print("\nFROZEN:", {k: frozen[k]["config_id"] for k in ("P2_hnsw", "P3_ivfflat")})


if __name__ == "__main__":
    main()
