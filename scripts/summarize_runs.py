"""Quick look at a phase: median latency, recall and plan validity per strategy x family x selectivity.

Usage: python scripts/summarize_runs.py --phase smoke
"""
import _bootstrap  # noqa: F401

import argparse

import pandas as pd

from src.benchmark.results import load_runs, with_recall
from src.common import RESULTS_PROC, load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="main")
    args = ap.parse_args()
    target = load_config()["workload"]["recall_target"]
    truth = load_runs("main") if args.phase == "defaults" else None
    r = with_recall(load_runs(args.phase), truth)
    r["ok"] = r.valid & (r.recall >= target)
    g = r.groupby(["config_id", "family", "target_sel"]).agg(
        med_ms=("median_ms", "median"), recall=("recall", "mean"), ok=("ok", "mean"),
        invalid=("valid", lambda v: int((~v).sum())), n=("ok", "size")).reset_index()
    g.to_csv(RESULTS_PROC / f"summary_{args.phase}.csv", index=False)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 500)
    for metric in ("med_ms", "ok"):
        print(f"\n=== {metric} ===")
        print(g.pivot_table(index=["config_id", "family"], columns="target_sel", values=metric).round(3).to_string())
    print("\ninvalid plans:", int(g.invalid.sum()), " inconsistent repetitions:", int((~r.consistent).sum()))
    if "path" in r and args.phase == "defaults":
        print(r.groupby(["config_id", "target_sel"]).path.value_counts().unstack(fill_value=0))


if __name__ == "__main__":
    main()
