"""Benchmark driver. Resumable: completed (instance, config) pairs are skipped.

Phases
  smoke     2 tuning queries, provisional ANN settings          -> runs_smoke.csv
  tuning    tuning queries x (exact + ANN parameter grid)       -> runs_tuning.csv
  main      all queries x frozen P1/P2/P3                        -> runs_main.csv
  defaults  TEST queries x PostgreSQL default baselines D0/D1   -> runs_defaults.csv

A pilot is simply `--phase main --max-queries 10`: it prints a runtime projection, and the full
run later resumes from it.

Usage: python scripts/run_benchmark.py --phase main [--max-queries N] [--reps R]
"""
import _bootstrap  # noqa: F401

import argparse
import time

import numpy as np

from src.benchmark import configurations as C
from src.benchmark.query_runner import ResultWriter, run_instance
from src.benchmark.workload import load_instances, load_test
from src.common import load_config
from src.database.connection import connect


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["smoke", "tuning", "main", "defaults"])
    ap.add_argument("--max-queries", type=int, default=None)
    ap.add_argument("--reps", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config()
    k = cfg["workload"]["k"]
    inst = load_instances()
    test_vectors = load_test(cfg)

    if args.phase == "smoke":
        qids = sorted(inst.loc[inst.tuning, "query_id"].unique())[:2]
        inst = inst[inst.query_id.isin(qids)]
        strategies = [C.exact(), C.hnsw(100, 20000), C.ivfflat(50, 500)]
        reps = args.reps or 3
    elif args.phase == "tuning":
        inst = inst[inst.tuning]
        strategies = [C.exact()] + C.tuning_grid(cfg)
        reps = args.reps or cfg["tuning"]["repetitions"]
    elif args.phase == "main":
        strategies = list(C.frozen_strategies().values())
        reps = args.reps or cfg["benchmark"]["repetitions"]
    else:
        inst = inst[inst.split == "test"]
        strategies = [C.default_plain(), C.default_iterative()]
        reps = args.reps or cfg["benchmark"]["repetitions"]

    if args.max_queries:
        rng = np.random.default_rng(cfg["seed"] + 1)
        all_q = np.sort(inst.query_id.unique())
        keep = rng.choice(all_q, size=min(args.max_queries, len(all_q)), replace=False)
        inst = inst[inst.query_id.isin(keep)]

    # Deterministic shuffled instance order: avoids running all of one selectivity back-to-back,
    # which would confound selectivity with drift in machine state.
    order = np.random.default_rng(cfg["seed"] + 2).permutation(len(inst))
    inst = inst.iloc[order].reset_index(drop=True)

    writer = ResultWriter(args.phase)
    print(f"phase={args.phase} instances={len(inst)} strategies={[s.config_id for s in strategies]} "
          f"reps={reps} already_done={len(writer.done)}", flush=True)
    t_start, n_new, n_done_inst = time.time(), 0, 0
    try:
        with connect(autocommit=True) as conn:
            for i, row in enumerate(inst.to_dict("records")):
                q = test_vectors[row["query_id"]]
                added = run_instance(conn, writer, row, q, strategies, reps, k, order_index=i)
                if added:
                    n_new += 1
                n_done_inst += 1
                if n_new and (n_new % 25 == 0 or i == len(inst) - 1):
                    el = time.time() - t_start
                    rem = (len(inst) - n_done_inst) * el / n_new
                    print(f"  {n_done_inst}/{len(inst)}  elapsed {el / 60:.1f} min  "
                          f"projected remaining {rem / 60:.1f} min", flush=True)
    finally:
        writer.close()
    print(f"done: {n_new} instances measured in {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
