"""Independent ground-truth check: NumPy brute force vs PostgreSQL P1 exact results.

For a deterministic sample of instances, recompute the filtered top-k in NumPy (float64) from the
raw HDF5 vectors and attributes, and check: filter row count, no duplicate/missing IDs, correct
ordering, and agreement of top-k distances (tie-aware). Writes ground_truth_validation.json.

Usage: python scripts/validate_ground_truth.py [--phase main] [--n 100]
"""
import _bootstrap  # noqa: F401

import argparse

import numpy as np

from src.benchmark.results import load_runs
from src.benchmark.workload import FilterSpec, load_attributes, load_instances, load_test, load_train
from src.common import RESULTS_META, load_config, now_iso, write_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="main")
    ap.add_argument("--n", type=int, default=100)
    args = ap.parse_args()
    cfg = load_config()
    k = cfg["workload"]["k"]

    runs = load_runs(args.phase)
    p1 = runs[runs.strategy == "P1_exact"].drop_duplicates("instance_id").set_index("instance_id")
    inst = load_instances().set_index("instance_id").loc[p1.index]
    rng = np.random.default_rng(cfg["seed"] + 3)
    sample = rng.choice(inst.index.to_numpy(), size=min(args.n, len(inst)), replace=False)

    base = load_train(cfg).astype(np.float64)
    test = load_test(cfg).astype(np.float64)
    attrs = load_attributes()
    checks = []
    for iid in sample:
        row = inst.loc[iid]
        spec = FilterSpec.from_row(row.to_dict())
        mask = spec.mask(attrs["r"], attrs["cluster_id"])
        idx = np.flatnonzero(mask)
        d = np.sqrt(((base[idx] - test[row.query_id]) ** 2).sum(1))
        order = np.lexsort((idx, d))[:k]
        bf_ids, bf_d = idx[order], d[order]
        pg = p1.loc[iid]
        pg_ids, pg_d = np.array(pg.id_list), np.array(pg.dist_list)
        kth = bf_d[-1]
        checks.append({
            "instance_id": iid,
            "filter_rows_match": int(mask.sum()) == int(row.actual_count),
            "n_returned_ok": len(pg_ids) == min(k, mask.sum()),
            "no_duplicates": len(set(pg_ids.tolist())) == len(pg_ids),
            "rows_satisfy_filter": bool(mask[pg_ids].all()) if len(pg_ids) else True,
            "sorted": bool(np.all(np.diff(pg_d) >= -1e-4)),
            "distances_match": bool(np.allclose(np.sort(pg_d), bf_d, rtol=1e-5, atol=1e-3)),
            "ids_identical": set(pg_ids.tolist()) == set(bf_ids.tolist()),
            "ties_at_kth": int((np.abs(d - kth) <= 1e-3).sum()) > 1,
        })
    keys = [c for c in checks[0] if c not in ("instance_id",)]
    summary = {c: float(np.mean([x[c] for x in checks])) for c in keys}
    failures = [x for x in checks if not all(x[c] for c in keys if c not in ("ids_identical", "ties_at_kth"))]
    # IDs may legitimately differ only where ties exist at the k-th distance.
    unexplained = [x["instance_id"] for x in checks if not x["ids_identical"] and not x["ties_at_kth"]]
    out = {"phase": args.phase, "n_checked": len(checks), "pass_rates": summary,
           "hard_failures": failures, "id_mismatch_without_ties": unexplained,
           "method": "NumPy float64 brute force on raw HDF5 vectors, filter re-applied from attributes",
           "created": now_iso(), "checks": checks}
    write_json(RESULTS_META / "ground_truth_validation.json", out)
    print({"n": len(checks), **summary, "hard_failures": len(failures), "unexplained_id_mismatch": len(unexplained)})


if __name__ == "__main__":
    main()
