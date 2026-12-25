"""Pre-validate the demo queries before a presentation (health check + model check + live run).

Usage: python -m src.demo.demo_queries
Prints expected *behaviour* (strategy, verified path, recall), not hard-coded timings.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.demo.service import SelectorService  # noqa: E402


def main():
    svc = SelectorService()
    st = svc.db_status()
    print("database:", st)
    print("model:", svc.model_params, svc.features)
    if not st["ok"]:
        sys.exit("database unavailable: the dashboard will run in labelled fallback mode")
    failures = 0
    for qid in svc.demo_query_ids():
        for fam, sel in (("random", 0.001), ("random", 0.25), ("correlated", 0.01), ("anticorrelated", 0.05)):
            run = svc.run_selected(svc.select(qid, fam, sel))
            ex = run.execution
            good = ex.path_valid and ex.recall is not None and ex.recall >= svc.cfg["workload"]["recall_target"]
            failures += not good
            print(f"q{qid:5d} {fam:15s} {sel:6.1%} -> {run.prediction:11s} path={ex.path:8s} "
                  f"valid={ex.path_valid} recall={ex.recall:.2f} {'OK' if good else 'CHECK'}")
    print("all demo checks passed" if not failures else f"{failures} demo cases need attention")


if __name__ == "__main__":
    main()
