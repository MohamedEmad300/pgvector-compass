"""Held-out evaluation of the selector against all baselines on identical TEST instances.

Also runs: tie-tolerance sensitivity, feature ablation (does correlation add information beyond
selectivity?), leave-one-selectivity-out generalisation, and optionally a LIVE end-to-end replay
in which features, prediction and the chosen PostgreSQL query are executed and timed together.

Outputs: results/metadata/evaluation_metrics.json, results/processed/eval_per_instance.csv,
         results/processed/live_e2e.csv (with --live)
Usage: python scripts/evaluate_selector.py [--live] [--live-reps 3]
"""
import _bootstrap  # noqa: F401

import argparse
import time

import joblib
import numpy as np
import pandas as pd

from src.benchmark import configurations as C
from src.benchmark.query_runner import timed_execute
from src.benchmark.results import load_runs, with_recall
from src.benchmark.workload import FilterSpec, load_instances, load_test
from src.common import MODELS, RESULTS_META, RESULTS_PROC, RESULTS_RAW, load_config, now_iso, write_json
from src.evaluation.baselines import SelectivityCorrelation, SelectivityThreshold, oracle_choices
from src.evaluation import report as report_module
from src.evaluation.report import by_group_table, summarize
from src.selector.dataset import STRATS, feature_store, load_feature_dataset, make_label
from src.selector.predict import FastTree
from src.selector.train import cross_validate, fit, policy_outcomes, select_params


def inference_ms(fast: FastTree, X: np.ndarray, reps: int = 50) -> np.ndarray:
    out = []
    for x in X:
        xs = list(map(float, x))
        ts = [fast.timed_predict(xs)[1] for _ in range(reps)]
        out.append(float(np.median(ts)))
    return np.array(out)


def evaluate_tree(train, test, features, cfg):
    cv = cross_validate(train, features, cfg)
    params = select_params(cv)
    clf = fit(train, features, params, cfg["seed"])
    return clf, clf.predict(test[features].to_numpy(float)), params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--live-reps", type=int, default=3)
    args = ap.parse_args()
    cfg = load_config()
    target, seed = cfg["workload"]["recall_target"], cfg["seed"]

    df = load_feature_dataset()
    bundle = joblib.load(MODELS / "selector.joblib")
    clf, features = bundle["model"], bundle["features"]
    fast = FastTree(clf, features)
    train = df[df.split == "train"].reset_index(drop=True)
    test = df[df.split == "test"].reset_index(drop=True)

    oracle = oracle_choices(test)
    oracle_lat = policy_outcomes(test, oracle).query_lat_ms.to_numpy()
    infer = inference_ms(fast, test[features].to_numpy(float))
    feat_ms = test.feature_ms.to_numpy()
    results, per_inst = [], []

    def add(name, choices, overhead, note=""):
        out = policy_outcomes(test, choices)
        results.append(summarize(name, test, out.query_lat_ms, out.success, overhead, oracle_lat,
                                 choices=choices, labels=test.label, seed=seed, note=note))
        per_inst.append(by_group_table(test, name, out.query_lat_ms, out.success, overhead).assign(choice=list(choices)))

    # PostgreSQL defaults (measured separately on items_default)
    if (RESULTS_RAW / "runs_defaults.csv").exists():
        d = with_recall(load_runs("defaults"), truth=load_runs("main"))
        for name in C.DEFAULT_BASELINES:
            dd = d[d.strategy == name].set_index("instance_id").reindex(test.instance_id)
            ql = dd.median_ms.to_numpy(float)
            succ = (dd.recall >= target).to_numpy()
            path = dd.path.fillna("missing").tolist()
            results.append(summarize(name, test, ql, succ, 0.0, oracle_lat, choices=path, seed=seed,
                                     note="planner choice on items_default; selection_frequency = access path used"))
            per_inst.append(by_group_table(test, name, ql, succ, 0.0).assign(choice=path))

    for s in STRATS:
        add(f"always_{s}", [s] * len(test), 0.0, note="fixed strategy, no selection overhead")
    st = SelectivityThreshold().fit(train)
    add(st.name, st.predict(test), feat_ms, note=str(st.params()))
    sc = SelectivityCorrelation().fit(train)
    add(sc.name, sc.predict(test), feat_ms, note=str(sc.params()))
    dt_choices = [fast.predict_one(list(map(float, x))) for x in test[features].to_numpy(float)]
    add("decision_tree", dt_choices, feat_ms + infer, note=str(bundle["params"]))
    add("oracle", oracle, 0.0, note="idealised: fastest eligible measured strategy, no overhead")

    # ---------------- tie-tolerance sensitivity (labels rebuilt with tolerance 0)
    def relabel(frame, tol):
        lab = []
        for r in frame.to_dict("records"):
            lab.append(make_label({s: r[f"median_ms__{s}"] for s in STRATS},
                                  {s: bool(r[f"ok__{s}"]) for s in STRATS}, tol, cfg["labels"]["tie_preference"])[0])
        return frame.assign(label=lab)
    tr0, te0 = relabel(train, 0.0), relabel(test, 0.0)
    _, pred0, p0 = evaluate_tree(tr0, te0, features, cfg)
    o0 = policy_outcomes(te0, pred0)
    sensitivity = {"tie_tolerance_0": summarize("decision_tree_tol0", te0, o0.query_lat_ms, o0.success,
                                                feat_ms + infer, oracle_lat, choices=pred0, labels=te0.label,
                                                seed=seed, note=str(p0))}

    # ---------------- feature ablation
    ablation = {}
    sets = {"selectivity_only": ["log_est_sel"],
            "selectivity+correlation": ["log_est_sel", "log_local_rate", "log2_corr_ratio"],
            "selectivity+correlation+family": ["log_est_sel", "log_local_rate", "log2_corr_ratio",
                                               "family_random", "family_correlated"]}
    for frame in (train, test):
        frame["family_random"] = (frame.family == "random").astype(float)
        frame["family_correlated"] = (frame.family == "correlated").astype(float)
    for name, fs in sets.items():
        _, pred, p = evaluate_tree(train, test, fs, cfg)
        o = policy_outcomes(test, pred)
        ablation[name] = summarize(f"dt[{name}]", test, o.query_lat_ms, o.success, feat_ms + infer,
                                   oracle_lat, choices=pred, labels=test.label, seed=seed, note=str(p))

    # ---------------- leave-one-selectivity-out (separate from the query-id split)
    loso = []
    for s in sorted(df.target_sel.unique()):
        tr, te = train[train.target_sel != s], test[test.target_sel == s].reset_index(drop=True)
        _, pred, _ = evaluate_tree(tr, te, features, cfg)
        o = policy_outcomes(te, pred)
        orc = policy_outcomes(te, oracle_choices(te))
        best_fixed = min(STRATS, key=lambda st_: policy_outcomes(tr, [st_] * len(tr)).penalised_ms.mean())
        bf = policy_outcomes(te, [best_fixed] * len(te))
        loso.append({"held_out_selectivity": float(s), "n": len(te), "dt_success": float(o.success.mean()),
                     "dt_mean_query_ms": float(o.query_lat_ms.mean()),
                     "oracle_mean_query_ms": float(orc.query_lat_ms.mean()),
                     "best_fixed_strategy_on_train": best_fixed, "best_fixed_success": float(bf.success.mean()),
                     "best_fixed_mean_query_ms": float(bf.query_lat_ms.mean())})

    # ---------------- live end-to-end replay
    live_summary = None
    if args.live:
        live_summary = live_replay(test, fast, features, cfg, args.live_reps)

    by_slice = pd.concat(per_inst).groupby(["method", "family", "target_sel"]).agg(
        e2e_mean_ms=("e2e_ms", "mean"), success_rate=("success", "mean")).reset_index()
    by_slice.to_csv(RESULTS_PROC / "eval_by_family_selectivity.csv", index=False)
    pd.concat(per_inst).to_csv(RESULTS_PROC / "eval_per_instance.csv", index=False)
    write_json(RESULTS_META / "evaluation_metrics.json", {
        "created": now_iso(), "recall_target": target, "test_instances": len(test),
        "test_query_groups": int(test.query_id.nunique()),
        "definitions": report_module.__doc__,
        "overhead": {"feature_ms_mean": float(feat_ms.mean()), "feature_ms_p95": float(np.percentile(feat_ms, 95)),
                     "inference_ms_mean": float(infer.mean()), "inference_ms_p95": float(np.percentile(infer, 95))},
        "estimated_selectivity_error": {
            "statistics_abs_err_mean": float(test.est_sel_abs_err.mean()),
            "planner_abs_err_mean": float((test.planner_est_sel - test.actual_sel).abs().mean())},
        "methods": results, "tie_tolerance_sensitivity": sensitivity, "feature_ablation": ablation,
        "leave_one_selectivity_out": loso, "live_e2e": live_summary,
    })
    cols = ["method", "success_rate", "e2e_mean_ms", "e2e_median_ms", "e2e_p95_ms", "regret_mean_ms", "overhead_mean_ms"]
    pd.set_option("display.width", 200)
    print(pd.DataFrame(results)[cols].to_string(index=False))
    print("\nablation:", {k: (round(v["success_rate"], 3), round(v["e2e_mean_ms"], 2)) for k, v in ablation.items()})


def live_replay(test: pd.DataFrame, fast: FastTree, features, cfg, reps: int) -> dict:
    """Runs the deployable pipeline for each test instance and times every stage."""
    from src.database.connection import connect
    store, vecs = feature_store(cfg), load_test(cfg)
    strategies = C.frozen_strategies()
    inst = load_instances().set_index("instance_id")
    rows = []
    with connect(autocommit=True) as conn:
        for r in test.itertuples(index=False):
            spec = FilterSpec.from_row(inst.loc[r.instance_id].to_dict())
            q = vecs[r.query_id]
            samples = []
            for _ in range(reps):
                t0 = time.perf_counter()
                f = store.extract(q, spec)
                t1 = time.perf_counter()
                choice = fast.predict_one(f.vector(features))
                t2 = time.perf_counter()
                q_ms, _ = timed_execute(conn, strategies[choice], spec, q, cfg["workload"]["k"])
                t3 = time.perf_counter()
                samples.append(((t1 - t0) * 1e3, (t2 - t1) * 1e3, q_ms, (t3 - t0) * 1e3))
            a = np.median(np.array(samples), axis=0)
            rows.append({"instance_id": r.instance_id, "choice": choice, "feature_ms": a[0], "inference_ms": a[1],
                         "query_ms": a[2], "e2e_ms": a[3]})
    live = pd.DataFrame(rows)
    live.to_csv(RESULTS_PROC / "live_e2e.csv", index=False)
    return {"n": len(live), "reps": reps, **{f"{c}_mean": float(live[c].mean()) for c in
                                             ("feature_ms", "inference_ms", "query_ms", "e2e_ms")},
            "e2e_p95_ms": float(np.percentile(live.e2e_ms, 95)),
            "note": "live wall-clock; includes Python dispatch and transaction/SET LOCAL round trips"}


if __name__ == "__main__":
    main()
