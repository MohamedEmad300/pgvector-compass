"""Backend for the demo: the same feature store, trained model and PostgreSQL execution paths as the
evaluation. Uses no labels, winners or benchmark outcomes on the live path."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd

from src.benchmark import configurations as C
from src.benchmark.metrics import recall_set, recall_tie_aware
from src.benchmark.query_runner import explain_plan, timed_execute
from src.benchmark.workload import FilterSpec, load_attributes, load_instances, load_test, make_filter
from src.common import MODELS, RESULTS_RAW, load_config
from src.database.connection import connect, health_check
from src.features.store import FeatureStore
from src.selector.explain import decision_path
from src.selector.predict import FastTree


@dataclass
class Execution:
    strategy: str
    config_id: str
    latencies_ms: list
    rows: list
    path: str
    path_valid: bool
    index_names: list
    node_types: list
    recall: float | None = None
    recall_set: float | None = None
    live: bool = True

    @property
    def median_ms(self) -> float:
        return float(np.median(self.latencies_ms))


@dataclass
class SelectorRun:
    query_id: int
    spec: FilterSpec
    actual_count: int
    features: dict
    prediction: str
    inference_ms: float
    explanation: list
    execution: Execution | None = None
    truth: Execution | None = None
    timings: dict = field(default_factory=dict)


class SelectorService:
    def __init__(self):
        self.cfg = load_config()
        self.demo_cfg = load_config("demo")
        self.k = self.cfg["workload"]["k"]
        self.attrs = load_attributes()
        self.store = FeatureStore(self.attrs, self.cfg["clustering"]["neighbourhood_cells"])
        self.vectors = load_test(self.cfg)
        b = joblib.load(MODELS / "selector.joblib")
        self.model, self.features = b["model"], b["features"]
        self.model_params = b["params"]
        self.tree = FastTree(self.model, self.features)
        self.strategies = C.frozen_strategies()
        inst = load_instances()
        self.test_queries = sorted(inst.loc[inst.split == "test", "query_id"].unique().tolist())
        self._conn = None

    # ---------------------------------------------------------------- db
    def db_status(self) -> dict:
        try:
            return {"ok": True, **health_check()}
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "error": str(e)}

    def conn(self):
        if self._conn is None or self._conn.closed:
            self._conn = connect(autocommit=True)
        return self._conn

    # ---------------------------------------------------------------- pipeline
    def demo_query_ids(self) -> list[int]:
        return self.test_queries[: self.demo_cfg["n_demo_queries"]]

    def make_spec(self, query_id: int, family: str, selectivity: float) -> tuple[FilterSpec, int]:
        spec = make_filter(self.vectors[query_id], family, selectivity, self.attrs)
        return spec, int(spec.mask(self.attrs["r"], self.attrs["cluster_id"]).sum())

    def select(self, query_id: int, family: str, selectivity: float) -> SelectorRun:
        if query_id not in self.test_queries:
            raise ValueError("demo queries must come from the held-out test partition")
        if family not in ("random", "correlated", "anticorrelated") or not 0 < selectivity <= 1:
            raise ValueError("invalid filter")
        spec, count = self.make_spec(query_id, family, selectivity)
        f = self.store.extract(self.vectors[query_id], spec)
        x = f.vector(self.features)
        pred, inf_ms = self.tree.timed_predict(x)
        return SelectorRun(query_id, spec, count, f.as_dict(), pred, inf_ms, decision_path(self.tree, x),
                           timings={"feature_ms": f.extract_ms, "inference_ms": inf_ms})

    def execute(self, strategy_name: str, run: SelectorRun, reps: int | None = None) -> Execution:
        reps = reps or self.demo_cfg["live_repetitions"]
        strat = self.strategies[strategy_name]
        q = self.vectors[run.query_id]
        conn = self.conn()
        plan = explain_plan(conn, strat, run.spec, q, self.k)
        lats, rows = [], []
        for _ in range(reps):
            ms, rows = timed_execute(conn, strat, run.spec, q, self.k)
            lats.append(ms)
        return Execution(strategy_name, strat.config_id, lats, [(int(i), float(d)) for i, d in rows],
                         plan.path, plan.valid, sorted(plan.index_names), plan.node_types)

    def run_selected(self, run: SelectorRun, with_truth: bool = True) -> SelectorRun:
        t0 = time.perf_counter()
        run.execution = self.execute(run.prediction, run)
        run.timings["execute_wall_ms"] = (time.perf_counter() - t0) * 1000
        if with_truth:
            run.truth = run.execution if run.prediction == "P1_exact" else self.execute("P1_exact", run, reps=1)
            self.attach_recall(run.execution, run.truth)
        return run

    @staticmethod
    def attach_recall(ex: Execution, truth: Execution) -> None:
        ex.recall = recall_tie_aware([d for _, d in ex.rows], [d for _, d in truth.rows])
        ex.recall_set = recall_set([i for i, _ in ex.rows], [i for i, _ in truth.rows])

    def compare_live(self, run: SelectorRun) -> dict[str, Execution]:
        out = {s: self.execute(s, run) for s in C.STRATEGIES}
        for s in out.values():
            self.attach_recall(s, out["P1_exact"])
        return out

    # ---------------------------------------------------------------- historical data
    @staticmethod
    def history(family: str, selectivity: float) -> pd.DataFrame | None:
        path = RESULTS_RAW / "runs_main.csv"
        if not path.exists():
            return None
        df = pd.read_csv(path, usecols=["instance_id", "family", "target_sel", "strategy", "median_ms", "valid"])
        df = df[(df.family == family) & np.isclose(df.target_sel, selectivity)]
        return df if len(df) else None
