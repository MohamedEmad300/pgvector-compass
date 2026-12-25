"""Executes strategies, validates plans and persists raw measurements incrementally.

Measurement protocol per (instance, strategy):
  1. warm-up = EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON): validates the *executed* access path and
     records buffers. Its timing is instrumented and is NOT used as a latency sample.
  2. `repetitions` timed plain executions, each in its own transaction with SET LOCAL settings,
     timed client-side around execute+fetch.
Strategy order is rotated across instances to avoid systematic order bias.
"""
from __future__ import annotations

import csv
import itertools
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import psycopg

from src.benchmark.configurations import Strategy, classify_path
from src.benchmark.workload import FilterSpec
from src.common import RESULTS_RAW, now_iso

QUERY_SQL = """WITH c AS MATERIALIZED (
    SELECT id, embedding <-> %(q)s AS dist
    FROM {table}
    WHERE {where}
    ORDER BY embedding <-> %(q)s
    LIMIT %(k)s)
SELECT id, dist FROM c ORDER BY dist, id"""


def build_query(strategy: Strategy, spec: FilterSpec, q: np.ndarray, k: int) -> tuple[str, dict]:
    where, fval = spec.sql()
    return QUERY_SQL.format(table=strategy.table, where=where), {"q": q, "k": k, "f": fval}


def set_local(cur: psycopg.Cursor, settings) -> None:
    if settings:
        sql = "SELECT " + ", ".join("set_config(%s, %s, true)" for _ in settings)
        cur.execute(sql, [x for kv in settings for x in kv])


# ------------------------------------------------------------------ plan inspection
@dataclass
class PlanInfo:
    path: str
    index_names: set
    relations: set
    node_types: list
    shared_hit: int
    shared_read: int
    exec_ms: float
    valid: bool


def _walk(node: dict):
    yield node
    for child in node.get("Plans", []) or []:
        yield from _walk(child)


def parse_plan(plan_json, strategy: Strategy) -> PlanInfo:
    root = plan_json[0] if isinstance(plan_json, list) else plan_json
    top = root["Plan"]
    nodes = list(_walk(top))
    idx = {n["Index Name"] for n in nodes if "Index Name" in n}
    rels = {n["Relation Name"] for n in nodes if "Relation Name" in n}
    path = classify_path(idx)
    valid = strategy.table in rels and (strategy.expect is None or path == strategy.expect)
    return PlanInfo(path, idx, rels, [n["Node Type"] for n in nodes],
                    int(top.get("Shared Hit Blocks", 0)), int(top.get("Shared Read Blocks", 0)),
                    float(root.get("Execution Time", float("nan"))), valid)


def explain_analyze(conn, strategy: Strategy, spec: FilterSpec, q, k: int) -> PlanInfo:
    sql, params = build_query(strategy, spec, q, k)
    with conn.transaction():
        cur = conn.cursor()
        set_local(cur, strategy.settings)
        cur.execute("EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) " + sql, params)
        plan = cur.fetchone()[0]
    return parse_plan(plan, strategy)


def explain_plan(conn, strategy: Strategy, spec: FilterSpec, q, k: int) -> PlanInfo:
    """Planner-only EXPLAIN (no execution); used by the demo to show the path cheaply."""
    sql, params = build_query(strategy, spec, q, k)
    with conn.transaction():
        cur = conn.cursor()
        set_local(cur, strategy.settings)
        cur.execute("EXPLAIN (FORMAT JSON) " + sql, params)
        plan = cur.fetchone()[0]
    return parse_plan(plan, strategy)


def planner_estimated_rows(conn, spec: FilterSpec) -> float:
    where, fval = spec.sql()
    with conn.transaction():
        plan = conn.execute(f"EXPLAIN (FORMAT JSON) SELECT 1 FROM items_exact WHERE {where}",
                            {"f": fval}).fetchone()[0]
    return float(plan[0]["Plan"]["Plan Rows"])


def timed_execute(conn, strategy: Strategy, spec: FilterSpec, q, k: int) -> tuple[float, list]:
    sql, params = build_query(strategy, spec, q, k)
    with conn.transaction():
        cur = conn.cursor()
        set_local(cur, strategy.settings)
        t0 = time.perf_counter()
        cur.execute(sql, params)
        rows = cur.fetchall()
        t1 = time.perf_counter()
    return (t1 - t0) * 1000.0, rows


# ------------------------------------------------------------------ persistence
RUN_FIELDS = ["phase", "instance_id", "query_id", "split", "family", "target_sel", "actual_sel",
              "planner_est_rows", "strategy", "config_id", "order_pos", "valid", "path", "index_names",
              "node_types", "shared_hit", "shared_read", "explain_exec_ms", "n_returned", "consistent",
              "ids", "dists", "lat_ms", "median_ms", "timestamp"]
OBS_FIELDS = ["phase", "instance_id", "config_id", "rep", "latency_ms"]


class ResultWriter:
    """Append-only CSV writer; flushes after each instance so a crash loses at most one."""

    def __init__(self, phase: str):
        self.phase = phase
        self.runs_path = RESULTS_RAW / f"runs_{phase}.csv"
        self.obs_path = RESULTS_RAW / f"observations_{phase}.csv"
        self.done = self._load_done()
        self._rf, self._rw = self._open(self.runs_path, RUN_FIELDS)
        self._of, self._ow = self._open(self.obs_path, OBS_FIELDS)

    def _load_done(self) -> set:
        if not self.runs_path.exists():
            return set()
        with open(self.runs_path, newline="", encoding="utf-8") as f:
            return {(r["instance_id"], r["config_id"]) for r in csv.DictReader(f)}

    @staticmethod
    def _open(path: Path, fields):
        new = not path.exists()
        fh = open(path, "a", newline="", encoding="utf-8")
        w = csv.DictWriter(fh, fieldnames=fields)
        if new:
            w.writeheader()
        return fh, w

    def write(self, run_rows: list[dict], obs_rows: list[dict]) -> None:
        self._rw.writerows(run_rows)
        self._ow.writerows(obs_rows)
        self._rf.flush()
        self._of.flush()
        for r in run_rows:
            self.done.add((r["instance_id"], r["config_id"]))

    def close(self):
        self._rf.close()
        self._of.close()


# ------------------------------------------------------------------ main loop
def strategy_order(strategies: list[Strategy], i: int) -> list[Strategy]:
    if len(strategies) <= 4:
        perms = list(itertools.permutations(strategies))
        return list(perms[i % len(perms)])
    s = i % len(strategies)
    return strategies[s:] + strategies[:s]


def run_instance(conn, writer: ResultWriter, inst: dict, q: np.ndarray, strategies: list[Strategy],
                 reps: int, k: int, order_index: int) -> int:
    spec = FilterSpec.from_row(inst)
    todo = [s for s in strategies if (inst["instance_id"], s.config_id) not in writer.done]
    if not todo:
        return 0
    est_rows = planner_estimated_rows(conn, spec)
    run_rows, obs_rows = [], []
    for pos, strat in enumerate(strategy_order(todo, order_index)):
        info = explain_analyze(conn, strat, spec, q, k)
        lats, first_ids, consistent, rows = [], None, True, []
        for rep in range(reps):
            ms, rows = timed_execute(conn, strat, spec, q, k)
            lats.append(ms)
            ids = [r[0] for r in rows]
            if first_ids is None:
                first_ids, first_rows = ids, rows
            elif ids != first_ids:
                consistent = False
            obs_rows.append({"phase": writer.phase, "instance_id": inst["instance_id"],
                             "config_id": strat.config_id, "rep": rep, "latency_ms": f"{ms:.4f}"})
        run_rows.append({
            "phase": writer.phase, "instance_id": inst["instance_id"], "query_id": inst["query_id"],
            "split": inst["split"], "family": inst["family"], "target_sel": inst["target_sel"],
            "actual_sel": inst["actual_sel"], "planner_est_rows": est_rows, "strategy": strat.name,
            "config_id": strat.config_id, "order_pos": pos, "valid": info.valid, "path": info.path,
            "index_names": "|".join(sorted(info.index_names)), "node_types": "|".join(info.node_types),
            "shared_hit": info.shared_hit, "shared_read": info.shared_read,
            "explain_exec_ms": f"{info.exec_ms:.4f}", "n_returned": len(first_rows),
            "consistent": consistent, "ids": " ".join(str(r[0]) for r in first_rows),
            "dists": " ".join(f"{float(r[1]):.5f}" for r in first_rows),
            "lat_ms": ";".join(f"{x:.4f}" for x in lats), "median_ms": f"{float(np.median(lats)):.4f}",
            "timestamp": now_iso(),
        })
    writer.write(run_rows, obs_rows)
    return len(run_rows)
