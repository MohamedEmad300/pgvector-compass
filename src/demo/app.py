"""Streamlit demonstration.  Launch:  .\\.venv\\Scripts\\streamlit run src\\demo\\app.py"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import streamlit as st  # noqa: E402

from src.common import FIGURES, RESULTS_META, read_json  # noqa: E402
from src.demo.service import SelectorService  # noqa: E402

st.set_page_config(page_title="Adaptive filtered vector search", layout="wide")

LIVE = "🟢 LIVE measurement"
HIST = "🗄️ HISTORICAL benchmark data"
NICE = {"P1_exact": "P1 · Exact", "P2_hnsw": "P2 · HNSW", "P3_ivfflat": "P3 · IVFFlat"}
SELECTIVITIES = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5]


@st.cache_resource
def service() -> SelectorService:
    return SelectorService()


try:
    svc = service()
except FileNotFoundError as e:
    st.error(f"Required artifact missing — run the pipeline first.\n\n{e}")
    st.stop()

status = svc.db_status()

# ------------------------------------------------------------------ sidebar (Page A inputs)
with st.sidebar:
    st.header("Query")
    qid = st.selectbox("Held-out demo query vector", svc.demo_query_ids(), format_func=lambda q: f"SIFT test #{q}")
    family = st.radio("Filter family", ["random", "correlated", "anticorrelated"],
                      index=["random", "correlated", "anticorrelated"].index(svc.demo_cfg["default_family"]))
    sel = st.select_slider("Target selectivity", SELECTIVITIES, value=svc.demo_cfg["default_selectivity"],
                           format_func=lambda s: f"{s:.1%}")
    with_truth = st.checkbox("Compute exact ground truth (enables recall)", value=True)
    submit = st.button("Run query", type="primary", use_container_width=True)
    st.divider()
    if status["ok"]:
        st.success(f"Database OK · PostgreSQL {status['postgres'].split()[0]} · pgvector {status['pgvector']}")
    else:
        st.error("Database unavailable — fallback mode shows HISTORICAL data only.")
    st.caption(f"Model: DecisionTree {svc.model_params} · features {svc.features}")

if submit:
    try:
        run = svc.select(qid, family, sel)
        if status["ok"]:
            svc.run_selected(run, with_truth=with_truth)
        st.session_state["run"] = run
        st.session_state.pop("compare", None)
    except Exception as e:  # noqa: BLE001
        st.error(f"Execution failed: {e}")

run = st.session_state.get("run")

tabs = st.tabs(["A · Query simulator", "B · Selector explanation", "C · Live execution",
                "D · Strategy comparison", "E · Research results"])

# ------------------------------------------------------------------ A
with tabs[0]:
    st.subheader("Query simulator")
    st.write("Pick a held-out query vector, a filter family and a selectivity in the sidebar, then **Run query**.")
    if run:
        n = len(svc.attrs["r"])
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Query", f"#{run.query_id}")
        c2.metric("Filter family", run.spec.family)
        c3.metric("Matching rows (actual)", f"{run.actual_count:,}")
        c4.metric("Actual selectivity", f"{run.actual_count / n:.3%}", f"target {run.spec.target_sel:.1%}",
                  delta_color="off")
        pred_sql = (f"r < {run.spec.r_lt}" if run.spec.family == "random"
                    else f"cluster_id = ANY('{{{','.join(map(str, run.spec.clusters[:12]))}"
                         f"{',…' if len(run.spec.clusters) > 12 else ''}}}')   -- {len(run.spec.clusters)} clusters")
        st.code(f"SELECT id, embedding <-> :q AS dist FROM <strategy table>\nWHERE {pred_sql}\n"
                f"ORDER BY embedding <-> :q LIMIT 10", language="sql")
    else:
        st.info("No query run yet.")

# ------------------------------------------------------------------ B
with tabs[1]:
    st.subheader("Selector explanation")
    if run:
        f = run.features
        c1, c2, c3 = st.columns(3)
        c1.metric("Estimated selectivity", f"{f['est_sel']:.3%}")
        c2.metric("Local filter rate (query neighbourhood)", f"{f['local_rate']:.3%}")
        c3.metric("Correlation ratio local/global", f"{f['corr_ratio']:.2f}×")
        st.markdown(f"### Predicted strategy: **{NICE[run.prediction]}**")
        st.caption(f"Feature extraction {run.timings['feature_ms']:.3f} ms · inference {run.inference_ms * 1000:.1f} µs "
                   "(in-memory statistics; no database round trip)")
        st.markdown("**Decision path**")
        for step in run.explanation:
            if step.get("leaf"):
                st.markdown(f"→ leaf {step['node']}: predict **{NICE[step['prediction']]}**")
                st.caption("Training-label mix in this leaf (not a calibrated probability): "
                           + ", ".join(f"{NICE[k]} {v:.0%}" for k, v in step["training_class_mix"].items()))
            else:
                st.markdown(f"- node {step['node']}: `{step['feature']}` = {step['value']:.3f} → **{step['condition']}**")
    else:
        st.info("Run a query first.")

# ------------------------------------------------------------------ C
with tabs[2]:
    st.subheader("Live execution")
    if run and run.execution:
        ex = run.execution
        st.caption(LIVE)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Executed strategy", NICE[ex.strategy])
        c2.metric("Query latency (median)", f"{ex.median_ms:.2f} ms", f"{len(ex.latencies_ms)} runs", delta_color="off")
        c3.metric("Selector overhead", f"{run.timings['feature_ms'] + run.inference_ms:.3f} ms")
        c4.metric("Recall@10", "unavailable" if ex.recall is None else f"{ex.recall:.2f}")
        ok = "✅ verified" if ex.path_valid else "❌ UNEXPECTED access path"
        st.markdown(f"**PostgreSQL access path:** `{ex.path}` via {ex.index_names or 'no ANN index'} — {ok}")
        st.caption("Plan nodes: " + " → ".join(ex.node_types) + f" · config `{ex.config_id}`")
        res = pd.DataFrame(ex.rows, columns=["id", "distance"])
        if run.truth:
            tid = {i for i, _ in run.truth.rows}
            res["in exact top-10"] = res.id.isin(tid)
        st.dataframe(res, use_container_width=True, hide_index=True)
        if ex.recall is None:
            st.caption("Recall is shown only when exact ground truth for this exact query/filter is computed.")
    elif run and not status["ok"]:
        st.warning("Database unavailable — no live execution. See tab D for clearly labelled historical data.")
    else:
        st.info("Run a query first.")

# ------------------------------------------------------------------ D
with tabs[3]:
    st.subheader("Strategy comparison")
    mode = st.radio("Mode", ["Live comparison", "Benchmark comparison"], horizontal=True)
    if mode == "Live comparison":
        st.caption(LIVE + " — all three strategies on the same query/filter with frozen configurations")
        if run and status["ok"]:
            if st.button("Run P1, P2 and P3 now"):
                st.session_state["compare"] = svc.compare_live(run)
            comp = st.session_state.get("compare")
            if comp:
                t = pd.DataFrame([{"strategy": NICE[k], "median_ms": v.median_ms, "recall@10": v.recall,
                                   "path": v.path, "path verified": v.path_valid,
                                   "selected": k == run.prediction} for k, v in comp.items()])
                st.dataframe(t, use_container_width=True, hide_index=True)
                st.plotly_chart(px.bar(t, x="strategy", y="median_ms", color="selected", log_y=True,
                                       title="Live median latency (ms)"), use_container_width=True)
        else:
            st.info("Needs a submitted query and a reachable database.")
    else:
        st.caption(HIST + " — saved main-benchmark runs for this family and selectivity, all queries")
        h = svc.history(family, sel)
        if h is None:
            st.info("No historical measurements for this family/selectivity (benchmark grid levels only).")
        else:
            h = h[h.valid]
            h["strategy"] = h.strategy.map(NICE)
            st.plotly_chart(px.box(h, x="strategy", y="median_ms", log_y=True, points=False,
                                   title=f"Historical latency · {family} · {sel:.1%} · n={h.instance_id.nunique()} instances"),
                            use_container_width=True)

# ------------------------------------------------------------------ E
with tabs[4]:
    st.subheader("Research results")
    st.caption(HIST + " — generated by scripts/generate_figures.py from saved raw results")
    ev_path = RESULTS_META / "evaluation_metrics.json"
    if ev_path.exists():
        ev = read_json(ev_path)
        m = pd.DataFrame(ev["methods"])[["method", "success_rate", "e2e_mean_ms", "e2e_median_ms", "e2e_p95_ms",
                                         "regret_mean_ms", "overhead_mean_ms"]]
        st.markdown(f"**Held-out evaluation** · {ev['test_instances']} instances from {ev['test_query_groups']} unseen queries "
                    f"· recall target {ev['recall_target']}")
        st.dataframe(m.round(3), use_container_width=True, hide_index=True)
        st.caption("Oracle = idealised reference (fastest eligible measured strategy, no overhead); not deployable.")
    for name, title in [("latency_vs_selectivity", "Latency vs selectivity"), ("recall_vs_selectivity", "Recall vs selectivity"),
                        ("baseline_comparison", "Baselines vs selector"), ("decision_tree", "Decision tree"),
                        ("cv_results", "Grouped cross-validation"), ("overhead_breakdown", "End-to-end overhead"),
                        ("feature_space_labels", "Feature space and labels")]:
        p = FIGURES / f"{name}.png"
        if p.exists():
            st.markdown(f"**{title}**")
            st.image(str(p))
