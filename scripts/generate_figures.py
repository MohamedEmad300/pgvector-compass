"""All figures are generated from saved raw/processed results (never hand-edited).

Usage: python scripts/generate_figures.py
"""
import _bootstrap  # noqa: F401

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.tree import plot_tree  # noqa: E402

from src.benchmark.results import load_runs, with_recall  # noqa: E402
from src.common import FIGURES, MODELS, RESULTS_META, RESULTS_PROC, load_config, read_json  # noqa: E402

COLORS = {"P1_exact": "#4C72B0", "P2_hnsw": "#DD8452", "P3_ivfflat": "#55A868"}
FAMILIES = ["random", "correlated", "anticorrelated"]


def latency_recall_vs_selectivity(runs):
    for metric, ylabel, fname, log in (("median_ms", "median latency (ms)", "latency_vs_selectivity", True),
                                       ("recall", "mean recall@10", "recall_vs_selectivity", False)):
        fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
        for ax, fam in zip(axes, FAMILIES):
            sub = runs[runs.family == fam]
            for s, g in sub.groupby("strategy"):
                agg = g.groupby("target_sel")[metric]
                m = agg.median() if metric == "median_ms" else agg.mean()
                ax.plot(m.index, m.values, marker="o", label=s, color=COLORS.get(s))
                if metric == "median_ms":
                    ax.fill_between(m.index, agg.quantile(0.25), agg.quantile(0.75), alpha=0.15, color=COLORS.get(s))
            ax.set_xscale("log")
            if log:
                ax.set_yscale("log")
            if metric == "recall":
                ax.axhline(load_config()["workload"]["recall_target"], ls="--", c="grey", lw=1)
            ax.set_title(fam)
            ax.set_xlabel("target selectivity")
            ax.grid(alpha=0.3)
        axes[0].set_ylabel(ylabel)
        axes[0].legend()
        fig.tight_layout()
        fig.savefig(FIGURES / f"{fname}.png", dpi=150)
        plt.close(fig)


def baseline_comparison(ev):
    m = pd.DataFrame(ev["methods"])
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    m = m.sort_values("e2e_mean_ms")
    ci = pd.DataFrame(m.e2e_mean_ms_ci95.tolist(), columns=["lo", "hi"])
    axes[0].barh(m.method, m.e2e_mean_ms, xerr=[m.e2e_mean_ms.values - ci.lo.values, ci.hi.values - m.e2e_mean_ms.values],
                 color="#4C72B0")
    axes[0].set_xlabel("mean end-to-end latency (ms), 95% CI over query groups")
    axes[0].set_xscale("log")
    axes[1].barh(m.method, m.success_rate, color="#55A868")
    axes[1].axvline(1.0, c="grey", lw=1)
    axes[1].set_xlabel("recall-target success rate")
    axes[1].set_xlim(0, 1.02)
    for ax in axes:
        ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    fig.savefig(FIGURES / "baseline_comparison.png", dpi=150)
    plt.close(fig)


def overhead_breakdown(ev):
    o = ev["overhead"]
    dt = next(x for x in ev["methods"] if x["method"] == "decision_tree")
    parts = {"feature extraction": o["feature_ms_mean"], "model inference": o["inference_ms_mean"],
             "query execution": dt["query_mean_ms"]}
    fig, ax = plt.subplots(figsize=(8, 2.2))
    left = 0
    for (k, v), c in zip(parts.items(), ["#C44E52", "#8172B2", "#4C72B0"]):
        ax.barh([0], [v], left=left, color=c, label=f"{k}: {v:.3f} ms")
        left += v
    ax.set_yticks([])
    ax.set_xlabel("mean ms per query (decision tree selector)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.45), ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "overhead_breakdown.png", dpi=150)
    plt.close(fig)


def tree_figure():
    b = joblib.load(MODELS / "selector.joblib")
    fig, ax = plt.subplots(figsize=(18, 8))
    plot_tree(b["model"], feature_names=b["features"], class_names=list(b["model"].classes_), filled=True,
              rounded=True, impurity=False, proportion=True, ax=ax, fontsize=8)
    fig.savefig(FIGURES / "decision_tree.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def cv_figure():
    cv = pd.read_csv(RESULTS_PROC / "cv_results.csv")
    agg = cv.groupby(["max_depth", "min_samples_leaf", "class_weight"]).agg(
        pen=("mean_penalised_ms", "mean"), pen_sd=("mean_penalised_ms", "std"), acc=("accuracy", "mean")).reset_index()
    agg["label"] = agg.apply(lambda r: f"d={r.max_depth},leaf={r.min_samples_leaf},cw={r.class_weight}", axis=1)
    agg = agg.sort_values("pen")
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(agg.label, agg.pen, xerr=agg.pen_sd, color="#8172B2")
    ax.set_xlabel("mean penalised latency (ms) across GroupKFold folds (+-1 sd)")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(FIGURES / "cv_results.png", dpi=150)
    plt.close(fig)


def feature_scatter():
    df = pd.read_parquet(RESULTS_PROC.parent.parent / "data" / "processed" / "feature_dataset.parquet")
    fig, ax = plt.subplots(figsize=(7, 5))
    for lab, g in df.groupby("label"):
        ax.scatter(g.log_est_sel, g.log2_corr_ratio, s=6, alpha=0.5, label=lab, color=COLORS.get(lab))
    ax.set_xlabel("log10 estimated selectivity")
    ax.set_ylabel("log2 local/global correlation ratio")
    ax.legend(title="label (fastest eligible)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "feature_space_labels.png", dpi=150)
    plt.close(fig)


def main():
    runs = with_recall(load_runs("main"))
    latency_recall_vs_selectivity(runs)
    ev_path = RESULTS_META / "evaluation_metrics.json"
    if ev_path.exists():
        ev = read_json(ev_path)
        baseline_comparison(ev)
        overhead_breakdown(ev)
    if (MODELS / "selector.joblib").exists():
        tree_figure()
        cv_figure()
        feature_scatter()
    print("figures ->", FIGURES, sorted(p.name for p in FIGURES.glob("*.png")))


if __name__ == "__main__":
    main()
