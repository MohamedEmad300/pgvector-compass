"""Unit tests that need neither the database nor the dataset (synthetic data)."""
import numpy as np
import pandas as pd
import pytest
from sklearn.tree import DecisionTreeClassifier

from src.benchmark.configurations import Strategy, classify_path, ivfflat, hnsw, tuning_grid
from src.benchmark.metrics import recall_set, recall_tie_aware
from src.benchmark.query_runner import parse_plan, strategy_order
from src.benchmark.workload import FilterSpec, make_filter, select_clusters
from src.evaluation.baselines import oracle_choices
from src.features.store import FeatureStore
from src.selector.dataset import make_label
from src.selector.explain import decision_path
from src.selector.predict import FastTree


# ------------------------------------------------------------------ synthetic world
@pytest.fixture(scope="module")
def world():
    rng = np.random.default_rng(0)
    n, dim = 20000, 8
    blobs = rng.normal(scale=5.0, size=(60, dim))          # clustered, like real embeddings
    x = (blobs[rng.integers(0, 60, n)] + rng.normal(size=(n, dim))).astype(np.float32)
    fc = x[rng.choice(n, 50, replace=False)]
    cc = x[rng.choice(n, 16, replace=False)]
    cid = ((x[:, None, :] - fc[None]) ** 2).sum(-1).argmin(1)
    cell = ((x[:, None, :] - cc[None]) ** 2).sum(-1).argmin(1)
    attrs = {"r": rng.random(n, dtype=np.float32), "cluster_id": cid.astype(np.int16),
             "cell_id": cell.astype(np.int16), "filter_centroids": fc, "cell_centroids": cc,
             "cluster_sizes": np.bincount(cid, minlength=50)}
    return x, attrs


# ------------------------------------------------------------------ recall
def test_recall_tie_aware_counts_tied_rows():
    exact = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10.0]
    approx_tied = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10.0]      # different id, same distance
    assert recall_tie_aware(approx_tied, exact) == 1.0
    assert recall_tie_aware([1, 2, 3, 4, 5, 6, 7, 8, 9, 11.0], exact) == 0.9
    assert recall_tie_aware([1, 2, 3], exact) == 0.3       # short ANN result
    assert np.isnan(recall_tie_aware([], []))


def test_recall_short_truth_uses_truth_denominator():
    assert recall_tie_aware([1.0, 2.0], [1.0, 2.0]) == 1.0


def test_recall_set():
    assert recall_set([1, 2, 3], [3, 2, 1]) == 1.0
    assert recall_set([1, 2, 4], [1, 2, 3]) == pytest.approx(2 / 3)


# ------------------------------------------------------------------ workload
def test_select_clusters_deterministic_and_near_target(world):
    x, a = world
    q = x[0]
    c1 = select_clusters(q, a["filter_centroids"], a["cluster_sizes"], 2000, nearest=True)
    c2 = select_clusters(q, a["filter_centroids"], a["cluster_sizes"], 2000, nearest=True)
    assert np.array_equal(c1, c2)
    assert a["cluster_sizes"][c1].sum() <= 2000 * 1.1


def test_correlated_vs_anticorrelated_location(world):
    x, a = world
    q = x[1]
    near = make_filter(q, "correlated", 0.1, a)
    far = make_filter(q, "anticorrelated", 0.1, a)
    d = ((a["filter_centroids"] - q) ** 2).sum(1)
    assert d[near.clusters].mean() < d[far.clusters].mean()


def test_filter_sql_and_mask_agree_on_semantics(world):
    _, a = world
    spec = FilterSpec("random", 0.25, r_lt=0.25)
    sql, val = spec.sql()
    assert "r <" in sql and val == 0.25
    assert spec.mask(a["r"], a["cluster_id"]).mean() == pytest.approx(0.25, abs=0.02)
    spec2 = FilterSpec("correlated", 0.1, clusters=[1, 2])
    assert "ANY" in spec2.sql()[0]
    assert spec2.mask(a["r"], a["cluster_id"]).sum() == np.isin(a["cluster_id"], [1, 2]).sum()


# ------------------------------------------------------------------ features
def test_feature_store_matches_brute_force(world):
    x, a = world
    fs = FeatureStore(a, neighbourhood_cells=3)
    q = x[5]
    for spec in (FilterSpec("random", 0.2, r_lt=0.2), make_filter(q, "correlated", 0.05, a),
                 make_filter(q, "anticorrelated", 0.05, a)):
        f = fs.extract(q, spec)
        cells = np.argsort(((a["cell_centroids"] - q) ** 2).sum(1))[:3]
        in_nb = np.isin(a["cell_id"], cells)
        m = spec.mask(a["r"], a["cluster_id"])
        assert f.est_sel == pytest.approx(m.mean(), abs=2e-3)
        assert f.local_rate == pytest.approx(m[in_nb].mean(), abs=2e-3)
        assert f.extract_ms < 50


def test_correlation_ratio_direction(world):
    x, a = world
    fs = FeatureStore(a, neighbourhood_cells=3)
    q = x[7]
    hi = fs.extract(q, make_filter(q, "correlated", 0.05, a)).corr_ratio
    lo = fs.extract(q, make_filter(q, "anticorrelated", 0.05, a)).corr_ratio
    mid = fs.extract(q, FilterSpec("random", 0.05, r_lt=0.05)).corr_ratio
    assert hi > mid > lo
    assert mid == pytest.approx(1.0, abs=0.35)


# ------------------------------------------------------------------ labels / oracle
def test_make_label_rules():
    pref = ["P1_exact", "P2_hnsw", "P3_ivfflat"]
    lat = {"P1_exact": 10.0, "P2_hnsw": 2.0, "P3_ivfflat": 2.05}
    ok = {"P1_exact": True, "P2_hnsw": True, "P3_ivfflat": True}
    assert make_label(lat, ok, 0.05, pref)[0] == "P2_hnsw"
    lat2 = {"P1_exact": 2.06, "P2_hnsw": 2.0, "P3_ivfflat": 5.0}
    assert make_label(lat2, ok, 0.05, pref)[0] == "P1_exact"       # tie -> preference
    assert make_label(lat2, ok, 0.0, pref)[0] == "P2_hnsw"
    ok_none_ann = {"P1_exact": True, "P2_hnsw": False, "P3_ivfflat": False}
    assert make_label(lat, ok_none_ann, 0.05, pref)[0] == "P1_exact"
    assert make_label(lat, dict.fromkeys(pref, False), 0.05, pref)[0] == "P1_exact"


def test_oracle_choices():
    df = pd.DataFrame({"median_ms__P1_exact": [5, 5], "median_ms__P2_hnsw": [1, 1], "median_ms__P3_ivfflat": [2, 2],
                       "ok__P1_exact": [True, True], "ok__P2_hnsw": [True, False], "ok__P3_ivfflat": [True, True]})
    assert oracle_choices(df) == ["P2_hnsw", "P3_ivfflat"]


# ------------------------------------------------------------------ selector inference
def test_fast_tree_matches_sklearn_and_explains():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(500, 3))
    y = np.where(X[:, 0] > 0, "P2_hnsw", np.where(X[:, 1] > 0, "P1_exact", "P3_ivfflat"))
    clf = DecisionTreeClassifier(max_depth=4, random_state=0).fit(X, y)
    ft = FastTree(clf, ["a", "b", "c"])
    assert all(ft.predict_one(x) == p for x, p in zip(X, clf.predict(X)))
    path = decision_path(ft, X[0])
    assert path[-1]["leaf"] and path[-1]["prediction"] == clf.predict(X[:1])[0]


# ------------------------------------------------------------------ plans / configs
def _plan(index_name=None, relation="items_hnsw"):
    scan = {"Node Type": "Index Scan" if index_name else "Seq Scan", "Relation Name": relation}
    if index_name:
        scan["Index Name"] = index_name
    return [{"Plan": {"Node Type": "Sort", "Shared Hit Blocks": 5, "Shared Read Blocks": 1,
                      "Plans": [{"Node Type": "Limit", "Plans": [scan]}]}, "Execution Time": 1.5}]


def test_parse_plan_validates_access_path():
    s = hnsw(40, 20000)
    assert parse_plan(_plan("items_hnsw_embedding_hnsw"), s).valid
    assert not parse_plan(_plan(None), s).valid
    ex = Strategy("P1_exact", "items_exact", (), "exact")
    assert parse_plan(_plan("items_exact_r_btree", "items_exact"), ex).valid
    assert classify_path({"items_default_embedding_ivf"}) == "ivfflat"


def test_tuning_grid_skips_invalid_combinations():
    cfg = {"tuning": {"hnsw_grid": {"ef_search": [40], "max_scan_tuples": [20000]},
                      "ivfflat_grid": {"probes": [10, 250], "max_probes": [100, 500]}}}
    ids = [s.config_id for s in tuning_grid(cfg)]
    assert not any("probes=250,max_probes=100" in i for i in ids)
    assert len(ids) == 1 + 3
    assert len(set(ids)) == len(ids)


def test_strategy_order_rotates():
    s = [ivfflat(1, 1), hnsw(1, 1), Strategy("P1_exact", "items_exact")]
    firsts = {strategy_order(s, i)[0].name for i in range(6)}
    assert len(firsts) == 3
