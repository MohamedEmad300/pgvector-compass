"""Integration tests against the running database (skipped if it is unreachable)."""
import numpy as np
import pytest

from src.benchmark import configurations as C
from src.benchmark.query_runner import explain_analyze, timed_execute
from src.benchmark.workload import FilterSpec

psycopg = pytest.importorskip("psycopg")


@pytest.fixture(scope="module")
def conn():
    from src.database.connection import connect
    try:
        c = connect(autocommit=True)
    except Exception:  # noqa: BLE001
        pytest.skip("database not reachable")
    if c.execute("SELECT count(*) FROM pg_indexes WHERE indexname LIKE '%embedding%'").fetchone()[0] < 4:
        pytest.skip("indexes not built")
    yield c
    c.close()


@pytest.fixture(scope="module")
def q(conn):
    return np.asarray(conn.execute("SELECT embedding FROM items_exact WHERE id = 123").fetchone()[0], np.float32)


@pytest.mark.parametrize("strategy", [C.exact(), C.hnsw(100, 20000), C.ivfflat(50, 500)],
                         ids=lambda s: s.name)
@pytest.mark.parametrize("spec", [FilterSpec("random", 0.05, r_lt=0.05),
                                  FilterSpec("correlated", 0.01, clusters=[0, 1, 2])], ids=["random", "cluster"])
def test_forced_access_path_is_used(conn, q, strategy, spec):
    info = explain_analyze(conn, strategy, spec, q, 10)
    assert info.valid, (info.path, info.index_names, info.node_types)


def test_settings_do_not_leak(conn, q):
    timed_execute(conn, C.hnsw(200, 40000), FilterSpec("random", 0.5, r_lt=0.5), q, 10)
    assert conn.execute("SHOW hnsw.ef_search").fetchone()[0] == "40"
    assert conn.execute("SHOW enable_seqscan").fetchone()[0] == "on"


def test_exact_is_sorted_and_filtered(conn, q):
    _, rows = timed_execute(conn, C.exact(), FilterSpec("random", 0.1, r_lt=0.1), q, 10)
    d = [r[1] for r in rows]
    assert d == sorted(d) and len(rows) == 10
    ids = [r[0] for r in rows]
    rs = conn.execute("SELECT max(r) FROM items_exact WHERE id = ANY(%s)", (ids,)).fetchone()[0]
    assert rs < 0.1
