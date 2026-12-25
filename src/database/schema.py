"""Table layout (review fix #3).

Four physically identical tables so that each strategy's access path can be forced *by
construction* rather than by planner toggles:

  items_exact    B-trees on filter columns only, no ANN index      -> P1 exact
  items_hnsw     HNSW index only (no B-trees to tempt the planner) -> P2 HNSW
  items_ivf      IVFFlat index only                                -> P3 IVFFlat
  items_default  B-trees + HNSW + IVFFlat                          -> PostgreSQL-default baselines
"""
from __future__ import annotations

TABLES = ["items_exact", "items_hnsw", "items_ivf", "items_default"]

HNSW_INDEX = {"items_hnsw": "items_hnsw_embedding_hnsw", "items_default": "items_default_embedding_hnsw"}
IVF_INDEX = {"items_ivf": "items_ivf_embedding_ivf", "items_default": "items_default_embedding_ivf"}
BTREE_TABLES = ["items_exact", "items_default"]

ANN_INDEX_NAMES = set(HNSW_INDEX.values()) | set(IVF_INDEX.values())


def create_base_table_sql(table: str, dim: int) -> str:
    # Primary key is added after loading (faster bulk load).
    return f"""
    DROP TABLE IF EXISTS {table};
    CREATE TABLE {table} (
        id          integer NOT NULL,
        embedding   vector({dim}) NOT NULL,
        r           real NOT NULL,       -- uniform [0,1): random / uncorrelated filter
        cluster_id  smallint NOT NULL    -- k-means(1000) cluster: correlated filters
    );
    ALTER TABLE {table} ALTER COLUMN embedding SET STORAGE PLAIN;
    """


def index_statements(cfg: dict) -> list[tuple[str, str, str]]:
    """(table, index_name, sql) in build order."""
    m = cfg["indexes"]["hnsw"]["m"]
    efc = cfg["indexes"]["hnsw"]["ef_construction"]
    lists = cfg["indexes"]["ivfflat"]["lists"]
    out: list[tuple[str, str, str]] = []
    for t in TABLES:
        out.append((t, f"{t}_pkey", f"ALTER TABLE {t} ADD CONSTRAINT {t}_pkey PRIMARY KEY (id)"))
    for t in BTREE_TABLES:
        out.append((t, f"{t}_r_btree", f"CREATE INDEX {t}_r_btree ON {t} (r)"))
        out.append((t, f"{t}_cluster_btree", f"CREATE INDEX {t}_cluster_btree ON {t} (cluster_id)"))
    for t, name in IVF_INDEX.items():
        out.append((t, name, f"CREATE INDEX {name} ON {t} USING ivfflat (embedding vector_l2_ops) "
                             f"WITH (lists = {lists})"))
    for t, name in HNSW_INDEX.items():
        out.append((t, name, f"CREATE INDEX {name} ON {t} USING hnsw (embedding vector_l2_ops) "
                             f"WITH (m = {m}, ef_construction = {efc})"))
    return out
