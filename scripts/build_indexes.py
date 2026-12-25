"""Build primary keys, B-trees, IVFFlat and HNSW indexes; ANALYZE; record build time and sizes.

Usage: python scripts/build_indexes.py [--only items_hnsw ...]
"""
import _bootstrap  # noqa: F401

import argparse
import time

from src.common import RESULTS_META, load_config, now_iso, read_json, write_json
from src.database.connection import connect
from src.database.schema import TABLES, index_statements


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="only these tables")
    args = ap.parse_args()
    cfg = load_config()
    out_path = RESULTS_META / "index_config.json"
    meta = read_json(out_path) if out_path.exists() else {"indexes": {}}

    with connect(autocommit=True) as conn:
        settings = {k: conn.execute(f"SHOW {k}").fetchone()[0] for k in
                    ("maintenance_work_mem", "max_parallel_maintenance_workers", "shared_buffers")}
        existing = {r[0] for r in conn.execute("SELECT indexname FROM pg_indexes WHERE tablename LIKE 'items_%'")}
        for table, name, sql in index_statements(cfg):
            if args.only and table not in args.only:
                continue
            if name in existing:
                print(f"skip {name} (exists)")
                continue
            print(f"building {name} ...", flush=True)
            t0 = time.time()
            conn.execute(sql)
            dt = time.time() - t0
            size = conn.execute("SELECT pg_relation_size(%s::regclass)", (name,)).fetchone()[0]
            meta["indexes"][name] = {"table": table, "sql": sql, "build_seconds": round(dt, 2),
                                     "size_bytes": size, "built": now_iso()}
            print(f"  {dt:.1f}s, {size / 2**20:.0f} MiB", flush=True)
            write_json(out_path, meta)

        # Better selectivity estimates for cluster_id IN (...) (review: default target 100 is crude)
        for t in ("items_exact", "items_default"):
            conn.execute(f"ALTER TABLE {t} ALTER COLUMN cluster_id SET STATISTICS 1000")
            conn.execute(f"ALTER TABLE {t} ALTER COLUMN r SET STATISTICS 1000")
        for t in TABLES:
            conn.execute(f"VACUUM ANALYZE {t}")
        meta["tables"] = {t: {"heap_bytes": conn.execute("SELECT pg_relation_size(%s::regclass)", (t,)).fetchone()[0],
                              "total_bytes": conn.execute("SELECT pg_total_relation_size(%s::regclass)", (t,)).fetchone()[0]}
                          for t in TABLES}
    meta.update({"hnsw": cfg["indexes"]["hnsw"], "ivfflat": cfg["indexes"]["ivfflat"],
                 "build_settings": settings, "analyzed": now_iso()})
    write_json(out_path, meta)
    print("done ->", out_path)


if __name__ == "__main__":
    main()
