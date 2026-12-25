"""Prepare attributes + workload and bulk-load SIFT1M into the four tables.

Steps
  1. Read SIFT1M (train = 1M base vectors, test = 10k query vectors).
  2. Generate r ~ U[0,1) (seeded), cluster_id = k-means(1000), cell_id = independent k-means(256).
  3. Select queries, split by query id, build all workload instances (actual selectivity recorded).
  4. COPY (binary) into items_exact, then clone into items_hnsw / items_ivf / items_default.

Usage: python scripts/load_data.py [--skip-db] [--recluster]
"""
import _bootstrap  # noqa: F401

import argparse
import hashlib
import time

import numpy as np
from sklearn.cluster import MiniBatchKMeans

from src.benchmark.workload import build_instances, dataset_path, load_test, load_train, select_queries
from src.common import DATA_PROC, RESULTS_META, load_config, now_iso, write_json
from src.database.connection import connect
from src.database.schema import TABLES, create_base_table_sql


def sha256(path, chunk=1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def kmeans(x, k, seed, batch):
    t = time.time()
    km = MiniBatchKMeans(n_clusters=k, random_state=seed, batch_size=batch, n_init=3,
                         max_iter=100, reassignment_ratio=0.01).fit(x)
    labels = km.predict(x)
    print(f"  k-means k={k}: {time.time() - t:.1f}s, cluster sizes min/median/max = "
          f"{np.bincount(labels).min()}/{int(np.median(np.bincount(labels)))}/{np.bincount(labels).max()}")
    return km.cluster_centers_.astype(np.float32), labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-db", action="store_true")
    ap.add_argument("--recluster", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    cc = cfg["clustering"]

    print("Reading dataset ...")
    train, test = load_train(cfg), load_test(cfg)
    n = len(train)
    write_json(RESULTS_META / "dataset_metadata.json", {
        "name": cfg["dataset"]["name"], "source": cfg["dataset"]["url"], "file": cfg["dataset"]["file"],
        "sha256": sha256(dataset_path(cfg)), "n_base": n, "n_test_vectors": len(test),
        "dim": int(train.shape[1]), "metric": "euclidean (l2, pgvector <->, vector_l2_ops)",
        "created": now_iso(),
    })

    attr_path = DATA_PROC / "attributes.npz"
    if attr_path.exists() and not args.recluster:
        print("Re-using", attr_path)
        attrs = dict(np.load(attr_path))
    else:
        rng = np.random.default_rng(cfg["seed"])
        r = rng.random(n, dtype=np.float32)
        print("Clustering ...")
        fc, cid = kmeans(train, cc["filter_clusters"], cc["filter_seed"], cc["kmeans_batch_size"])
        cellc, cell = kmeans(train, cc["cell_clusters"], cc["cell_seed"], cc["kmeans_batch_size"])
        attrs = {"r": r, "cluster_id": cid.astype(np.int16), "cell_id": cell.astype(np.int16),
                 "filter_centroids": fc, "cell_centroids": cellc,
                 "cluster_sizes": np.bincount(cid, minlength=cc["filter_clusters"]).astype(np.int64)}
        np.savez(attr_path, **attrs)

    print("Building workload ...")
    queries = select_queries(cfg, len(test))
    inst = build_instances(cfg, queries, test, attrs)
    inst.to_parquet(DATA_PROC / "instances.parquet", index=False)
    dev = inst.assign(rel_err=(inst.actual_sel - inst.target_sel) / inst.target_sel) \
              .groupby(["family", "target_sel"]).rel_err.agg(["mean", "min", "max"]).reset_index()
    write_json(RESULTS_META / "workload_config.json", {
        "seed": cfg["seed"], "families": cfg["workload"]["families"],
        "selectivities": cfg["workload"]["selectivities"], "k": cfg["workload"]["k"],
        "recall_target": cfg["workload"]["recall_target"], "clustering": cc,
        "filter_definitions": {
            "random": "r < s, r ~ U[0,1) float32 seeded",
            "correlated": "cluster_id IN nearest k-means(1000) clusters to the query, accumulated to ~s*N rows",
            "anticorrelated": "cluster_id IN farthest k-means(1000) clusters, accumulated to ~s*N rows",
            "neighbourhood": f"{cc['neighbourhood_cells']} nearest cells of independent k-means({cc['cell_clusters']})",
        },
        "n_queries": int(len(queries)), "n_instances": int(len(inst)),
        "train_query_ids": queries.loc[queries.split == "train", "query_id"].tolist(),
        "test_query_ids": queries.loc[queries.split == "test", "query_id"].tolist(),
        "tuning_query_ids": queries.loc[queries.tuning, "query_id"].tolist(),
        "selectivity_deviation": dev.to_dict(orient="records"),
        "created": now_iso(),
    })
    print(f"  {len(inst)} instances; selectivity deviation by family/target:\n{dev.to_string(index=False)}")

    if args.skip_db:
        return
    dim = train.shape[1]
    with connect(autocommit=True) as conn:
        for t in TABLES:
            conn.execute(create_base_table_sql(t, dim))
        print("COPY into items_exact ...")
        t0 = time.time()
        with conn.cursor() as cur:
            with cur.copy("COPY items_exact (id, embedding, r, cluster_id) FROM STDIN WITH (FORMAT BINARY)") as cp:
                cp.set_types(["int4", "vector", "float4", "int2"])
                for i in range(n):
                    cp.write_row((i, train[i], float(attrs["r"][i]), int(attrs["cluster_id"][i])))
        print(f"  {time.time() - t0:.1f}s")
        for t in TABLES[1:]:
            t0 = time.time()
            conn.execute(f"INSERT INTO {t} SELECT * FROM items_exact ORDER BY id")
            print(f"  cloned {t} in {time.time() - t0:.1f}s")
        counts = {t: conn.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in TABLES}
        print("Row counts:", counts)
        assert all(c == n for c in counts.values()), counts


if __name__ == "__main__":
    main()
