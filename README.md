# pgvector-compass — Adaptive Execution Plan Selection for Filtered Vector Search in PostgreSQL

A workload-aware selector that chooses, per query, between three PostgreSQL + pgvector filtered
vector-search strategies — **P1 exact**, **P2 HNSW** and **P3 IVFFlat** (both with iterative scans) —
picking the lowest-latency strategy expected to meet **recall@10 ≥ 0.95**. Evaluated end-to-end
(feature extraction + inference + query) against PostgreSQL defaults, fixed strategies, tuned
heuristics and an oracle. Implementation of `Technical_Implementation_Plan.md`, including the fixes
from the feasibility review (see [Design decisions](#design-decisions-and-review-fixes)).

---

## Everything stays away from the C drive (in my case its the D drive to avoid breaking the system at scale):

| What | Where |
|---|---|
| Project, venv, dataset, results, models | `D:\Advanced Database project\` |
| pip cache, temp files, matplotlib cache | `.\.cache\` (set by `env.ps1` and `src/common.py`) |
| PostgreSQL data (named Docker volume) | inside Docker Desktop's data disk `D:\Docker\wsl\disk\docker_data.vhdx` |
| WSL2 swap file | `D:\WSL\swap.vhdx` (configured in `%USERPROFILE%\.wslconfig`) |

The only file written on C: is the small `%USERPROFILE%\.wslconfig` (memory 10 GB, 12 CPUs,
swap 16 GB on D:). Remove it to restore WSL defaults.

## Prerequisites

* Docker Desktop (WSL2 engine) — disk image location on D: (already the case here).
* Python 3.11+ (tested with 3.12.10).
* ~8 GB free on D: (dataset 0.5 GB, database ~6 GB).

## Quick start

```powershell
cd "D:\Advanced Database project"
. .\env.ps1                                     # caches/temp -> D:
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt     # or requirements.lock.txt for exact pins
curl.exe -L -o data\raw\sift-128-euclidean.hdf5 http://ann-benchmarks.com/sift-128-euclidean.hdf5
docker compose up -d --wait

powershell -ExecutionPolicy Bypass -File .\run_pipeline.ps1           # full reproduction (resumable)
#   -From tuning   skip setup/load/index steps
#   -From main     skip tuning too (requires results\metadata\ann_config.json)
```

Launch the dashboard:

```powershell
.\.venv\Scripts\python.exe -m src.demo.demo_queries      # pre-flight: DB health, model, live checks
.\.venv\Scripts\streamlit.exe run src\demo\app.py         # http://localhost:8501
```

Tests: `.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider tests` (DB tests auto-skip if the DB is down).

### Database container

Day-to-day control of the PostgreSQL container (start, prewarm, status, stop):

```powershell
powershell -ExecutionPolicy Bypass -File scripts\db.ps1 up        # start Docker if needed + DB + warm cache
powershell -ExecutionPolicy Bypass -File scripts\db.ps1 status    # versions, settings, row counts, size
```

After any Docker or host restart, run `scripts\db.ps1 prewarm` (or `up`) before measuring or demoing.
The benchmark assumes a warm cache. [docs/DOCKER.md](docs/DOCKER.md) explains every setting in the Compose
file, where the data lives, WSL2 memory and swap, and troubleshooting.

## Pipeline steps

| Step | Command | Produces |
|---|---|---|
| Database init | `scripts/setup_database.py` | `vector` extension |
| Data + workload | `scripts/load_data.py` | 4 tables × 1M rows, `attributes.npz`, `instances.parquet`, `dataset_metadata.json`, `workload_config.json` |
| Indexes | `scripts/build_indexes.py` | PK, B-trees, IVFFlat (lists=1000), HNSW (m=16, ef_c=64), `index_config.json` |
| Environment | `scripts/capture_environment.py` | `environment.json` |
| Smoke test | `run_benchmark.py --phase smoke` | `runs_smoke.csv` |
| ANN tuning | `run_benchmark.py --phase tuning` → `select_ann_config.py` | `tuning_summary.csv`, frozen `ann_config.json` |
| Main benchmark | `run_benchmark.py --phase main` (pilot: `--max-queries 10`) | `runs_main.csv`, `observations_main.csv` |
| Default baselines | `run_benchmark.py --phase defaults` | `runs_defaults.csv` (test queries) |
| Ground truth check | `scripts/validate_ground_truth.py` | `ground_truth_validation.json` |
| Selector | `scripts/train_selector.py` | `feature_dataset.parquet`, `cv_results.csv`, `selector.joblib`, `model_metadata.json` |
| Evaluation | `scripts/evaluate_selector.py --live` | `evaluation_metrics.json`, `eval_per_instance.csv`, `live_e2e.csv` |
| Figures | `scripts/generate_figures.py` | `artifacts/figures/*.png` |
| Inspect a phase | `scripts/summarize_runs.py --phase main` | `summary_<phase>.csv` |
| Paper tables | `scripts/paper_tables.py` | `results/processed/paper_tables.md` (all tables cited in `results.md`) |

All benchmark phases append to CSV after every instance and **resume** where they stopped.

## Output contract (plan §11)

| Artifact | Location |
|---|---|
| `environment.json`, `dataset_metadata.json`, `workload_config.json`, `index_config.json`, `ann_config.json`, `ground_truth_validation.json`, `model_metadata.json`, `evaluation_metrics.json` | `results/metadata/` |
| raw benchmark (per instance × strategy, and per repetition) | `results/raw/runs_<phase>.csv`, `results/raw/observations_<phase>.csv` |
| feature dataset | `data/processed/feature_dataset.parquet` |
| CV results, tuning and evaluation tables | `results/processed/` |
| figures | `artifacts/figures/` |
| demo model | `artifacts/models/selector.joblib` |

## Design decisions and review fixes

1. **Non-tautological local correlation.** The neighbourhood is the query's 4 nearest cells of an
   *independent* k-means (256 cells, seed 7). Correlated filters are built from a *different*
   k-means (1000 clusters, seed 42).
2. **Correlation is not a proxy for family.** A third family, **anti-correlated** (farthest clusters),
   makes the ratio span ≪1, ≈1 and ≫1. The default feature set excludes the family label;
   `evaluate_selector.py` runs a feature ablation (selectivity only / + correlation / + family).
3. **Four tables** (`items_exact`, `items_hnsw`, `items_ivf`, `items_default`) force each access path
   by construction. `items_default` carries all indexes so the PostgreSQL-default baselines are real
   planner choices. Every executed configuration's plan is validated from
   `EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON)`; wrong-path runs are marked `valid=False` and count as failures.
4. **Cheap features.** Features come from precomputed in-memory statistics (cluster sizes, a
   cell×cluster contingency table, per-cell histograms of `r`): ~0.02 ms per query, no DB round trip.
   Decision-tree inference walks the fitted arrays directly (µs instead of sklearn's ~0.1–0.5 ms
   validation overhead; predictions verified identical).
5. **ANN parameters are complete.** IVFFlat `lists=1000`; HNSW `m=16, ef_construction=64`;
   `hnsw.scan_mem_multiplier=2`; invalid grid points (`max_probes < probes`) are skipped.
   Relaxed-order results are re-sorted in an outer query.
6. **Docker/WSL.** `shm_size=4gb` and `maintenance_work_mem=3GB` (parallel HNSW build: 55 s, not hours);
   named volume (not a Windows bind mount); JIT off; `max_parallel_workers_per_gather=4` pinned.
7. **Timing hygiene.** `prepare_threshold=None` (no switch to generic plans after 5 runs); the
   instrumented EXPLAIN ANALYZE run is the warm-up and never a latency sample; 5 timed plain
   executions per (instance, strategy), each in its own transaction with `SET LOCAL`; strategy order
   rotated over all permutations; instance order shuffled; warm cache.
8. **Ties.** Primary recall is tie-aware (a hit is any returned row within the exact 10th distance);
   set-based recall is kept as a secondary column.

### Recorded deviations

* **Correlated filter selectivity.** Filters take whole clusters greedily, in distance order, inside a
  locality window, staying within +10% of the target. At 0.1% (1 000 rows vs clusters of 309–3 633
  rows) the deviation can reach about ±50% for some queries. Every instance records `actual_sel`,
  and per-level deviation is in `workload_config.json`.
* **Tuning subset reduced** from 24 to 12 training queries, and from 3 to 2 repetitions (plus
  warm-up). The first pass measured ~36 s per instance, because IVFFlat iterative scans on
  anti-correlated filters run up to `max_probes`. All families and selectivities are still covered.
  The aborted partial run is kept as `results/raw/aborted_*_tuning_24q.csv`.
* **Memory reconfiguration (2026-12-18).** The first tuning run was stopped by host memory
  pressure (24 GB machine; WSL capped at 14 GB with `shared_buffers=5GB`). It resumed with WSL
  capped at 10 GB, 16 GB of swap on D:, `shared_buffers=3GB` and `effective_cache_size=6GB`.
  Index builds had already finished under the earlier settings (`index_config.json`). The first
  48 tuning instances were measured under the old settings, so all tuning was re-run under the
  final settings.
* **Main benchmark interrupted by a host reboot (2026-12-18 06:22).** 5 400 of 7 200 instances
  had been measured. After restarting Docker, every `items_*` table and index was reloaded with
  `pg_prewarm` (OS cache, then shared buffers), so the resumed instances also ran on a warm cache.
  The run then resumed from the per-instance CSV. Logs from before the reboot are kept as
  `results/logs/*_part1_before_reboot.log`. Instance order is shuffled, so the post-reboot instances
  are spread across all families and selectivities.
* **Estimated selectivity** comes from the in-memory statistics summary. The PostgreSQL planner's
  estimate is recorded alongside it (`planner_est_rows`), and both errors are reported.
* **Composite vs live end-to-end latency.** The primary end-to-end latency is the sum of measured
  feature time, measured inference time and the benchmark's query median. `--live` additionally
  replays the deployable pipeline on every test instance, wall-clock timed (`live_e2e.csv`).

## Repository layout

```
config/            database.yaml, benchmark.yaml (frozen experiment config), demo.yaml
src/database/      connection (prepare_threshold=None), schema (4 tables, index DDL)
src/benchmark/     workload (queries, split, filters), configurations (strategies), query_runner
                   (execution, plan validation, resumable CSV), metrics (recall), results (recall join)
src/features/      FeatureStore (selectivity, local rate, correlation ratio)
src/selector/      dataset (labels), train (GroupKFold CV), predict (FastTree), explain (decision path)
src/evaluation/    baselines (threshold heuristics, oracle), report (metrics + bootstrap CIs)
src/demo/          service (live backend), app (Streamlit pages A–E), demo_queries (pre-flight)
scripts/           pipeline steps (see table above)
tests/             unit tests (synthetic) + DB integration tests
```
