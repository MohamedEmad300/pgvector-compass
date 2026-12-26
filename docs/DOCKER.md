# Running the database in Docker

The benchmark database runs as one Docker container: PostgreSQL 17.8 with pgvector 0.8.1. This page
explains every setting in `docker-compose.yml` and why it is there. It also covers where the data lives,
day-to-day commands, recovery after a restart, and the problems we actually hit.

Quick reference:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\db.ps1 up        # start Docker if needed, start DB, wait, prewarm
powershell -ExecutionPolicy Bypass -File scripts\db.ps1 status    # versions, settings, row counts, size
powershell -ExecutionPolicy Bypass -File scripts\db.ps1 prewarm   # reload caches (after any restart)
powershell -ExecutionPolicy Bypass -File scripts\db.ps1 psql      # interactive SQL shell
powershell -ExecutionPolicy Bypass -File scripts\db.ps1 logs      # last 100 server log lines
powershell -ExecutionPolicy Bypass -File scripts\db.ps1 stop      # stop; data is kept
```

---

## 1. The container at a glance

| Item | Value | Why |
|---|---|---|
| Image | `pgvector/pgvector:0.8.1-pg17` (exact tag, never `latest`) | Results are version-specific. pgvector 0.8 introduced the iterative index scans this project depends on. |
| Container name | `fvs-postgres` | Fixed, so scripts and `docker exec` can target it. |
| Port | host `5433` → container `5432` | Avoids clashing with a locally installed PostgreSQL on 5432. `config/database.yaml` points at 5433. |
| Credentials | `postgres` / `postgres`, database `vectors` | Local-only research container, never exposed beyond `localhost`. **Change these before running it anywhere shared.** |
| Data | named volume `pgdata` (shown by Docker as `advanceddatabaseproject_pgdata`) | See §3. |
| Health check | `pg_isready` every 5 s, 20 retries | `docker compose up --wait` and the pipeline wait until the server really accepts connections. |

Size on disk: the database is about **5 GB**: 4 tables × 585 MB heap, plus HNSW indexes of 820 MB each,
IVFFlat indexes of 550 MB each, and B-trees. The volume, including WAL, is about **10 GB**.

---

## 2. Every server setting, and why

Settings are passed as `-c` flags in `docker-compose.yml`, so they are versioned with the code and
recorded in `results/metadata/environment.json`.

| Setting | Value | Why |
|---|---|---|
| `shm_size` (container) | `4gb` | Docker gives containers only 64 MB of `/dev/shm`. Parallel HNSW builds put `maintenance_work_mem` in shared memory, so with the default the build fails or falls back to a very slow serial build. With 4 GB, each HNSW index builds in **55 s**. |
| `shared_buffers` | `3GB` | PostgreSQL's own cache. Large enough to hold the hot indexes. Lowered from 5 GB after host memory pressure stopped the first tuning run (README, "Recorded deviations"). |
| `effective_cache_size` | `6GB` | Tells the planner how much the OS cache plus shared buffers can hold, so it costs index scans realistically. It allocates nothing. |
| `maintenance_work_mem` | `1GB` | Memory for index builds and `VACUUM`. Indexes were built with 3 GB (recorded in `index_config.json`) and it was lowered afterwards with the memory reconfiguration. |
| `work_mem` | `64MB` | Per-sort memory. Exact search sorts up to 500 000 filtered rows by distance, and this keeps those sorts in memory. |
| `max_worker_processes` / `max_parallel_workers` | `16` / `12` | Allows parallel query and parallel index builds within the VM's 12 CPUs. |
| `max_parallel_maintenance_workers` | `7` | Parallel HNSW and IVFFlat index builds. |
| `max_parallel_workers_per_gather` | `4` | **Pinned** so the exact strategy's parallel plans are reproducible. It is visible in the plans as `Gather Merge` at ≥ 5% selectivity. |
| `jit` | `off` | JIT compilation adds variable start-up time to short queries. With latencies of 1–3 ms, JIT would be measurement noise. |
| `random_page_cost` | `1.1` | NVMe SSD plus warm cache: random reads are almost as cheap as sequential ones. The default of 4.0 assumes spinning disks. |
| `max_wal_size` / `checkpoint_timeout` | `8GB` / `30min` | Bulk loading 4 million rows and building indexes would otherwise trigger frequent checkpoints. |
| `track_io_timing` | `on` | Adds I/O timing to `EXPLAIN (ANALYZE, BUFFERS)`, used to confirm the benchmark ran warm (near-zero `shared_read`). |

Settings **not** made global on purpose: `hnsw.ef_search`, `hnsw.iterative_scan`, `ivfflat.probes` and the
other ANN settings stay at their defaults. Each strategy applies its own values with `SET LOCAL` inside
its transaction (`src/benchmark/configurations.py`). The PostgreSQL-default baselines therefore really do
run with defaults.

To check the live values:

```powershell
powershell -File scripts\db.ps1 status
# or, for any setting:
docker exec fvs-postgres psql -U postgres -d vectors -c "SHOW shared_buffers;"
```

---

## 3. Where the data lives (and why not in the project folder)

- PostgreSQL's data directory is a **named Docker volume**, not a bind mount of a Windows folder.
- On Windows, Docker Desktop runs containers inside a WSL2 virtual machine. A bind-mounted Windows path is
  reached over a file-sharing bridge (9P) and is many times slower for database I/O. Index builds and the
  benchmark would be measuring that bridge instead of PostgreSQL.
- Named volumes live inside Docker Desktop's virtual disk. On this machine it is
  `D:\Docker\wsl\disk\docker_data.vhdx`, so the database uses D:, not C:.

### WSL2 memory and swap

The VM's resources come from `%USERPROFILE%\.wslconfig`:

```ini
[wsl2]
memory=10GB        # cap for the whole VM (Docker + PostgreSQL); host has 24 GB
processors=12
swap=16GB
swapFile=D:\\WSL\\swap.vhdx
```

- After editing it, run `wsl --shutdown` and restart Docker Desktop.
- The 10 GB cap and the 3 GB `shared_buffers` were chosen together: the first configuration (14 GB VM,
  5 GB buffers) let host memory pressure stop the run.
- The file is outside the repository on purpose, because it is machine-specific.

---

## 4. Lifecycle

| Task | Command | Notes |
|---|---|---|
| Start (fresh clone) | `docker compose up -d --wait`, then `scripts\db.ps1 prewarm`, or just `scripts\db.ps1 up` | First start creates the empty volume. Then run the pipeline (`run_pipeline.ps1`) to load data and build indexes. |
| Start (existing data) | `scripts\db.ps1 up` | Data and indexes persist in the volume. |
| Stop | `scripts\db.ps1 stop` (or `docker compose stop`) | Keeps all data. |
| Remove container, keep data | `docker compose down` | The volume survives. `up` recreates the container. |
| Status / versions / counts | `scripts\db.ps1 status` | |
| SQL shell | `scripts\db.ps1 psql` | |

### After any restart: prewarm

- **Why:** the benchmark is warm-cache by design. After Docker or the host restarts, shared buffers and
  the VM's page cache are empty, so the first queries run slower than the published numbers.
- **What prewarm does:** `docker/prewarm.sql` loads all 16 `items_*` tables and indexes, first into the
  OS cache and then into shared buffers. It takes about 30–60 s.
- **When it was used:** it is exactly what was done when the host rebooted mid-benchmark on 2026-12-18.
  The before/after comparison is in `results.md` §5.4.
- `scripts\db.ps1 up` runs prewarm automatically.

### Reset (destructive)

There is deliberately no script command for this. To wipe the database and start over:

```powershell
docker compose down -v      # -v DELETES the pgdata volume: ~5 GB of data and indexes
```

Then re-run the full pipeline. Loading the data and building the indexes takes a few minutes. Re-running
the whole benchmark takes about 4.5 hours on this machine.

---

## 5. Troubleshooting (problems we actually hit)

| Symptom | Cause | Fix |
|---|---|---|
| `failed to connect to the docker API at npipe:////./pipe/dockerDesktopLinuxEngine` | Docker Desktop is not running, typically after a host reboot. | `scripts\db.ps1 up` starts it. On this machine it is installed at `D:\Docker\app\Docker Desktop.exe`. |
| Benchmark or demo suddenly slower after a restart | Cold cache | `scripts\db.ps1 prewarm` |
| Container or pipeline killed, Windows sluggish | Host memory pressure (VM memory + host apps exceed RAM) | Lower `memory=` in `.wslconfig` and/or `shared_buffers`; keep swap on D:. See §3. |
| HNSW build very slow, or error about shared memory / `/dev/shm` | `shm_size` too small for parallel builds | Keep `shm_size: 4gb`. Check with `docker exec fvs-postgres df -h /dev/shm`. |
| `hnsw.*` settings "unrecognized" in a fresh session | pgvector settings exist only once the library is loaded | Run `LOAD 'vector';` first (as `scripts/capture_environment.py` does), or use any vector query. |
| `port is already allocated` on 5433 | Another container or service uses the port | Stop it, or change the host port in `docker-compose.yml` **and** `config/database.yaml`. |
| Plans differ from the paper (for example no `Gather Merge`) | Parallel settings changed | Compare `SHOW max_parallel_workers_per_gather;` with §2. |

---

## 6. Reproducibility notes

- The image tag is pinned, and all server flags live in `docker-compose.yml`.
  `scripts/capture_environment.py` records the Docker version, VM resources, `/dev/shm` size and every
  relevant setting in `results/metadata/environment.json`.
- Measurements were taken through the host→VM port forward (`localhost:5433`). Every client-side latency
  therefore includes that round trip, which is listed as a limitation in `results.md` §11.
- On Linux there is no VM layer: the same `docker-compose.yml` works as is, and `.wslconfig` does not
  apply. Absolute latencies will differ.
