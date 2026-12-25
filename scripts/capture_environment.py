"""Write results/metadata/environment.json: hardware, OS, Docker, PostgreSQL, pgvector, packages."""
import _bootstrap  # noqa: F401

import json
import platform
import subprocess
import sys
from importlib import metadata

from src.common import RESULTS_META, now_iso, write_json
from src.database.connection import connect


def run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"unavailable: {e}"


def ps(cmd: str) -> str:
    return run(["powershell", "-NoProfile", "-Command", cmd])


def main():
    env = {
        "captured": now_iso(),
        "os": platform.platform(),
        "python": sys.version,
        "cpu": ps("(Get-CimInstance Win32_Processor).Name"),
        "logical_cores": ps("(Get-CimInstance Win32_Processor).NumberOfLogicalProcessors"),
        "ram_gb": ps("[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB,1)"),
        "storage": ps("Get-PhysicalDisk | Select FriendlyName,MediaType,BusType,Size | ConvertTo-Json -Compress"),
        "drive_D_free_gb": ps("[math]::Round((Get-PSDrive D).Free/1GB,1)"),
        "wsl_version": run(["wsl", "--version"]).replace("\x00", ""),
        "wslconfig": ps("Get-Content $env:USERPROFILE\\.wslconfig -Raw"),
        "docker_version": run(["docker", "version", "--format", "{{.Server.Version}}"]),
        "docker_resources": run(["docker", "info", "--format", "mem_bytes={{.MemTotal}} cpus={{.NCPU}}"]),
        "docker_image": run(["docker", "inspect", "fvs-postgres", "--format", "{{.Config.Image}}"]),
        "container_shm_bytes": run(["docker", "inspect", "fvs-postgres", "--format", "{{.HostConfig.ShmSize}}"]),
        "packages": {d.metadata["Name"]: d.version for d in metadata.distributions()},
    }
    with connect(autocommit=True) as conn:
        conn.execute("LOAD 'vector'")   # hnsw.* / ivfflat.* GUCs exist only once the library is loaded
        env["postgres_version"] = conn.execute("SELECT version()").fetchone()[0]
        env["pgvector_version"] = conn.execute(
            "SELECT extversion FROM pg_extension WHERE extname='vector'").fetchone()[0]
        names = ["shared_buffers", "effective_cache_size", "work_mem", "maintenance_work_mem", "jit",
                 "max_parallel_workers_per_gather", "max_parallel_workers", "max_parallel_maintenance_workers",
                 "random_page_cost", "hnsw.ef_search", "hnsw.iterative_scan", "hnsw.max_scan_tuples",
                 "hnsw.scan_mem_multiplier", "ivfflat.probes", "ivfflat.iterative_scan", "ivfflat.max_probes"]
        env["postgres_settings"] = {n: conn.execute(f"SHOW {n}").fetchone()[0] for n in names}
    write_json(RESULTS_META / "environment.json", env)
    print(json.dumps({k: v for k, v in env.items() if k != "packages"}, indent=2)[:3000])


if __name__ == "__main__":
    main()
