<#
.SYNOPSIS
  Day-to-day control of the benchmark database container (fvs-postgres).

.DESCRIPTION
  up       Start Docker Desktop if needed, start the container, wait until healthy, prewarm caches.
  prewarm  Reload all items_* tables and indexes into memory (docker/prewarm.sql).
  status   Container state, versions, key settings, table row counts and database size.
  psql     Open an interactive psql shell inside the container.
  logs     Show the last 100 PostgreSQL log lines.
  stop     Stop the container. Data is kept in the named volume.

  Deleting the data volume is deliberately NOT offered here; see docs/DOCKER.md ("Reset").

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\db.ps1 up
#>
param(
    [Parameter(Position = 0)]
    [ValidateSet("up", "prewarm", "status", "psql", "logs", "stop")]
    [string]$Command = "status"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Container = "fvs-postgres"
# Docker Desktop is installed on D: on this machine; fall back to the default location elsewhere.
$DesktopCandidates = @("D:\Docker\app\Docker Desktop.exe", "C:\Program Files\Docker\Docker\Docker Desktop.exe")

function Test-Engine {
    docker info *> $null
    return ($LASTEXITCODE -eq 0)
}

function Start-Engine {
    if (Test-Engine) { return }
    $exe = $DesktopCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
    if (-not $exe) { throw "Docker engine is not running and Docker Desktop was not found. Start it manually." }
    Write-Host "Starting Docker Desktop ($exe) ..."
    Start-Process $exe
    for ($i = 0; $i -lt 60; $i++) {
        Start-Sleep 5
        if (Test-Engine) { Write-Host "Docker engine is up."; return }
    }
    throw "Docker engine did not come up within 5 minutes."
}

function Invoke-Sql([string]$Sql) {
    docker exec $Container psql -U postgres -d vectors -qAtX -F " | " -c $Sql
}

function Invoke-Prewarm {
    Write-Host "Prewarming tables and indexes (about 30-60 s) ..."
    Get-Content (Join-Path $Root "docker\prewarm.sql") -Raw |
        docker exec -i $Container psql -U postgres -d vectors -q
    if ($LASTEXITCODE -ne 0) { throw "prewarm failed" }
}

Push-Location $Root
try {
    switch ($Command) {
        "up" {
            Start-Engine
            docker compose up -d --wait
            if ($LASTEXITCODE -ne 0) { throw "docker compose up failed" }
            Invoke-Prewarm
            Write-Host "Database ready on localhost:5433 (warm cache)."
        }
        "prewarm" { Invoke-Prewarm }
        "status" {
            if (-not (Test-Engine)) { Write-Host "Docker engine: NOT running"; break }
            docker ps -a --filter "name=$Container" --format "container: {{.Names}}  {{.Status}}  {{.Ports}}"
            $running = docker ps --filter "name=$Container" --filter "status=running" -q
            if (-not $running) { Write-Host "Container is not running. Use: scripts\db.ps1 up"; break }
            Invoke-Sql "SELECT 'postgres', split_part(version(), ' ', 2) UNION ALL SELECT 'pgvector', extversion FROM pg_extension WHERE extname = 'vector';"
            Invoke-Sql "SELECT name, current_setting(name) FROM pg_settings WHERE name IN ('shared_buffers','effective_cache_size','work_mem','maintenance_work_mem','max_parallel_workers_per_gather','jit') ORDER BY name;"
            # reltuples comes from ANALYZE and survives crash recovery (pg_stat counters do not)
            Invoke-Sql "SELECT relname || ' rows (planner est.)', to_char(reltuples, 'FM999,999,999') FROM pg_class WHERE relkind = 'r' AND relname LIKE 'items\_%' ORDER BY relname;"
            Invoke-Sql "SELECT 'database size', pg_size_pretty(pg_database_size('vectors'));"
        }
        "psql" { docker exec -it $Container psql -U postgres -d vectors }
        "logs" { docker logs --tail 100 $Container }
        "stop" { docker compose stop; Write-Host "Stopped. Data is kept in the named volume." }
    }
}
finally {
    Pop-Location
}
