-- Reload every benchmark table and index into memory after a container or host restart.
--
-- The benchmark protocol is warm-cache: all timings assume data and indexes are already cached.
-- After a restart the cache is empty, so the first queries would be slower than the published
-- numbers. Pass 1 ('read') pulls the files into the OS page cache; pass 2 (default 'buffer' mode)
-- loads them into shared_buffers. This is the procedure used to resume the main benchmark after
-- the 2026-12-18 host reboot (results.md §5.4).
--
-- Run: docker exec -i fvs-postgres psql -U postgres -d vectors < docker/prewarm.sql
--  or: powershell -File scripts\db.ps1 prewarm

CREATE EXTENSION IF NOT EXISTS pg_prewarm;

\echo 'pass 1/2: OS page cache'
SELECT c.relname AS relation, pg_prewarm(c.oid::regclass, 'read') AS blocks
FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
WHERE n.nspname = 'public' AND c.relkind IN ('r', 'i') AND c.relname LIKE 'items\_%'
ORDER BY 1;

\echo 'pass 2/2: shared_buffers'
SELECT c.relname AS relation, pg_prewarm(c.oid::regclass) AS blocks
FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
WHERE n.nspname = 'public' AND c.relkind IN ('r', 'i') AND c.relname LIKE 'items\_%'
ORDER BY 1;
