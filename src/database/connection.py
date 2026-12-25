"""Database connections.

prepare_threshold=None disables psycopg's automatic server-side prepared statements.
Without it the 6th execution of the same SQL switches to a prepared statement, which can
change the plan (generic plan) and the timing mid-way through the repetitions.
"""
from __future__ import annotations

import psycopg
from pgvector.psycopg import register_vector

from src.common import load_config


def conninfo() -> dict:
    c = load_config("database")
    return dict(host=c["host"], port=c["port"], dbname=c["dbname"], user=c["user"],
                password=c["password"], connect_timeout=c.get("connect_timeout", 5))


def connect(autocommit: bool = False, vector: bool = True) -> psycopg.Connection:
    conn = psycopg.connect(**conninfo(), autocommit=autocommit, prepare_threshold=None)
    if vector:
        register_vector(conn)
    return conn


def health_check() -> dict:
    """Returns server/extension versions, or raises."""
    with connect(autocommit=True) as conn:
        pg = conn.execute("SHOW server_version").fetchone()[0]
        ext = conn.execute("SELECT extversion FROM pg_extension WHERE extname='vector'").fetchone()
        tables = [r[0] for r in conn.execute(
            "SELECT tablename FROM pg_tables WHERE tablename LIKE 'items_%' ORDER BY 1").fetchall()]
    return {"postgres": pg, "pgvector": ext[0] if ext else None, "tables": tables}
