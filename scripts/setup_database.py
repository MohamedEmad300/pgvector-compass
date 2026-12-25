"""Create the pgvector extension and verify the server is reachable.

Usage: python scripts/setup_database.py
"""
import _bootstrap  # noqa: F401

from src.database.connection import connect, health_check

with connect(autocommit=True, vector=False) as conn:
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
print(health_check())
