from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Iterable

from .models import JoinRecord


class SQLiteBlockIndex:
    """Small DBMS-backed blocking/index prototype for AHR-Join.

    SQLite owns relation storage, B-tree block lookup, and query planning; chemistry scoring remains
    in the vectorized RDKit kernel. This is intentionally a portable first-class DBMS boundary,
    not a claim of a production columnar implementation.
    """

    def __init__(self, path: str | Path):
        self.path = str(path)

    def connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.path, timeout=30.0, check_same_thread=False)
        con.execute("PRAGMA query_only=ON")
        return con

    def build(self, records: Iterable[JoinRecord]) -> None:
        path = Path(self.path)
        if path.exists():
            path.unlink()
        con = sqlite3.connect(self.path)
        try:
            con.execute("PRAGMA journal_mode=WAL")
            con.execute("CREATE TABLE left_records (key TEXT PRIMARY KEY, block_key TEXT NOT NULL, representation TEXT NOT NULL)")
            rows = [
                (
                    r.key,
                    str(r.qualifiers.get("target", "*")),
                    r.representation,
                )
                for r in records
            ]
            con.executemany("INSERT INTO left_records VALUES (?,?,?)", rows)
            con.execute("CREATE INDEX idx_ahr_block ON left_records(block_key)")
            con.execute("ANALYZE")
            con.commit()
        finally:
            con.close()

    @staticmethod
    def query_block(con: sqlite3.Connection, block_key: str) -> list[tuple[str, str]]:
        return list(
            con.execute(
                "SELECT key, representation FROM left_records INDEXED BY idx_ahr_block WHERE block_key=? ORDER BY key",
                (str(block_key),),
            )
        )

    def explain_block_query(self, block_key: str) -> list[str]:
        con = self.connect()
        try:
            return [
                str(row[-1])
                for row in con.execute(
                    "EXPLAIN QUERY PLAN SELECT key, representation FROM left_records INDEXED BY idx_ahr_block WHERE block_key=?",
                    (str(block_key),),
                )
            ]
        finally:
            con.close()
