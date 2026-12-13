"""SQLite order database initialization and health checks."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Final

from src.config import get_settings
from src.exceptions import OrderDatabaseError

SAMPLE_ORDERS: Final[list[tuple[str, str, str, str, str]]] = [
    ("ORD-1001", "Jan Novák", "Sluchátka SoundMax Pro X200", "expedováno", "2026-09-10"),
    ("ORD-1002", "Petra Svobodová", "Notebook ProBook 15 R7", "zpracovává se", "2026-09-13"),
    ("ORD-1003", "Jan Novák", "Chytré hodinky FitPulse 4", "doručeno", "2026-09-05"),
    ("ORD-1004", "Tomáš Dvořák", "Notebook ProBook 15 R7", "zrušeno", "2026-09-08"),
]


def init_orders_db(db_path: Path | None = None, seed: bool = True) -> Path:
    """Create the orders schema and optionally seed sample order records."""
    target_path = db_path or get_settings().orders_db_path
    try:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(target_path, timeout=5.0)) as conn, conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS orders (
                    id TEXT PRIMARY KEY,
                    customer_name TEXT NOT NULL,
                    product_name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    order_date TEXT NOT NULL
                )
                """
            )
            if seed:
                conn.executemany(
                    "INSERT OR REPLACE INTO orders VALUES (?, ?, ?, ?, ?)",
                    SAMPLE_ORDERS,
                )
        return target_path
    except sqlite3.Error as exc:
        raise OrderDatabaseError(
            f"Failed to initialize orders DB at '{target_path}': {exc}"
        ) from exc


def check_orders_db_health(db_path: Path) -> int:
    """Verify the orders table is readable and return the current row count."""
    if not db_path.exists():
        raise OrderDatabaseError(f"Orders database file does not exist: '{db_path}'")
    try:
        with closing(sqlite3.connect(db_path, timeout=5.0)) as conn:
            row = conn.execute("SELECT COUNT(*) FROM orders").fetchone()
            return int(row[0]) if row is not None else 0
    except sqlite3.Error as exc:
        raise OrderDatabaseError(f"Orders database health check failed: {exc}") from exc


def create_orders_db(db_path: Path | None = None) -> Path:
    """Backwards-compatible wrapper around init_orders_db."""
    return init_orders_db(db_path=db_path, seed=True)


if __name__ == "__main__":
    created_path = init_orders_db()
    count = check_orders_db_health(created_path)
    print(f"Orders database initialized at {created_path} ({count} orders).")
