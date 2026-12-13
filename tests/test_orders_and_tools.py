"""Unit tests for order database initialization, health checks, and order lookup tool."""

from __future__ import annotations

from pathlib import Path

import pytest
from src.exceptions import OrderDatabaseError
from src.order_db import check_orders_db_health, init_orders_db
from src.tools import find_order_status, mask_customer_name


def test_init_orders_db_is_idempotent_and_healthy(tmp_path: Path) -> None:
    db_path = tmp_path / "nested" / "orders.db"
    init_orders_db(db_path=db_path, seed=True)
    assert check_orders_db_health(db_path) == 4

    # Re-running should keep exact 4 seeded records without duplicates
    init_orders_db(db_path=db_path, seed=True)
    assert check_orders_db_health(db_path) == 4


def test_check_orders_db_health_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(OrderDatabaseError):
        check_orders_db_health(tmp_path / "missing.db")


def test_find_order_status_existing_order_normalizes_and_masks_pii(tmp_path: Path) -> None:
    db_path = init_orders_db(db_path=tmp_path / "orders.db", seed=True)

    result = find_order_status("  ord-1001 \n", db_path=db_path)
    assert result["found"] is True
    assert result["order_id"] == "ORD-1001"
    assert result["customer_name"] == "Jan N."
    assert result["product_name"] == "Sluchátka SoundMax Pro X200"
    assert result["status"] == "expedováno"
    assert result["order_date"] == "2026-09-10"


def test_find_order_status_non_existent_order(tmp_path: Path) -> None:
    db_path = init_orders_db(db_path=tmp_path / "orders.db", seed=True)

    result = find_order_status("ORD-9999", db_path=db_path)
    assert result["found"] is False
    assert result["order_id"] == "ORD-9999"
    assert "not found" in result["message"]


@pytest.mark.parametrize(
    "bad_input",
    [
        "",
        "   ",
        "1234",
        "ORD-1",
        "ORD-1001; DROP TABLE orders;",
        "X" * 64,
    ],
)
def test_find_order_status_invalid_inputs_rejected(tmp_path: Path, bad_input: str) -> None:
    db_path = init_orders_db(db_path=tmp_path / "orders.db", seed=True)
    result = find_order_status(bad_input, db_path=db_path)
    assert result["found"] is False
    assert result["error"] == "invalid_order_id"


def test_find_order_status_corrupted_db_raises_domain_error(tmp_path: Path) -> None:
    bad_db = tmp_path / "not_a_db.db"
    bad_db.write_text("not sqlite content", encoding="utf-8")

    with pytest.raises(OrderDatabaseError):
        find_order_status("ORD-1001", db_path=bad_db)


def test_mask_customer_name_variants() -> None:
    assert mask_customer_name("Petra Svobodová") == "Petra S."
    assert mask_customer_name("Single") == "Single"
    assert mask_customer_name("") == ""
