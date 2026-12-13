"""Validated tool implementations and provider-agnostic tool schemas for the agent."""

from __future__ import annotations

import re
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any, Final

from pydantic import BaseModel, ConfigDict, Field

from src.config import get_settings
from src.exceptions import OrderDatabaseError

ORDER_ID_PATTERN: Final[re.Pattern[str]] = re.compile(r"^[A-Z]{2,5}-\d{3,10}$")


class OrderStatusToolArgs(BaseModel):
    """Strict input validation schema for find_order_status."""

    model_config = ConfigDict(extra="forbid")
    order_id: str = Field(min_length=1, max_length=32)


class KnowledgeSearchToolArgs(BaseModel):
    """Strict input validation schema for search_knowledge_base."""

    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=500)


def mask_customer_name(full_name: str) -> str:
    """Mask last name to limit PII exposure in tool outputs (e.g., 'Jan Novák' -> 'Jan N.')."""
    parts = full_name.strip().split()
    if len(parts) <= 1:
        return parts[0] if parts else ""
    first = parts[0]
    surname_initial = parts[-1][0]
    return f"{first} {surname_initial}."


def find_order_status(order_id: str, db_path: Path | None = None) -> dict[str, Any]:
    """Look up an order by normalized ID in SQLite using parameterized queries."""
    if not isinstance(order_id, str):
        return {
            "found": False,
            "error": "invalid_order_id",
            "message": "Invalid order ID format. Expected format like 'ORD-1001'.",
        }

    normalized = order_id.strip().upper()
    if not normalized or len(normalized) > 32 or not ORDER_ID_PATTERN.match(normalized):
        return {
            "found": False,
            "error": "invalid_order_id",
            "message": "Invalid order ID format. Expected format like 'ORD-1001'.",
        }

    target_db = db_path or get_settings().orders_db_path
    try:
        with closing(sqlite3.connect(target_db, timeout=5.0)) as conn:
            row = conn.execute(
                (
                    "SELECT id, customer_name, product_name, status, order_date "
                    "FROM orders WHERE id = ?"
                ),
                (normalized,),
            ).fetchone()
    except sqlite3.Error as exc:
        raise OrderDatabaseError(f"Failed to query order '{normalized}': {exc}") from exc

    if row is None:
        return {
            "found": False,
            "order_id": normalized,
            "message": f"Order with ID '{normalized}' was not found.",
        }

    return {
        "found": True,
        "order_id": str(row[0]),
        "customer_name": mask_customer_name(str(row[1])),
        "product_name": str(row[2]),
        "status": str(row[3]),
        "order_date": str(row[4]),
    }


ORDER_TOOL_SCHEMA: Final[dict[str, Any]] = {
    "type": "function",
    "function": {
        "name": "find_order_status",
        "description": (
            "Zjistí aktuální stav konkrétní objednávky podle jejího ID. "
            "Použij tento nástroj vždy, když se zákazník ptá na stav, doručení nebo "
            "detaily své objednávky a uvede ID objednávky (např. ORD-1001)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {
                    "type": "string",
                    "description": "ID objednávky ve formátu např. 'ORD-1001'.",
                }
            },
            "required": ["order_id"],
            "additionalProperties": False,
        },
    },
}

KNOWLEDGE_SEARCH_TOOL_SCHEMA: Final[dict[str, Any]] = {
    "type": "function",
    "function": {
        "name": "search_knowledge_base",
        "description": (
            "Vyhledá informace o produktech e-shopu (specifikace, baterie, cena) a "
            "pravidlech (reklamace, vrácení zboží do 14 dnů, doručení) ve znalostní databázi."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Vyhledávací dotaz v češtině nebo angličtině.",
                }
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
}

AGENT_TOOLS: Final[list[dict[str, Any]]] = [
    ORDER_TOOL_SCHEMA,
    KNOWLEDGE_SEARCH_TOOL_SCHEMA,
]

# Legacy aliases
Tools = AGENT_TOOLS
Available_Tools = {
    "find_order_status": find_order_status,
}
