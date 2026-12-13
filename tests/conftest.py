"""Shared deterministic fixtures for unit, integration, and API tests."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from src.config import Settings
from src.llm import LLMResponse

_TOPIC_KEYWORDS: list[tuple[str, ...]] = [
    ("soundmax", "sluchátk", "headphone", "anc", "bluetooth", "poslech", "x200"),
    ("probook", "notebook", "ryzen", "ssd", "ram", "displej", "váha", "laptop"),
    ("fitpulse", "hodink", "watch", "tep", "vodotěsn", "waterproof", "5 atm", "spánku"),
    ("reklamac", "warranty", "24 měsíců", "opravu", "výměnu", "prodejně"),
    ("vrácen", "vrátit", "14 dnů", "return", "nepoškozené", "udání důvodu"),
    ("stav objednávky", "sledovací", "expedic", "doručen", "delivery", "moje objednávky"),
]


class DeterministicTestEmbedder:
    """Fast deterministic embedder mapping known catalog domains to orthogonal unit vectors."""

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            lowered = text.lower()
            vec = [0.0] * 12
            matched = False
            for idx, keywords in enumerate(_TOPIC_KEYWORDS):
                hits = sum(1 for kw in keywords if kw in lowered)
                if hits > 0:
                    vec[idx] = float(hits)
                    matched = True
            if not matched:
                # Place unmatched/out-of-scope queries in an orthogonal subspace (dims 8..11)
                bucket = 8 + (sum(ord(ch) for ch in lowered) % 4)
                vec[bucket] = 1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([v / norm for v in vec])
        return vectors


class ScriptedLLMClient:
    """Deterministic LLM stub returning queued LLMResponse objects or raising queued errors."""

    def __init__(
        self,
        responses: list[LLMResponse | Exception] | None = None,
        provider_name: str = "ollama",
        model_name: str = "qwen2.5:14b",
    ) -> None:
        self.provider_name = provider_name
        self.model_name = model_name
        self._queue: list[LLMResponse | Exception] = list(responses or [])
        self.calls: list[list[dict[str, Any]]] = []

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        del tools
        self.calls.append(messages)
        if not self._queue:
            raise AssertionError("ScriptedLLMClient queue exhausted unexpectedly.")
        nxt = self._queue.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


@pytest.fixture
def test_settings(tmp_path: Path) -> Settings:
    """Provide isolated Settings pointing ChromaDB and SQLite to tmp_path."""
    return Settings(
        llm_provider="ollama",
        llm_model="qwen2.5:14b",
        llm_max_retries=1,
        max_agent_steps=4,
        similarity_threshold=0.50,
        chroma_path=tmp_path / "chroma_db",
        orders_db_path=tmp_path / "orders.db",
    )


@pytest.fixture
def test_embedder() -> DeterministicTestEmbedder:
    """Provide a zero-IO deterministic embedding backend."""
    return DeterministicTestEmbedder()
