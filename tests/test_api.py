"""FastAPI integration tests using TestClient with deterministic embedder and mocked LLM."""

from __future__ import annotations

from fastapi.testclient import TestClient
from src.config import Settings
from src.exceptions import LLMProviderError, LLMTimeoutError
from src.llm import LLMResponse, ToolCallRequest
from src.main import create_app
from src.rag_query import REFUSAL_MESSAGE

from tests.conftest import DeterministicTestEmbedder, ScriptedLLMClient


def test_root_and_health_endpoints(
    test_settings: Settings,
    test_embedder: DeterministicTestEmbedder,
) -> None:
    llm = ScriptedLLMClient()
    app = create_app(
        settings=test_settings,
        llm_client=llm,
        embedder=test_embedder,
        auto_index=True,
    )

    with TestClient(app) as client:
        root_resp = client.get("/")
        assert root_resp.status_code == 200
        assert root_resp.json()["status"] == "ok"

        health_resp = client.get("/health", headers={"X-Request-ID": "health-req-1"})
        assert health_resp.status_code == 200
        assert health_resp.headers["X-Request-ID"] == "health-req-1"
        body = health_resp.json()
        assert body["status"] == "ok"
        assert body["components"]["chromadb"]["status"] == "ok"
        assert body["components"]["orders_db"]["status"] == "ok"


def test_health_returns_503_when_orders_db_missing(
    test_settings: Settings,
    test_embedder: DeterministicTestEmbedder,
) -> None:
    app = create_app(
        settings=test_settings,
        llm_client=ScriptedLLMClient(),
        embedder=test_embedder,
        auto_index=True,
    )

    with TestClient(app) as client:
        test_settings.orders_db_path.unlink()
        resp = client.get("/health")
        assert resp.status_code == 503
        body = resp.json()
        assert body["status"] == "degraded"
        assert body["components"]["orders_db"]["status"] == "error"


def test_ask_endpoint_rag_tool_and_refusal(
    test_settings: Settings,
    test_embedder: DeterministicTestEmbedder,
) -> None:
    llm = ScriptedLLMClient(
        [
            # 1. Product RAG question
            LLMResponse(
                content="Sluchátka SoundMax Pro X200 stojí 2 990 Kč.",
                tool_calls=[],
                provider="ollama",
                model="qwen2.5:14b",
            ),
            # 2. Order status question (tool call -> final answer)
            LLMResponse(
                content="",
                tool_calls=[
                    ToolCallRequest(
                        id="c1",
                        name="find_order_status",
                        arguments={"order_id": "ORD-1003"},
                    )
                ],
                provider="ollama",
                model="qwen2.5:14b",
            ),
            LLMResponse(
                content="Objednávka ORD-1003 (Chytré hodinky FitPulse 4) má stav: doručeno.",
                tool_calls=[],
                provider="ollama",
                model="qwen2.5:14b",
            ),
            # 3. Out-of-scope question (guardrail blocks hallucination)
            LLMResponse(
                content="V Praze bude zítra slunečno.",
                tool_calls=[],
                provider="ollama",
                model="qwen2.5:14b",
            ),
        ]
    )
    app = create_app(
        settings=test_settings,
        llm_client=llm,
        embedder=test_embedder,
        auto_index=True,
    )

    with TestClient(app) as client:
        r1 = client.post("/ask", json={"question": "Kolik stojí sluchátka SoundMax?"})
        assert r1.status_code == 200
        d1 = r1.json()
        assert "2 990 Kč" in d1["answer"]
        assert "Sluchátka SoundMax Pro X200" in d1["context"]
        assert d1["fallback_triggered"] is False
        assert d1["tools_used"] == []

        r2 = client.post("/ask", json={"question": "Jaký je stav objednávky ORD-1003?"})
        assert r2.status_code == 200
        d2 = r2.json()
        assert "doručeno" in d2["answer"]
        assert d2["tools_used"] == ["find_order_status"]

        r3 = client.post("/ask", json={"question": "Jaké bude zítra počasí v Praze?"})
        assert r3.status_code == 200
        d3 = r3.json()
        assert d3["answer"] == REFUSAL_MESSAGE
        assert d3["context"] == []
        assert d3["fallback_triggered"] is True


def test_ask_endpoint_validation_and_error_handlers(
    test_settings: Settings,
    test_embedder: DeterministicTestEmbedder,
) -> None:
    llm = ScriptedLLMClient(
        [
            LLMTimeoutError("upstream timed out"),
            LLMProviderError("upstream 502"),
        ]
    )
    app = create_app(
        settings=test_settings,
        llm_client=llm,
        embedder=test_embedder,
        auto_index=True,
    )

    with TestClient(app) as client:
        blank_resp = client.post("/ask", json={"question": "   "})
        assert blank_resp.status_code == 422
        assert blank_resp.json()["error"] == "validation_error"

        too_long_resp = client.post("/ask", json={"question": "a" * 2001})
        assert too_long_resp.status_code == 422

        timeout_resp = client.post("/ask", json={"question": "Kolik stojí SoundMax?"})
        assert timeout_resp.status_code == 504
        assert timeout_resp.json()["error"] == "llm_timeout"

        provider_resp = client.post("/ask", json={"question": "Kolik stojí SoundMax?"})
        assert provider_resp.status_code == 502
        assert provider_resp.json()["error"] == "llm_provider_error"
