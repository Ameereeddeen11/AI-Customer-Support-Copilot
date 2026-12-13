"""Unit tests for multi-provider LLM factory, retries, and bounded SupportAgent loop."""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest
from pydantic import SecretStr
from src.agent import SupportAgent
from src.config import Settings
from src.exceptions import ConfigurationError, LLMTimeoutError
from src.index_data import index_documents
from src.llm import (
    AzureOpenAIChatClient,
    LLMResponse,
    OllamaChatClient,
    OpenAIChatClient,
    ToolCallRequest,
    _execute_with_retry,
    create_llm_client,
)
from src.order_db import init_orders_db
from src.rag_query import REFUSAL_MESSAGE, RAGService

from tests.conftest import DeterministicTestEmbedder, ScriptedLLMClient


def test_create_llm_client_provider_selection_and_secret_masking() -> None:
    ollama_cfg = Settings(llm_provider="ollama", llm_model="qwen2.5:14b")
    assert isinstance(create_llm_client(ollama_cfg), OllamaChatClient)

    openai_cfg = Settings(
        llm_provider="openai",
        llm_model="gpt-4o-mini",
        openai_api_key=SecretStr("sk-test-secret"),
    )
    assert "sk-test-secret" not in repr(openai_cfg)
    assert isinstance(create_llm_client(openai_cfg), OpenAIChatClient)

    azure_cfg = Settings(
        llm_provider="azure_openai",
        azure_openai_api_key=SecretStr("az-secret"),
        azure_openai_endpoint="https://example.openai.azure.com/",
        azure_openai_deployment="gpt-4o-prod",
    )
    client = create_llm_client(azure_cfg)
    assert isinstance(client, AzureOpenAIChatClient)
    assert client.model_name == "gpt-4o-prod"


def test_create_llm_client_missing_credentials_raises_configuration_error() -> None:
    with pytest.raises(ConfigurationError):
        create_llm_client(Settings(llm_provider="openai", openai_api_key=None))

    with pytest.raises(ConfigurationError):
        create_llm_client(
            Settings(
                llm_provider="azure_openai",
                azure_openai_api_key=SecretStr("az-key"),
                azure_openai_endpoint=None,
                azure_openai_deployment=None,
            )
        )


def test_retry_logic_recovers_from_transient_connect_error() -> None:
    attempts = 0

    def flaky_op() -> str:
        nonlocal attempts
        attempts += 1
        if attempts < 2:
            raise httpx.ConnectError("transient network blip")
        return "ok"

    assert _execute_with_retry("ollama", "qwen2.5:14b", max_retries=2, operation=flaky_op) == "ok"
    assert attempts == 2


def test_retry_logic_maps_persistent_timeout_to_llm_timeout_error() -> None:
    op = MagicMock(side_effect=httpx.ReadTimeout("timed out"))
    with pytest.raises(LLMTimeoutError):
        _execute_with_retry("openai", "gpt-4o-mini", max_retries=1, operation=op)
    assert op.call_count == 2


def test_agent_executes_order_tool_and_knowledge_search(
    test_settings: Settings,
    test_embedder: DeterministicTestEmbedder,
) -> None:
    init_orders_db(db_path=test_settings.orders_db_path, seed=True)
    index_documents(settings=test_settings, embedder=test_embedder, reset=True)

    llm = ScriptedLLMClient(
        [
            LLMResponse(
                content="",
                tool_calls=[
                    ToolCallRequest(
                        id="call-1",
                        name="find_order_status",
                        arguments='{"order_id": "ORD-1002"}',
                    )
                ],
                provider="openai",
                model="gpt-4o-mini",
            ),
            LLMResponse(
                content="",
                tool_calls=[
                    ToolCallRequest(
                        id="call-2",
                        name="search_knowledge_base",
                        arguments={"query": "Vrácení zboží do 14 dnů"},
                    )
                ],
                provider="openai",
                model="gpt-4o-mini",
            ),
            LLMResponse(
                content="Objednávka ORD-1002 se zpracovává. Zboží lze vrátit do 14 dnů.",
                tool_calls=[],
                provider="openai",
                model="gpt-4o-mini",
            ),
        ],
        provider_name="openai",
        model_name="gpt-4o-mini",
    )

    rag = RAGService(settings=test_settings, embedder=test_embedder, llm_client=llm)
    agent = SupportAgent(settings=test_settings, rag_service=rag, llm_client=llm)

    result = agent.run("Jaký je stav objednávky ORD-1002 a do kdy ji mohu vrátit?")
    assert "ORD-1002" in result.answer
    assert result.tools_used == ["find_order_status", "search_knowledge_base"]
    assert "Vrácení zboží do 14 dnů" in result.context
    assert result.steps_taken == 3
    assert result.fallback_triggered is False


def test_agent_handles_malformed_tool_args_and_unknown_tool_gracefully(
    test_settings: Settings,
    test_embedder: DeterministicTestEmbedder,
) -> None:
    init_orders_db(db_path=test_settings.orders_db_path, seed=True)
    index_documents(settings=test_settings, embedder=test_embedder, reset=True)

    llm = ScriptedLLMClient(
        [
            LLMResponse(
                content="",
                tool_calls=[
                    ToolCallRequest(id="bad-1", name="zjisti_stav_objednavky", arguments="{}"),
                    ToolCallRequest(
                        id="bad-2",
                        name="find_order_status",
                        arguments="{not-valid-json",
                    ),
                    ToolCallRequest(
                        id="good-3",
                        name="find_order_status",
                        arguments={"order_id": "ORD-1001"},
                    ),
                ],
                provider="ollama",
                model="qwen2.5:14b",
            ),
            LLMResponse(
                content="Vaše objednávka ORD-1001 byla expedována.",
                tool_calls=[],
                provider="ollama",
                model="qwen2.5:14b",
            ),
        ]
    )

    rag = RAGService(settings=test_settings, embedder=test_embedder, llm_client=llm)
    agent = SupportAgent(settings=test_settings, rag_service=rag, llm_client=llm)
    result = agent.run("Kde je moje objednávka ORD-1001?")

    assert "ORD-1001" in result.answer
    assert result.tools_used == ["find_order_status"]
    second_call_messages: list[dict[str, Any]] = llm.calls[1]
    tool_msgs = [m for m in second_call_messages if m["role"] == "tool"]
    assert len(tool_msgs) == 3
    assert "not found" in json.loads(tool_msgs[0]["content"])["error"]
    assert json.loads(tool_msgs[1]["content"])["error"] == "invalid_json_arguments"
    assert json.loads(tool_msgs[2]["content"])["found"] is True


def test_agent_stops_infinite_tool_loop_at_max_steps(
    test_settings: Settings,
    test_embedder: DeterministicTestEmbedder,
) -> None:
    init_orders_db(db_path=test_settings.orders_db_path, seed=True)
    index_documents(settings=test_settings, embedder=test_embedder, reset=True)

    loop_call = LLMResponse(
        content="",
        tool_calls=[
            ToolCallRequest(
                id="loop",
                name="find_order_status",
                arguments={"order_id": "ORD-1001"},
            )
        ],
        provider="ollama",
        model="qwen2.5:14b",
    )
    llm = ScriptedLLMClient([loop_call] * test_settings.max_agent_steps)
    rag = RAGService(settings=test_settings, embedder=test_embedder, llm_client=llm)
    agent = SupportAgent(settings=test_settings, rag_service=rag, llm_client=llm)

    result = agent.run("Stav ORD-1001?")
    assert result.steps_taken == test_settings.max_agent_steps
    assert result.fallback_triggered is True
    assert result.answer == REFUSAL_MESSAGE
    assert result.context == []


def test_agent_blocks_ungrounded_hallucination_on_out_of_scope_query(
    test_settings: Settings,
    test_embedder: DeterministicTestEmbedder,
) -> None:
    init_orders_db(db_path=test_settings.orders_db_path, seed=True)
    index_documents(settings=test_settings, embedder=test_embedder, reset=True)

    llm = ScriptedLLMClient(
        [
            LLMResponse(
                content="Otevírací doba prodejny v Brně je Po-Pá 9:00-18:00.",
                tool_calls=[],
                provider="ollama",
                model="qwen2.5:14b",
            )
        ]
    )
    rag = RAGService(settings=test_settings, embedder=test_embedder, llm_client=llm)
    agent = SupportAgent(settings=test_settings, rag_service=rag, llm_client=llm)

    result = agent.run("Jaké máte otevírací hodiny kamenné prodejny v Brně?")
    assert result.answer == REFUSAL_MESSAGE
    assert result.fallback_triggered is True
    assert result.context == []
