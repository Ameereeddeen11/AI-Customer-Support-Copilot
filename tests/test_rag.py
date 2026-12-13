"""Unit tests for document chunking, indexing, cosine gating, and RAG refusal behavior."""

from __future__ import annotations

from data.catalog import CatalogDocument
from src.config import Settings
from src.index_data import index_documents
from src.llm import LLMResponse
from src.rag_query import REFUSAL_MESSAGE, RAGService, chunk_document

from tests.conftest import DeterministicTestEmbedder, ScriptedLLMClient


def test_chunk_document_prepends_title_and_splits_long_text() -> None:
    long_doc: CatalogDocument = {
        "id": "p999",
        "typ": "product",
        "title": "Testovací Produkt",
        "description": " ".join(["Specifikace produktu obsahuje detailní popis."] * 25),
    }
    chunks = chunk_document(long_doc, max_chars=200, overlap_chars=40)
    assert len(chunks) > 2
    assert all(chunk.text.startswith("Testovací Produkt\n") for chunk in chunks)
    assert [chunk.chunk_id for chunk in chunks] == [f"p999#{i}" for i in range(len(chunks))]


def test_rag_empty_collection_does_not_crash(
    test_settings: Settings,
    test_embedder: DeterministicTestEmbedder,
) -> None:
    llm = ScriptedLLMClient()
    rag = RAGService(settings=test_settings, embedder=test_embedder, llm_client=llm)

    chunks, scores = rag.retrieve_with_scores("Jak dlouho vydrží SoundMax?")
    assert chunks == []
    assert scores == []

    result = rag.answer("Jak dlouho vydrží SoundMax?")
    assert result.answer == REFUSAL_MESSAGE
    assert result.context == []
    assert result.fallback_triggered is True
    assert llm.calls == []


def test_rag_below_threshold_returns_empty_context_and_skips_llm(
    test_settings: Settings,
    test_embedder: DeterministicTestEmbedder,
) -> None:
    index_documents(settings=test_settings, embedder=test_embedder, reset=True)
    llm = ScriptedLLMClient(
        [
            LLMResponse(
                content="Should never be called",
                tool_calls=[],
                provider="ollama",
                model="qwen2.5:14b",
            )
        ]
    )
    rag = RAGService(settings=test_settings, embedder=test_embedder, llm_client=llm)

    result = rag.answer("Kdo vyhrál mistrovství světa v hokeji?")
    assert result.answer == REFUSAL_MESSAGE
    assert result.context == []
    assert result.chunks == []
    assert result.fallback_triggered is True
    assert len(result.retrieval_scores) > 0
    assert max(result.retrieval_scores) < test_settings.similarity_threshold
    assert llm.calls == []


def test_rag_relevant_query_filters_noise_and_answers_from_context(
    test_settings: Settings,
    test_embedder: DeterministicTestEmbedder,
) -> None:
    index_documents(settings=test_settings, embedder=test_embedder, reset=True)
    llm = ScriptedLLMClient(
        [
            LLMResponse(
                content="Sluchátka SoundMax Pro X200 vydrží až 30 hodin s vypnutým ANC.",
                tool_calls=[],
                provider="ollama",
                model="qwen2.5:14b",
            )
        ]
    )
    rag = RAGService(settings=test_settings, embedder=test_embedder, llm_client=llm)

    result = rag.answer("Jak dlouho vydrží baterie sluchátek SoundMax?")
    assert "30 hodin" in result.answer
    assert result.context == ["Sluchátka SoundMax Pro X200"]
    assert result.fallback_triggered is False
    assert all(c.similarity >= test_settings.similarity_threshold for c in result.chunks)
    assert len(llm.calls) == 1
