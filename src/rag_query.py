"""RAG pipeline: lazy embedding loading, cosine similarity filtering, and grounded generation."""

from __future__ import annotations

import logging
import textwrap
import time
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Final, Protocol

import chromadb
from chromadb.errors import ChromaError
from data.catalog import CatalogDocument

from src.config import Settings, get_settings
from src.exceptions import VectorStoreError
from src.llm import LLMClient, create_llm_client

logger = logging.getLogger(__name__)

REFUSAL_MESSAGE: Final[str] = (
    "Tuto informaci bohužel nemám k dispozici, doporučuji kontaktovat zákaznickou podporu."
)


class EmbeddingBackend(Protocol):
    """Protocol for text embedding backends."""

    def encode(self, texts: Sequence[str]) -> list[list[float]]: ...


@dataclass(frozen=True, slots=True)
class DocumentChunk:
    """A chunked document unit ready to be embedded and stored in ChromaDB."""

    chunk_id: str
    doc_id: str
    doc_type: str
    title: str
    chunk_index: int
    text: str


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    """A retrieved chunk passing the cosine similarity threshold."""

    chunk_id: str
    doc_id: str
    doc_type: str
    title: str
    text: str
    similarity: float
    distance: float


@dataclass(frozen=True, slots=True)
class RAGResult:
    """Structured result returned by RAGService.answer()."""

    answer: str
    context: list[str]
    chunks: list[RetrievedChunk]
    retrieval_scores: list[float]
    fallback_triggered: bool
    latency_ms: float


class SentenceTransformerEmbedder:
    """Lazy-loading SentenceTransformer embedding wrapper producing unit-normalized vectors."""

    def __init__(self, model_name: str, local_files_only: bool = False) -> None:
        self.model_name = model_name
        self.local_files_only = local_files_only
        self._model: Any | None = None

    def _get_model(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            logger.info(
                "Loading SentenceTransformer model",
                extra={"event": "embedding_model_load", "model": self.model_name},
            )
            self._model = SentenceTransformer(
                self.model_name,
                local_files_only=self.local_files_only,
            )
        return self._model

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._get_model()
        vectors = model.encode(list(texts), normalize_embeddings=True)
        return [[float(x) for x in row] for row in vectors.tolist()]


@lru_cache(maxsize=4)
def get_embedder(model_name: str, local_files_only: bool = False) -> SentenceTransformerEmbedder:
    """Return a cached SentenceTransformerEmbedder per model configuration."""
    return SentenceTransformerEmbedder(model_name=model_name, local_files_only=local_files_only)


def chunk_document(
    doc: CatalogDocument,
    max_chars: int = 450,
    overlap_chars: int = 60,
) -> list[DocumentChunk]:
    """Split a catalog document into overlapping chunks with title context prepended."""
    title = doc["title"].strip()
    body = " ".join(doc["description"].split())
    if not body:
        return []

    prefix = f"{title}\n"
    effective_max = max(80, max_chars - len(prefix))

    if len(body) <= effective_max:
        return [
            DocumentChunk(
                chunk_id=f"{doc['id']}#0",
                doc_id=doc["id"],
                doc_type=doc["typ"],
                title=title,
                chunk_index=0,
                text=f"{prefix}{body}",
            )
        ]

    chunks: list[DocumentChunk] = []
    start = 0
    idx = 0
    body_len = len(body)
    effective_overlap = min(overlap_chars, effective_max // 2)

    while start < body_len:
        end = min(start + effective_max, body_len)
        if end < body_len:
            boundary = max(body.rfind(". ", start, end), body.rfind(" ", start, end))
            if boundary > start + effective_max // 3:
                end = boundary + (1 if body[boundary] == "." else 0)

        segment = body[start:end].strip()
        if segment:
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{doc['id']}#{idx}",
                    doc_id=doc["id"],
                    doc_type=doc["typ"],
                    title=title,
                    chunk_index=idx,
                    text=f"{prefix}{segment}",
                )
            )
            idx += 1

        if end >= body_len:
            break
        start = max(end - effective_overlap, start + 1)

    return chunks


def _distance_to_cosine_similarity(distance: float, space: str) -> float:
    if space == "cosine":
        sim = 1.0 - distance
    elif space == "ip":
        sim = distance
    else:
        # Unit-normalized vectors under squared L2: ||a - b||^2 = 2 - 2 * cos(a, b)
        sim = 1.0 - (distance / 2.0)
    return max(-1.0, min(1.0, sim))


class RAGService:
    """Retrieval-Augmented Generation service backed by ChromaDB and a pluggable LLMClient."""

    def __init__(
        self,
        settings: Settings | None = None,
        embedder: EmbeddingBackend | None = None,
        llm_client: LLMClient | None = None,
        chroma_client: Any | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._embedder = embedder or get_embedder(
            self.settings.embedding_model,
            local_files_only=self.settings.embedding_local_files_only,
        )
        self._llm_client = llm_client
        self._chroma_client = chroma_client
        self._collection: Any | None = None

    def _get_collection(self) -> Any:
        if self._collection is None:
            try:
                client = self._chroma_client or chromadb.PersistentClient(
                    path=str(self.settings.chroma_path)
                )
                self._collection = client.get_or_create_collection(
                    name=self.settings.chroma_collection_name,
                    metadata={"hnsw:space": "cosine"},
                )
            except (ChromaError, OSError, ValueError) as exc:
                raise VectorStoreError(f"Failed to open ChromaDB collection: {exc}") from exc
        return self._collection

    def refresh_collection(self) -> None:
        """Clear cached collection handle (useful after re-indexing)."""
        self._collection = None

    def collection_count(self) -> int:
        """Return the number of indexed chunks in the ChromaDB collection."""
        try:
            return int(self._get_collection().count())
        except (ChromaError, OSError, ValueError) as exc:
            raise VectorStoreError(f"Failed to query ChromaDB count: {exc}") from exc

    def retrieve_with_scores(
        self,
        query: str,
        top_k: int | None = None,
    ) -> tuple[list[RetrievedChunk], list[float]]:
        """Retrieve chunks passing similarity_threshold alongside all raw top-k similarities."""
        cleaned = query.strip()
        if not cleaned:
            return [], []

        collection = self._get_collection()
        count = self.collection_count()
        if count == 0:
            logger.warning(
                "Vector collection is empty; returning no context",
                extra={
                    "event": "rag_empty_collection",
                    "collection": self.settings.chroma_collection_name,
                },
            )
            return [], []

        n_results = min(top_k or self.settings.rag_top_k, count)
        try:
            query_embedding = self._embedder.encode([cleaned])
            results = collection.query(
                query_embeddings=query_embedding,
                n_results=n_results,
            )
        except (ChromaError, ValueError, RuntimeError) as exc:
            raise VectorStoreError(f"ChromaDB retrieval failed: {exc}") from exc

        ids = (results.get("ids") or [[]])[0]
        documents = (results.get("documents") or [[]])[0]
        metadatas = (results.get("metadatas") or [[]])[0]
        distances = (results.get("distances") or [[]])[0]

        meta_cfg = getattr(collection, "metadata", None) or {}
        space = str(meta_cfg.get("hnsw:space", "l2"))

        passing: list[RetrievedChunk] = []
        raw_scores: list[float] = []

        for chunk_id, text, meta, distance in zip(
            ids, documents, metadatas, distances, strict=False
        ):
            dist_val = float(distance)
            similarity = _distance_to_cosine_similarity(dist_val, space=space)
            raw_scores.append(round(similarity, 4))

            if similarity >= self.settings.similarity_threshold:
                meta_dict = meta or {}
                passing.append(
                    RetrievedChunk(
                        chunk_id=str(chunk_id),
                        doc_id=str(meta_dict.get("doc_id", chunk_id)),
                        doc_type=str(meta_dict.get("doc_type", meta_dict.get("typ", "unknown"))),
                        title=str(meta_dict.get("name", "Unknown")),
                        text=str(text),
                        similarity=round(similarity, 4),
                        distance=round(dist_val, 4),
                    )
                )

        return passing, raw_scores

    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        """Retrieve chunks passing the configured similarity threshold."""
        passing, _ = self.retrieve_with_scores(query=query, top_k=top_k)
        return passing

    def build_messages(self, query: str, chunks: Sequence[RetrievedChunk]) -> list[dict[str, Any]]:
        """Build grounded system and user messages from retrieved chunks."""
        context_blocks = [
            f'<document title="{chunk.title}" similarity="{chunk.similarity:.3f}">\n'
            f"{chunk.text}\n"
            "</document>"
            for chunk in chunks
        ]
        context = "\n\n".join(context_blocks)

        system_prompt = textwrap.dedent(
            f"""
            Jsi zákaznická podpora e-shopu. Odpovídej VÝHRADNĚ na základě
            poskytnutého kontextu v tagu <context>.
            Je PŘÍSNĚ ZAKÁZÁNO doplňovat jakékoliv informace, dohady, odhady nebo
            obecné znalosti, které v kontextu nejsou doslova uvedené — a to ani
            jako "pravděpodobně" nebo "mělo by".
            Pokud odpověď v kontextu není, napiš přesně jednu větu:
            "{REFUSAL_MESSAGE}"
            a nic víc nedodávej.
            """
        ).strip()

        user_prompt = textwrap.dedent(
            f"""
            <context>
            {context}
            </context>

            <customer_question>
            {query.strip()}
            </customer_question>
            """
        ).strip()

        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

    def answer(self, query: str) -> RAGResult:
        """Run retrieval + similarity gating + grounded generation."""
        started = time.perf_counter()
        passing_chunks, raw_scores = self.retrieve_with_scores(query)

        if not passing_chunks:
            latency_ms = round((time.perf_counter() - started) * 1000, 2)
            logger.info(
                "RAG fallback triggered: no context met similarity threshold",
                extra={
                    "event": "rag_below_threshold",
                    "retrieval_scores": raw_scores,
                    "similarity_threshold": self.settings.similarity_threshold,
                    "fallback_triggered": True,
                    "latency_ms": latency_ms,
                },
            )
            return RAGResult(
                answer=REFUSAL_MESSAGE,
                context=[],
                chunks=[],
                retrieval_scores=raw_scores,
                fallback_triggered=True,
                latency_ms=latency_ms,
            )

        client = self._llm_client or create_llm_client(self.settings)
        self._llm_client = client
        messages = self.build_messages(query, passing_chunks)
        response = client.chat(messages=messages)
        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        titles = list(dict.fromkeys(chunk.title for chunk in passing_chunks))
        fallback_triggered = response.content.strip() == REFUSAL_MESSAGE

        logger.info(
            "RAG answer generated",
            extra={
                "event": "rag_answer",
                "provider": response.provider,
                "model": response.model,
                "retrieval_scores": raw_scores,
                "context_titles": titles,
                "fallback_triggered": fallback_triggered,
                "latency_ms": latency_ms,
            },
        )
        return RAGResult(
            answer=response.content,
            context=[] if fallback_triggered else titles,
            chunks=passing_chunks,
            retrieval_scores=raw_scores,
            fallback_triggered=fallback_triggered,
            latency_ms=latency_ms,
        )


_default_service: RAGService | None = None


def _get_default_service() -> RAGService:
    global _default_service
    if _default_service is None:
        _default_service = RAGService()
    return _default_service


def find_context(query: str, number_of_results: int = 3) -> list[RetrievedChunk]:
    """Convenience wrapper returning passing chunks for a query."""
    return _get_default_service().retrieve(query=query, top_k=number_of_results)


def ask(query: str) -> str:
    """Convenience wrapper returning only the generated RAG answer string."""
    return _get_default_service().answer(query).answer
