"""Index product catalog and FAQ documents into ChromaDB using cosine similarity."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from contextlib import suppress

import chromadb
from chromadb.api.types import Metadata
from chromadb.errors import ChromaError
from data.catalog import CatalogDocument, get_documents

from src.config import Settings, get_settings
from src.exceptions import VectorStoreError
from src.logging_utils import configure_logging
from src.rag_query import DocumentChunk, EmbeddingBackend, chunk_document, get_embedder

logger = logging.getLogger(__name__)


def index_documents(
    settings: Settings | None = None,
    embedder: EmbeddingBackend | None = None,
    documents: Sequence[CatalogDocument] | None = None,
    reset: bool = True,
) -> int:
    """Chunk, embed, and index catalog documents into ChromaDB with cosine distance."""
    cfg = settings or get_settings()
    docs = list(documents) if documents is not None else get_documents()
    active_embedder = embedder or get_embedder(
        cfg.embedding_model,
        local_files_only=cfg.embedding_local_files_only,
    )

    chunks: list[DocumentChunk] = []
    for doc in docs:
        chunks.extend(
            chunk_document(
                doc,
                max_chars=cfg.chunk_max_chars,
                overlap_chars=cfg.chunk_overlap_chars,
            )
        )

    cfg.chroma_path.mkdir(parents=True, exist_ok=True)
    try:
        client = chromadb.PersistentClient(path=str(cfg.chroma_path))
        if reset:
            with suppress(Exception):
                client.delete_collection(name=cfg.chroma_collection_name)

        collection = client.get_or_create_collection(
            name=cfg.chroma_collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        if not chunks:
            return int(collection.count())

        ids = [chunk.chunk_id for chunk in chunks]
        texts = [chunk.text for chunk in chunks]
        metadatas: list[Metadata] = [
            {
                "doc_id": chunk.doc_id,
                "doc_type": chunk.doc_type,
                "name": chunk.title,
                "chunk_index": chunk.chunk_index,
            }
            for chunk in chunks
        ]
        embeddings: list[Sequence[float]] = [list(vec) for vec in active_embedder.encode(texts)]

        collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )
        total = int(collection.count())
        logger.info(
            "Indexed catalog documents into ChromaDB",
            extra={
                "event": "chroma_indexed",
                "collection": cfg.chroma_collection_name,
                "chunk_count": total,
                "chroma_path": str(cfg.chroma_path),
            },
        )
        return total
    except (ChromaError, OSError, ValueError) as exc:
        raise VectorStoreError(f"Failed to index catalog into ChromaDB: {exc}") from exc


if __name__ == "__main__":
    active_settings = get_settings()
    configure_logging(active_settings.log_level)
    indexed_count = index_documents(settings=active_settings, reset=True)
    print(f"Indexed {indexed_count} chunks into '{active_settings.chroma_collection_name}'.")
