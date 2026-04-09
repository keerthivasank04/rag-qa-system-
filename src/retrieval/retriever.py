"""
Vector retrieval layer backed by ChromaDB.

Handles:
- Building / persisting the vector index from ingested documents.
- Semantic nearest-neighbour search with optional domain filtering.
- Similarity threshold pruning to avoid low-quality context.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

from src.config import RetrieverConfig
from src.embeddings.embedder import Embedder
from src.ingestion.loader import Document

logger = logging.getLogger(__name__)


@dataclass
class RetrievedChunk:
    content: str
    domain: str
    source: str
    score: float


class VectorRetriever:
    """
    Manages a ChromaDB collection for semantic document retrieval.

    Usage::

        retriever = VectorRetriever(config, embedder)
        retriever.index(documents)           # one-time build
        results = retriever.search("query")  # at runtime
    """

    def __init__(self, config: RetrieverConfig, embedder: Embedder) -> None:
        self._config = config
        self._embedder = embedder
        self._collection = self._init_collection()

    def _init_collection(self):
        try:
            import chromadb
            from chromadb.config import Settings
        except ImportError as exc:
            raise ImportError(
                "Install 'chromadb':  pip install chromadb"
            ) from exc

        client = chromadb.Client(
            Settings(
                chroma_db_impl="duckdb+parquet",
                persist_directory=self._config.persist_directory,
                anonymized_telemetry=False,
            )
        )
        collection = client.get_or_create_collection(
            name=self._config.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(
            "ChromaDB collection '%s' ready (%d documents).",
            self._config.collection_name,
            collection.count(),
        )
        return collection

    def index(self, documents: list[Document], batch_size: int = 128) -> None:
        """
        Embed and upsert *documents* into the vector store.
        Safe to call repeatedly — existing IDs are updated, not duplicated.
        """
        if not documents:
            logger.warning("No documents to index.")
            return

        texts = [d.content for d in documents]
        embeddings = self._embedder.embed(texts)

        for start in range(0, len(documents), batch_size):
            batch_docs = documents[start : start + batch_size]
            batch_emb = embeddings[start : start + batch_size]
            ids = [
                f"{d.metadata['domain']}_{d.metadata['source']}_{d.metadata['chunk_index']}"
                for d in batch_docs
            ]
            self._collection.upsert(
                ids=ids,
                embeddings=batch_emb,
                documents=[d.content for d in batch_docs],
                metadatas=[d.metadata for d in batch_docs],
            )
            logger.debug("Indexed batch %d–%d.", start, start + len(batch_docs) - 1)

        logger.info("Indexing complete. Total vectors: %d.", self._collection.count())

    def search(
        self,
        query: str,
        domain: Optional[str] = None,
    ) -> list[RetrievedChunk]:
        """
        Return the top-k most relevant chunks for *query*.

        Args:
            query:  Natural-language question.
            domain: Optional domain filter (``"college"``, ``"law"``, ``"medical"``).

        Returns:
            List of :class:`RetrievedChunk`, sorted by descending relevance.
            Chunks below ``similarity_threshold`` are excluded.
        """
        query_embedding = self._embedder.embed_query(query)
        where_filter = {"domain": domain} if domain else None

        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=self._config.top_k,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

        chunks: list[RetrievedChunk] = []
        for doc, meta, distance in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            similarity = 1.0 - distance  # cosine distance → similarity
            if similarity < self._config.similarity_threshold:
                continue
            chunks.append(
                RetrievedChunk(
                    content=doc,
                    domain=meta.get("domain", "unknown"),
                    source=meta.get("source", "unknown"),
                    score=round(similarity, 4),
                )
            )

        logger.debug("Retrieved %d chunks for query: '%s'", len(chunks), query[:60])
        return chunks
