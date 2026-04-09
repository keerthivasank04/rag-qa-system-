"""
End-to-end RAG pipeline.

Orchestrates ingestion → embedding → retrieval → generation
through a single, clean interface.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from src.config import AppConfig, DATA_DIR, settings
from src.embeddings.embedder import Embedder
from src.generation.generator import GenerationResult, OllamaGenerator
from src.ingestion.loader import DocumentLoader
from src.retrieval.retriever import VectorRetriever

logger = logging.getLogger(__name__)


class RAGPipeline:
    """
    High-level interface for the domain Q&A system.

    Example::

        pipeline = RAGPipeline()
        pipeline.build_index()           # run once (or when documents change)
        result = pipeline.ask("What documents are needed for a college application?")
        print(result.answer)
    """

    def __init__(self, config: AppConfig = settings) -> None:
        self._config = config
        self._embedder = Embedder(config.embedding)
        self._retriever = VectorRetriever(config.retriever, self._embedder)
        self._generator = OllamaGenerator(config.generator)

    def build_index(self, data_dir: Path = DATA_DIR) -> None:
        """
        Load all documents from *data_dir*, embed them, and persist to disk.
        Call this once after adding or updating source documents.
        """
        loader = DocumentLoader(
            data_dir=data_dir,
            chunk_size=self._config.chunk_size,
            chunk_overlap=self._config.chunk_overlap,
        )
        documents = loader.load()
        if not documents:
            logger.warning("No documents found in %s. Index not built.", data_dir)
            return
        self._retriever.index(documents)
        logger.info("Index built successfully.")

    def ask(
        self,
        query: str,
        domain: Optional[str] = None,
    ) -> GenerationResult:
        """
        Answer *query* using the indexed knowledge base.

        Args:
            query:  The user's natural-language question.
            domain: Optional scope filter — ``"college"``, ``"law"``, or ``"medical"``.
                    When *None*, all domains are searched.

        Returns:
            :class:`GenerationResult` containing the answer and source metadata.
        """
        if not query.strip():
            raise ValueError("Query must not be empty.")

        if domain and domain not in self._config.supported_domains:
            raise ValueError(
                f"Unsupported domain '{domain}'. "
                f"Choose from: {self._config.supported_domains}"
            )

        logger.info("Query received [domain=%s]: %s", domain or "all", query)
        chunks = self._retriever.search(query, domain=domain)
        result = self._generator.generate(query, chunks)
        return result
