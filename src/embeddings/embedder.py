"""
Embedding layer.

Wraps sentence-transformers to produce dense vector representations
for both documents (at index time) and queries (at search time).
Lazy-loads the model on first use to keep startup fast.
"""

from __future__ import annotations

import logging
from functools import cached_property
from typing import TYPE_CHECKING

from src.config import EmbeddingConfig

if TYPE_CHECKING:
    import numpy as np
    from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class Embedder:
    """Thread-safe, lazily-initialised sentence embedding wrapper."""

    def __init__(self, config: EmbeddingConfig) -> None:
        self._config = config

    @cached_property
    def _model(self) -> "SentenceTransformer":
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "Install 'sentence-transformers':  pip install sentence-transformers"
            ) from exc

        logger.info("Loading embedding model '%s' on %s …", self._config.model_name, self._config.device)
        model = SentenceTransformer(self._config.model_name, device=self._config.device)
        logger.info("Embedding model ready.")
        return model

    def embed(self, texts: list[str]) -> list[list[float]]:
        """
        Encode *texts* into dense vectors.

        Args:
            texts: Non-empty list of strings to embed.

        Returns:
            List of float vectors, one per input string.
        """
        if not texts:
            return []

        vectors: "np.ndarray" = self._model.encode(
            texts,
            batch_size=self._config.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return vectors.tolist()

    def embed_query(self, query: str) -> list[float]:
        """Convenience wrapper for single-query embedding."""
        return self.embed([query])[0]
