"""
LLM generation layer via Ollama (local inference).

Constructs a grounded prompt from retrieved context chunks
and streams / returns the model's answer.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import requests

from src.config import GeneratorConfig
from src.retrieval.retriever import RetrievedChunk

logger = logging.getLogger(__name__)


@dataclass
class GenerationResult:
    answer: str
    sources: list[str]
    domain: str | None


class OllamaGenerator:
    """
    Wraps the Ollama /api/generate endpoint for local LLM inference.

    The prompt is carefully structured so the model stays grounded
    in the provided context and cannot hallucinate unsupported facts.
    """

    def __init__(self, config: GeneratorConfig) -> None:
        self._config = config
        self._api_url = f"{config.base_url.rstrip('/')}/api/generate"

    def _build_prompt(self, query: str, chunks: list[RetrievedChunk]) -> str:
        context_blocks = "\n\n".join(
            f"[Source: {c.source} | Domain: {c.domain} | Score: {c.score}]\n{c.content}"
            for c in chunks
        )
        return (
            f"{self._config.system_prompt}\n\n"
            f"### Context\n{context_blocks}\n\n"
            f"### Question\n{query}\n\n"
            f"### Answer"
        )

    def generate(self, query: str, chunks: list[RetrievedChunk]) -> GenerationResult:
        """
        Generate an answer grounded in *chunks* for the given *query*.

        Args:
            query:  The user's question.
            chunks: Context retrieved from the vector store.

        Returns:
            :class:`GenerationResult` with the answer text and source metadata.

        Raises:
            RuntimeError: If Ollama is unreachable or returns a non-200 status.
        """
        if not chunks:
            return GenerationResult(
                answer="I could not find relevant information to answer your question.",
                sources=[],
                domain=None,
            )

        prompt = self._build_prompt(query, chunks)
        payload = {
            "model": self._config.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": self._config.temperature,
                "num_predict": self._config.max_tokens,
            },
        }

        try:
            response = requests.post(self._api_url, json=payload, timeout=120)
            response.raise_for_status()
        except requests.exceptions.ConnectionError as exc:
            raise RuntimeError(
                f"Cannot reach Ollama at {self._config.base_url}. "
                "Make sure Ollama is running:  ollama serve"
            ) from exc
        except requests.exceptions.HTTPError as exc:
            raise RuntimeError(f"Ollama returned an error: {exc}") from exc

        data = response.json()
        answer = data.get("response", "").strip()

        sources = list({c.source for c in chunks})
        domain = chunks[0].domain if chunks else None

        logger.info("Answer generated. Sources: %s", sources)
        return GenerationResult(answer=answer, sources=sources, domain=domain)
