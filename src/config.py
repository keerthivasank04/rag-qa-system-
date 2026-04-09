"""
Central configuration for the RAG Q&A System.
All tuneable parameters live here — no magic numbers in the codebase.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = BASE_DIR / ".chroma"


@dataclass(frozen=True)
class EmbeddingConfig:
    model_name: str = "all-MiniLM-L6-v2"
    device: str = "cpu"
    batch_size: int = 64


@dataclass(frozen=True)
class RetrieverConfig:
    collection_name: str = "domain_qa"
    persist_directory: str = str(CHROMA_DIR)
    top_k: int = 5
    similarity_threshold: float = 0.30


@dataclass(frozen=True)
class GeneratorConfig:
    model: str = "llama3.2"
    base_url: str = "http://localhost:11434"
    temperature: float = 0.1
    max_tokens: int = 512
    system_prompt: str = (
        "You are a precise and helpful assistant. "
        "Answer only using the provided context. "
        "If the answer is not in the context, say so clearly."
    )


@dataclass(frozen=True)
class AppConfig:
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    retriever: RetrieverConfig = field(default_factory=RetrieverConfig)
    generator: GeneratorConfig = field(default_factory=GeneratorConfig)
    supported_domains: tuple[str, ...] = ("college", "law", "medical")
    log_level: str = "INFO"
    chunk_size: int = 500
    chunk_overlap: int = 50


# Singleton — import and use directly
settings = AppConfig()
