"""
Document ingestion layer.

Supports plain text (.txt) and PDF (.pdf) files.
Chunks documents with configurable size and overlap, then
attaches domain metadata for downstream filtering.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

logger = logging.getLogger(__name__)


@dataclass
class Document:
    content: str
    metadata: dict


def _chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split *text* into overlapping fixed-size chunks."""
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end].strip())
        start += chunk_size - overlap
    return [c for c in chunks if c]


def _read_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def _read_pdf(path: Path) -> str:
    try:
        import pypdf

        reader = pypdf.PdfReader(str(path))
        return "\n".join(
            page.extract_text() or "" for page in reader.pages
        )
    except ImportError as exc:
        raise ImportError(
            "Install 'pypdf' to load PDF files:  pip install pypdf"
        ) from exc


_READERS = {".txt": _read_txt, ".pdf": _read_pdf}


class DocumentLoader:
    """
    Recursively loads documents from a directory tree.

    Directory layout expected::

        data/
          college/  *.txt | *.pdf
          law/      *.txt | *.pdf
          medical/  *.txt | *.pdf

    Each sub-directory name becomes the ``domain`` metadata field.
    """

    def __init__(self, data_dir: Path, chunk_size: int = 500, overlap: int = 50) -> None:
        self.data_dir = data_dir
        self.chunk_size = chunk_size
        self.overlap = overlap

    def _iter_files(self) -> Iterator[tuple[Path, str]]:
        for domain_dir in sorted(self.data_dir.iterdir()):
            if not domain_dir.is_dir():
                continue
            domain = domain_dir.name
            for file in sorted(domain_dir.rglob("*")):
                if file.suffix.lower() in _READERS:
                    yield file, domain

    def load(self) -> list[Document]:
        """Return all chunked documents with metadata."""
        documents: list[Document] = []

        for file, domain in self._iter_files():
            reader = _READERS[file.suffix.lower()]
            try:
                raw_text = reader(file)
            except Exception:
                logger.warning("Could not read %s — skipping.", file)
                continue

            chunks = _chunk_text(raw_text, self.chunk_size, self.overlap)
            for idx, chunk in enumerate(chunks):
                documents.append(
                    Document(
                        content=chunk,
                        metadata={
                            "domain": domain,
                            "source": file.name,
                            "chunk_index": idx,
                        },
                    )
                )

            logger.info("Loaded %d chunks from %s [domain=%s]", len(chunks), file.name, domain)

        logger.info("Total documents loaded: %d", len(documents))
        return documents
