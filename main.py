"""
RAG Q&A System — CLI entry point.

Usage
-----
Build the index (run once after adding documents):
    python main.py --index

Ask a question:
    python main.py --query "What are the admission requirements?"

Ask with a domain filter:
    python main.py --query "What is bail?" --domain law
"""

from __future__ import annotations

import argparse
import logging
import sys

from src.config import settings
from src.pipeline import RAGPipeline


def setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Domain Q&A System powered by RAG + Local LLM",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--index", action="store_true", help="Build / rebuild the vector index.")
    group.add_argument("--query", type=str, metavar="QUESTION", help="Ask a question.")
    parser.add_argument(
        "--domain",
        choices=settings.supported_domains,
        default=None,
        help="Restrict search to a specific domain (optional).",
    )
    parser.add_argument("--log-level", default=settings.log_level, help="Logging verbosity.")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    setup_logging(args.log_level)

    pipeline = RAGPipeline()

    if args.index:
        print("Building vector index …")
        pipeline.build_index()
        print("Index built successfully.")
        return

    try:
        result = pipeline.ask(args.query, domain=args.domain)
    except ValueError as exc:
        print(f"[Error] {exc}", file=sys.stderr)
        sys.exit(1)
    except RuntimeError as exc:
        print(f"[Error] {exc}", file=sys.stderr)
        sys.exit(1)

    print("\n" + "─" * 60)
    print(f"  Answer\n{'─' * 60}")
    print(result.answer)
    if result.sources:
        print(f"\n  Sources: {', '.join(result.sources)}")
    if result.domain:
        print(f"  Domain : {result.domain}")
    print("─" * 60 + "\n")


if __name__ == "__main__":
    main()
