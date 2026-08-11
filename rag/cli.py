"""CLI entry points for ingestion and a direct RAG question."""
from __future__ import annotations

import argparse
import json

from rag.config import settings
from rag.ingest import ingest_path
from rag.service import RAGService


def main() -> None:
    parser = argparse.ArgumentParser(description="Cost-efficient LanceDB RAG")
    subparsers = parser.add_subparsers(dest="command", required=True)
    ingest_parser = subparsers.add_parser("ingest", help="Ingest a PDF/HTML/Markdown file or folder")
    ingest_parser.add_argument("path")
    ask_parser = subparsers.add_parser("ask", help="Retrieve and answer a question")
    ask_parser.add_argument("question")
    ask_parser.add_argument("--top-k", type=int, default=settings.default_top_k)
    ask_parser.add_argument("--source-type", choices=["pdf", "html", "md"], default=None)
    args = parser.parse_args()

    if args.command == "ingest":
        print(json.dumps(ingest_path(args.path, settings), indent=2))
    else:
        print(json.dumps(RAGService(settings).ask(args.question, args.top_k, args.source_type), indent=2))


if __name__ == "__main__":
    main()
