"""Ask the fitness RAG from the command line.

Usage:
    python -m scripts.query "How many sets per week should I do for hypertrophy?"
"""

from __future__ import annotations

import argparse
import json
import sys

from app.config import get_settings
from app.rag import FitnessRAG, RAGError


def main() -> int:
    parser = argparse.ArgumentParser(description="Query the fitness RAG service.")
    parser.add_argument("question", nargs="+", help="The fitness/exercise question.")
    parser.add_argument("--top-k", type=int, default=None, help="Number of chunks to retrieve.")
    args = parser.parse_args()

    service = FitnessRAG(get_settings())
    try:
        response = service.ask(" ".join(args.question), top_k=args.top_k)
    except RAGError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(response.model_dump(), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
