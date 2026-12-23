"""Build or refresh the Chroma fitness index from the knowledge base.

Usage:
    python -m scripts.ingest
    python -m scripts.ingest --force
"""

from __future__ import annotations

import argparse
import json
import sys

from app.config import get_settings
from app.rag import FitnessRAG


def main() -> int:
    parser = argparse.ArgumentParser(description="Ingest the fitness knowledge base.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rebuild the index even if the existing manifest matches.",
    )
    args = parser.parse_args()

    service = FitnessRAG(get_settings())
    service.initialize(force_reindex=args.force)
    health = service.health()
    print(json.dumps(health.model_dump(), indent=2))
    if not health.index_ready:
        print(
            "Indexing did not complete. Check OPENAI_API_KEY and the error above.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
