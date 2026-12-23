from __future__ import annotations

import pytest

from app.knowledge import KnowledgeBaseError, load_knowledge_base, split_documents
from tests.support import KB_DIR


def test_knowledge_base_loads_curated_documents() -> None:
    kb = load_knowledge_base(KB_DIR)

    assert len(kb.documents) >= 15
    assert len(kb.file_hashes) == len(kb.documents)
    for document in kb.documents:
        metadata = document.metadata
        assert metadata["source"].endswith(".md")
        assert metadata["title"]
        assert metadata["category"] != "general"
        assert len(kb.file_hashes[metadata["source"]]) == 64


def test_chunks_have_required_metadata_and_are_bounded() -> None:
    kb = load_knowledge_base(KB_DIR)
    chunks = split_documents(kb.documents, chunk_size=900, chunk_overlap=150)

    assert len(chunks) >= 100
    chunk_ids = [chunk.metadata["chunk_id"] for chunk in chunks]
    assert len(chunk_ids) == len(set(chunk_ids))

    for chunk in chunks:
        assert chunk.page_content.strip()
        assert len(chunk.page_content) <= 900
        for key in ("chunk_id", "source", "title", "category", "section"):
            assert chunk.metadata.get(key)


def test_get_knowledge_base_error_for_bad_directory(tmp_path) -> None:
    with pytest.raises(KnowledgeBaseError):
        load_knowledge_base(tmp_path / "does-not-exist")


def test_missing_front_matter_falls_back_to_h1_and_general(tmp_path) -> None:
    (tmp_path / "bad.md").write_text("# No front matter\n\nJust text.", encoding="utf-8")
    kb = load_knowledge_base(tmp_path)
    # Documents without front matter are still accepted using the H1 fallback.
    assert kb.documents[0].metadata["title"] == "No front matter"
    assert kb.documents[0].metadata["category"] == "general"
