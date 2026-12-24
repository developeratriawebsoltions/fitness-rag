from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from app.prompts import INSUFFICIENT_CONTEXT_MESSAGE, OUT_OF_SCOPE_MESSAGE
from app.rag import (
    AnswerGenerationError,
    FitnessRAG,
    ScopeCheckError,
)
from app.schemas import HistoryMessage, ScopeCategory
from tests.support import (
    KB_DIR,
    FakeAnswerLLM,
    KeywordEmbeddings,
    make_decision,
    make_rag,
    make_settings,
)


def test_index_builds_chunks_and_reuses_manifest(settings) -> None:
    rag, embeddings, _, _ = make_rag(settings)
    health = rag.health()
    assert health.status == "ok"
    assert health.index_ready is True
    assert health.documents == 15
    assert health.chunks >= 100
    assert embeddings.document_calls >= 1
    assert embeddings.document_count == health.chunks

    # A fresh process should reuse the persisted index without calling embeddings.
    fresh_embeddings = KeywordEmbeddings()
    reuse = FitnessRAG(
        settings,
        embeddings=fresh_embeddings,
        classifier=None,
        answer_llm=FakeAnswerLLM(),
    )
    reuse.initialize(force_reindex=False)
    assert reuse.health().index_ready is True
    assert reuse.health().chunks == health.chunks
    assert fresh_embeddings.document_calls == 0


def test_in_scope_question_returns_answer_sources_and_usage(settings) -> None:
    decision = make_decision(
        category=ScopeCategory.EXERCISE_TECHNIQUE,
        search_query="How do I squat with good form?",
    )
    rag, embeddings, classifier, answer_llm = make_rag(
        settings,
        decisions=decision,
        answer_content="Brace your trunk and squat to a controlled depth [1].",
    )

    response = rag.ask("How do I squat with good form?")

    assert "Brace your trunk" in response.answer
    assert list(response.model_dump().keys()) == ["answer"]
    assert len(classifier.calls) == 1
    assert len(answer_llm.calls) == 1
    assert embeddings.query_calls == 1

    answer_messages = answer_llm.calls[0]
    assert "US English spelling and terminology" in answer_messages[0].content
    assert "Use US customary units by default" in answer_messages[0].content
    assert "KNOWLEDGE BASE CONTEXT" in answer_messages[-1].content
    assert "How do I squat with good form?" in answer_messages[-1].content
    assert "[1]" in answer_messages[-1].content
    assert "Squat Pattern" in answer_messages[-1].content


def test_metric_measurement_system_overrides_default(settings) -> None:
    rag, _, _, answer_llm = make_rag(settings)

    rag.ask(
        "How do I squat with good form?",
        measurement_system="metric",
    )

    answer_system_prompt = answer_llm.calls[0][0].content
    assert "Use metric units by default" in answer_system_prompt


def test_follow_up_uses_classifier_search_query_and_history(settings) -> None:
    decision = make_decision(
        category=ScopeCategory.HYPERTROPHY,
        search_query="How many sets per week for hypertrophy?",
    )
    rag, _, classifier, answer_llm = make_rag(
        settings,
        decisions=decision,
        answer_content="Aim for 10-20 hard sets per muscle group per week [1].",
    )
    history = [
        HistoryMessage(role="user", content="How many sets per week should I do?"),
        HistoryMessage(role="assistant", content="It depends on your goal."),
    ]

    response = rag.ask(
        "What about for building muscle?",
        history=history,
        top_k=6,
    )

    assert list(response.model_dump().keys()) == ["answer"]
    assert response.answer

    classifier_text = classifier.calls[0][-1].content
    assert "How many sets per week should I do?" in classifier_text
    assert "What about for building muscle?" in classifier_text

    answer_messages = answer_llm.calls[0]
    # system + 2 history messages + final grounded question
    assert len(answer_messages) == 4
    assert answer_messages[1].content == "How many sets per week should I do?"
    assert answer_messages[2].content == "It depends on your goal."


def test_out_of_scope_question_is_refused_before_retrieval_or_generation(settings) -> None:
    decision = make_decision(
        in_scope=False,
        search_query="Write me a Python script",
        reason="Coding is not a fitness topic.",
    )
    rag, embeddings, classifier, answer_llm = make_rag(settings, decisions=decision)

    response = rag.ask("Write me a Python script to sort a list.")

    assert response.answer == OUT_OF_SCOPE_MESSAGE
    assert len(classifier.calls) == 1
    assert embeddings.query_calls == 0
    assert answer_llm.calls == []


def test_low_relevance_hits_return_insufficient_context_without_generation(
    settings, monkeypatch
) -> None:
    rag, _, _, answer_llm = make_rag(settings)
    assert rag._vector_store is not None
    low_hit = rag._vector_store.similarity_search_with_score("squat", k=1)[0]

    def fake_search(query: str, k: int = 4):
        return [(low_hit[0], 0.95)]  # cosine similarity 0.05 < 0.1 threshold

    monkeypatch.setattr(rag._vector_store, "similarity_search_with_score", fake_search)

    response = rag.ask("Tell me about an unrelated made-up topic.")

    assert response.answer == INSUFFICIENT_CONTEXT_MESSAGE
    assert answer_llm.calls == []


def test_classifier_failure_raises_scope_check_error(settings) -> None:
    rag, _, _, _ = make_rag(settings, decisions=RuntimeError("classifier down"))

    with pytest.raises(ScopeCheckError):
        rag.ask("How do I squat?")


def test_answer_failure_raises_answer_generation_error(settings) -> None:
    rag, _, _, _ = make_rag(settings, answer_error=RuntimeError("model down"))

    with pytest.raises(AnswerGenerationError):
        rag.ask("How do I squat?")


def test_changed_knowledge_base_triggers_reindex(settings, tmp_path: Path) -> None:
    kb_copy = tmp_path / "kb_copy"
    shutil.copytree(KB_DIR, kb_copy)
    custom_settings = settings.model_copy(update={"knowledge_base_dir": kb_copy})

    first_embeddings = KeywordEmbeddings()
    rag, _, _, _ = make_rag(custom_settings, embeddings=first_embeddings)
    original_chunks = rag.health().chunks

    (kb_copy / "16-new-topic.md").write_text(
        "---\ntitle: \"Kettlebell Swing Basics\"\ncategory: \"exercise_technique\"\n---\n"
        "# Kettlebell Swing Basics\n\n"
        "## Execution\n\n"
        "Hinge at the hips, snap them forward, and let the kettlebell float to chest height.\n",
        encoding="utf-8",
    )

    second_embeddings = KeywordEmbeddings()
    rebuilt = FitnessRAG(
        custom_settings,
        embeddings=second_embeddings,
        classifier=rag._classifier,
        answer_llm=FakeAnswerLLM(),
    )
    rebuilt.initialize(force_reindex=False)

    health = rebuilt.health()
    assert health.index_ready is True
    assert health.documents == 16
    assert health.chunks > original_chunks
    assert second_embeddings.document_calls >= 1


def test_missing_openai_key_keeps_service_degraded(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, openai_api_key=None)
    rag = FitnessRAG(settings)
    rag.initialize()

    health = rag.health()
    assert health.status == "degraded"
    assert health.openai_configured is False
    assert health.index_ready is False
    assert health.detail == "OPENAI_API_KEY is not configured."
