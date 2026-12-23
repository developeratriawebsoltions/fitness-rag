"""Test doubles and helpers (no network or OpenAI key required)."""

from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage

from app.config import Settings
from app.rag import FitnessRAG
from app.schemas import ScopeCategory, ScopeDecision

PROJECT_ROOT = Path(__file__).resolve().parent.parent
KB_DIR = PROJECT_ROOT / "knowledge_base"

TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = {
    "the", "and", "for", "with", "how", "what", "why", "when", "who", "which",
    "should", "would", "could", "can", "does", "did", "are", "was", "were",
    "you", "your", "this", "that", "these", "those", "from", "into", "about",
    "have", "has", "had", "not", "but", "too", "very", "much", "many", "more",
    "most", "some", "any", "all", "each", "per", "use", "using", "good", "best",
    "need", "needs", "want", "will", "than", "then", "them", "they", "there",
    "their", "its", "it's", "a", "an", "to", "of", "in", "on", "at", "by",
}


def make_decision(
    *,
    in_scope: bool = True,
    category: ScopeCategory = ScopeCategory.EXERCISE_TECHNIQUE,
    search_query: str = "How do I squat with good form?",
    reason: str = "Test decision.",
) -> ScopeDecision:
    if not in_scope:
        category = ScopeCategory.OUT_OF_SCOPE
    return ScopeDecision(
        in_scope=in_scope,
        category=category,
        search_query=search_query,
        reason=reason,
    )


class KeywordEmbeddings(Embeddings):
    """Deterministic bag-of-words hashing embeddings for offline tests."""

    def __init__(self, dimensions: int = 2048) -> None:
        self.dimensions = dimensions
        self.document_calls = 0
        self.query_calls = 0
        self.document_count = 0

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for token in TOKEN_RE.findall(text.lower()):
            if len(token) < 3 or token in STOPWORDS:
                continue
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            index = int.from_bytes(digest, "big") % self.dimensions
            vector[index] += 1.0
        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0.0:
            vector[0] = 1.0
            return vector
        return [value / norm for value in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_calls += 1
        self.document_count += len(texts)
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        self.query_calls += 1
        return self._embed(text)


class FakeClassifier:
    """Returns queued ScopeDecision objects or raises a queued exception."""

    def __init__(self, decisions: Any) -> None:
        if isinstance(decisions, list):
            self._decisions = list(decisions)
        else:
            self._decisions = [decisions]
        self.calls: list[list[Any]] = []

    def invoke(self, messages: list[Any]) -> ScopeDecision:
        self.calls.append(list(messages))
        if not self._decisions:
            raise AssertionError("FakeClassifier ran out of queued decisions.")
        decision = self._decisions[0] if len(self._decisions) == 1 else self._decisions.pop(0)
        if isinstance(decision, BaseException):
            raise decision
        return decision


class FakeAnswerLLM:
    def __init__(
        self,
        content: str = "Brace your trunk and squat to a controlled depth [1].",
        *,
        error: BaseException | None = None,
    ) -> None:
        self.content = content
        self.error = error
        self.calls: list[list[Any]] = []

    def invoke(self, messages: list[Any]) -> AIMessage:
        self.calls.append(list(messages))
        if self.error is not None:
            raise self.error
        return AIMessage(
            content=self.content,
            usage_metadata={
                "input_tokens": 120,
                "output_tokens": 30,
                "total_tokens": 150,
            },
            response_metadata={"model_name": "fake-answer-model"},
        )


def make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "_env_file": None,
        "openai_api_key": "test-key-not-real",
        "openai_model": "fake-chat-model",
        "openai_classifier_model": "fake-classifier-model",
        "openai_embedding_model": "fake-embedding-model",
        "chroma_dir": tmp_path / "chroma",
        "knowledge_base_dir": KB_DIR,
        "top_k": 3,
        "min_relevance": 0.1,
        "chunk_size": 900,
        "chunk_overlap": 150,
        "rag_api_key": None,
        "environment": "test",
        "log_level": "WARNING",
    }
    values.update(overrides)
    return Settings(**values)


def make_rag(
    settings: Settings,
    *,
    decisions: Any | None = None,
    answer_content: str | None = None,
    answer_error: BaseException | None = None,
    embeddings: KeywordEmbeddings | None = None,
    initialize: bool = True,
    force_reindex: bool = True,
) -> tuple[FitnessRAG, KeywordEmbeddings, FakeClassifier, FakeAnswerLLM]:
    embeddings = embeddings or KeywordEmbeddings()
    classifier = FakeClassifier(
        decisions
        if decisions is not None
        else make_decision(search_query="How do I squat with good form?")
    )
    if answer_content is None:
        answer_llm = FakeAnswerLLM(error=answer_error)
    else:
        answer_llm = FakeAnswerLLM(content=answer_content, error=answer_error)

    service = FitnessRAG(
        settings,
        embeddings=embeddings,
        classifier=classifier,
        answer_llm=answer_llm,
    )
    if initialize:
        service.initialize(force_reindex=force_reindex)
    return service, embeddings, classifier, answer_llm
