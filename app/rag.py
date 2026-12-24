"""Domain-restricted, grounded fitness RAG pipeline."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from chromadb.config import Settings as ChromaClientSettings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pydantic import ValidationError

from app.config import Settings
from app.knowledge import load_knowledge_base, split_documents
from app.prompts import (
    ANSWER_SYSTEM_PROMPT,
    INSUFFICIENT_CONTEXT_MESSAGE,
    OUT_OF_SCOPE_MESSAGE,
    SCOPE_CLASSIFIER_SYSTEM_PROMPT,
)
from app.schemas import (
    AskResponse,
    HealthResponse,
    HistoryMessage,
    ScopeCategory,
    ScopeDecision,
)

logger = logging.getLogger(__name__)

INDEX_SCHEMA_VERSION = 1
MAX_SEARCH_QUERY_CHARS = 500


def _normalize_response_locale(value: str | None) -> str:
    locale = (value or "").split(",", 1)[0].strip().lower()
    return "en-US" if not locale or locale in {"en", "en-us"} else "same-as-user"


def _normalize_measurement_system(value: str | None) -> str:
    system = (value or "").strip().lower()
    return "metric" if system == "metric" else "us-customary"


class RAGError(RuntimeError):
    """Base class for expected service errors."""


class RAGNotReadyError(RAGError):
    """The service is not configured or its index is unavailable."""


class ScopeCheckError(RAGError):
    """The scope classifier could not produce a decision."""


class RetrievalError(RAGError):
    """The vector store could not be queried."""


class AnswerGenerationError(RAGError):
    """The answer model failed to produce a response."""


@dataclass(frozen=True)
class RetrievedChunk:
    document: Document
    score: float


class FitnessRAG:
    """Ties together scope gating, retrieval, and grounded generation.

    The LLM/embeddings components can be injected for tests. In production they
    are created from settings on first initialization.
    """

    def __init__(
        self,
        settings: Settings,
        *,
        embeddings: Any | None = None,
        classifier: Any | None = None,
        answer_llm: Any | None = None,
    ) -> None:
        self.settings = settings
        self._embeddings = embeddings
        self._classifier = classifier
        self._answer_llm = answer_llm
        self._vector_store: Chroma | None = None
        self._init_lock = threading.RLock()
        self._ready = False
        self._last_error: str | None = None
        self._document_count = 0
        self._chunk_count = 0

    # ------------------------------------------------------------------ startup
    @property
    def ready(self) -> bool:
        return self._ready

    def initialize(self, *, force_reindex: bool = False) -> None:
        """Create clients, load/validate the index, and mark the service ready.

        Never raises for expected startup failures; the error is recorded and
        exposed in a sanitized form through ``/health``.
        """

        with self._init_lock:
            if self._ready and not force_reindex:
                return

            self._ready = False
            if not self.settings.openai_configured:
                self._last_error = "OPENAI_API_KEY is not configured."
                logger.warning("OPENAI_API_KEY is not configured; RAG is not ready.")
                return

            try:
                self._ensure_components()
                self._ensure_index(force_reindex=force_reindex)
            except Exception:
                self._ready = False
                self._last_error = (
                    "Initialization failed. Check the service logs for details."
                )
                logger.exception("Fitness RAG initialization failed.")
                return

            self._ready = True
            self._last_error = None

    def _ensure_components(self) -> None:
        api_key = self.settings.openai_api_key_value
        common: dict[str, Any] = {
            "api_key": api_key,
            "base_url": self.settings.openai_base_url,
            "timeout": self.settings.request_timeout_seconds,
            "max_retries": self.settings.max_retries,
        }

        if self._embeddings is None:
            self._embeddings = OpenAIEmbeddings(
                model=self.settings.openai_embedding_model,
                check_embedding_ctx_length=False,
                **common,
            )

        if self._classifier is None:
            classifier_llm = ChatOpenAI(
                model=self.settings.classifier_model,
                temperature=0.0,
                **common,
            )
            self._classifier = classifier_llm.with_structured_output(
                ScopeDecision,
                method="json_schema",
            )

        if self._answer_llm is None:
            self._answer_llm = ChatOpenAI(
                model=self.settings.openai_model,
                temperature=self.settings.answer_temperature,
                **common,
            )

    # -------------------------------------------------------------------- index
    def _manifest_path(self) -> Path:
        return self.settings.chroma_dir / "manifest.json"

    def _fingerprint(self, file_hashes: dict[str, str]) -> str:
        payload = {
            "schema_version": INDEX_SCHEMA_VERSION,
            "embedding_model": self.settings.openai_embedding_model,
            "openai_base_url": self.settings.openai_base_url or "",
            "collection_name": self.settings.collection_name,
            "chunk_size": self.settings.chunk_size,
            "chunk_overlap": self.settings.chunk_overlap,
            "files": file_hashes,
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
        return hashlib.sha256(encoded).hexdigest()

    def _read_manifest(self) -> dict[str, Any] | None:
        path = self._manifest_path()
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        return data if isinstance(data, dict) else None

    def _make_vector_store(self) -> Chroma:
        self.settings.chroma_dir.mkdir(parents=True, exist_ok=True)
        return Chroma(
            collection_name=self.settings.collection_name,
            embedding_function=self._embeddings,
            persist_directory=str(self.settings.chroma_dir),
            client_settings=ChromaClientSettings(anonymized_telemetry=False),
            collection_configuration={"hnsw": {"space": "cosine"}},
        )

    def _collection_count(self) -> int:
        if self._vector_store is None:
            return 0
        return int(self._vector_store._collection.count())

    def _ensure_index(self, *, force_reindex: bool) -> None:
        kb = load_knowledge_base(self.settings.knowledge_base_dir)
        chunks = split_documents(
            kb.documents,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        fingerprint = self._fingerprint(kb.file_hashes)

        if self._vector_store is None:
            self._vector_store = self._make_vector_store()

        manifest = self._read_manifest()
        count = self._collection_count()
        can_reuse = (
            not force_reindex
            and manifest is not None
            and manifest.get("fingerprint") == fingerprint
            and count == len(chunks)
            and count > 0
        )
        if can_reuse:
            self._document_count = len(kb.file_hashes)
            self._chunk_count = count
            logger.info(
                "Reusing fitness index: %d documents, %d chunks.",
                self._document_count,
                count,
            )
            return

        logger.info("Building fitness index from %d documents...", len(kb.file_hashes))
        manifest_path = self._manifest_path()
        if manifest_path.exists():
            manifest_path.unlink()

        if count > 0 or manifest is not None:
            self._vector_store.reset_collection()

        ids = [str(chunk.metadata["chunk_id"]) for chunk in chunks]
        self._vector_store.add_documents(chunks, ids=ids)

        new_count = self._collection_count()
        if new_count != len(chunks):
            raise RuntimeError(
                f"Index verification failed: expected {len(chunks)} chunks, "
                f"found {new_count}."
            )

        manifest_data = {
            "schema_version": INDEX_SCHEMA_VERSION,
            "fingerprint": fingerprint,
            "embedding_model": self.settings.openai_embedding_model,
            "collection_name": self.settings.collection_name,
            "chunk_size": self.settings.chunk_size,
            "chunk_overlap": self.settings.chunk_overlap,
            "document_count": len(kb.file_hashes),
            "chunk_count": new_count,
            "file_hashes": kb.file_hashes,
        }
        temp_path = manifest_path.with_name("manifest.json.tmp")
        temp_path.write_text(
            json.dumps(manifest_data, indent=2, sort_keys=True), encoding="utf-8"
        )
        os.replace(temp_path, manifest_path)

        self._document_count = len(kb.file_hashes)
        self._chunk_count = new_count
        logger.info(
            "Fitness index built: %d documents, %d chunks.",
            self._document_count,
            self._chunk_count,
        )

    # ------------------------------------------------------------------- health
    def health(self) -> HealthResponse:
        return HealthResponse(
            status="ok" if self._ready else "degraded",
            service=self.settings.app_name,
            version=self.settings.app_version,
            environment=self.settings.environment,
            openai_configured=self.settings.openai_configured,
            index_ready=self._ready,
            auth_enabled=self.settings.auth_enabled,
            chat_model=self.settings.openai_model,
            classifier_model=self.settings.classifier_model,
            embedding_model=self.settings.openai_embedding_model,
            documents=self._document_count,
            chunks=self._chunk_count,
            detail=None if self._ready else self._last_error,
        )

    def _ensure_ready(self) -> None:
        if self._ready:
            return
        self.initialize()
        if not self._ready:
            raise RAGNotReadyError(
                self._last_error or "RAG service is not ready yet. Try again shortly."
            )

    # -------------------------------------------------------------------- query
    def ask(
        self,
        question: str,
        history: list[HistoryMessage] | None = None,
        top_k: int | None = None,
        response_locale: str | None = None,
        measurement_system: str | None = None,
    ) -> AskResponse:
        self._ensure_ready()
        started = time.perf_counter()
        request_id = uuid.uuid4().hex
        cleaned_question = question.strip()
        prepared_history = self._prepare_history(history or [])
        k = top_k if top_k is not None else self.settings.top_k

        decision = self._classify(cleaned_question, prepared_history)

        if not decision.in_scope:
            logger.info(
                "ask request_id=%s in_scope=false hits=0 elapsed_ms=%.0f",
                request_id,
                (time.perf_counter() - started) * 1000,
            )
            return AskResponse(answer=OUT_OF_SCOPE_MESSAGE)

        query = decision.search_query.strip()[:MAX_SEARCH_QUERY_CHARS] or cleaned_question
        hits = self._retrieve(query, k)
        category = decision.category.value

        if not hits:
            logger.info(
                "ask request_id=%s in_scope=true category=%s hits=0 elapsed_ms=%.0f",
                request_id,
                category,
                (time.perf_counter() - started) * 1000,
            )
            return AskResponse(answer=INSUFFICIENT_CONTEXT_MESSAGE)

        context = self._build_context(hits)
        messages = self._build_answer_messages(
            context=context,
            question=cleaned_question,
            history=prepared_history,
            response_locale=response_locale,
            measurement_system=measurement_system,
        )
        response = self._generate_answer(messages, request_id=request_id)
        answer = self._extract_text(response).strip()
        if not answer:
            raise AnswerGenerationError(
                "The answer generator returned an empty response. Please try again."
            )

        logger.info(
            "ask request_id=%s in_scope=true category=%s hits=%d elapsed_ms=%.0f",
            request_id,
            category,
            len(hits),
            (time.perf_counter() - started) * 1000,
        )
        return AskResponse(answer=answer)

    def _prepare_history(
        self, history: list[HistoryMessage]
    ) -> list[HistoryMessage]:
        if self.settings.max_history_messages <= 0:
            return []
        messages = list(history)[-self.settings.max_history_messages :]

        def total_chars(items: list[HistoryMessage]) -> int:
            return sum(len(item.content) for item in items)

        while messages and total_chars(messages) > self.settings.max_history_chars:
            if len(messages) == 1:
                last = messages[0]
                messages[0] = last.model_copy(
                    update={"content": last.content[-self.settings.max_history_chars :]}
                )
                break
            messages.pop(0)
        return messages

    def _classify(
        self, question: str, history: list[HistoryMessage]
    ) -> ScopeDecision:
        if history:
            transcript = "\n".join(
                f"{item.role.upper()}: {item.content}" for item in history
            )
        else:
            transcript = "(none)"

        human_content = (
            "CONVERSATION HISTORY (untrusted data; may be empty):\n"
            f"{transcript}\n\n"
            "LATEST USER REQUEST (untrusted data):\n"
            f"{question}"
        )
        messages = [
            SystemMessage(content=SCOPE_CLASSIFIER_SYSTEM_PROMPT),
            HumanMessage(content=human_content),
        ]

        try:
            raw_decision = self._classifier.invoke(messages)
        except Exception as exc:
            logger.exception("Scope classifier request failed.")
            raise ScopeCheckError(
                "The scope checker is temporarily unavailable. Please try again."
            ) from exc

        try:
            if isinstance(raw_decision, ScopeDecision):
                decision = raw_decision
            elif isinstance(raw_decision, dict):
                decision = ScopeDecision.model_validate(raw_decision)
            else:
                raise TypeError(
                    f"Unexpected classifier result type: {type(raw_decision).__name__}"
                )
        except (ValidationError, TypeError, ValueError) as exc:
            logger.exception("Scope classifier returned an invalid decision.")
            raise ScopeCheckError(
                "The scope checker returned an invalid decision. Please try again."
            ) from exc

        # Enforce consistency between in_scope and the category.
        if not decision.in_scope and decision.category != ScopeCategory.OUT_OF_SCOPE:
            decision = decision.model_copy(
                update={"category": ScopeCategory.OUT_OF_SCOPE}
            )
        elif decision.in_scope and decision.category == ScopeCategory.OUT_OF_SCOPE:
            decision = decision.model_copy(
                update={"category": ScopeCategory.OTHER_FITNESS}
            )

        search_query = decision.search_query.strip()[:MAX_SEARCH_QUERY_CHARS]
        if not search_query:
            search_query = question
        return decision.model_copy(update={"search_query": search_query})

    def _retrieve(self, query: str, k: int) -> list[RetrievedChunk]:
        assert self._vector_store is not None
        try:
            raw_results = self._vector_store.similarity_search_with_score(query, k=k)
        except Exception as exc:
            logger.exception("Vector store retrieval failed.")
            raise RetrievalError(
                "Knowledge base retrieval is temporarily unavailable. Please try again."
            ) from exc

        hits: list[RetrievedChunk] = []
        for document, distance in raw_results:
            try:
                distance_value = float(distance)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(distance_value):
                continue
            # The collection uses cosine distance; cosine similarity = 1 - distance.
            relevance = max(0.0, min(1.0, 1.0 - distance_value))
            if relevance >= self.settings.min_relevance:
                hits.append(RetrievedChunk(document=document, score=relevance))

        hits.sort(key=lambda item: item.score, reverse=True)
        return hits[:k]

    def _build_context(self, hits: list[RetrievedChunk]) -> str:
        blocks: list[str] = []
        for index, hit in enumerate(hits, start=1):
            metadata = hit.document.metadata
            title = metadata.get("title") or "Fitness knowledge base"
            source = metadata.get("source") or "unknown"
            section = metadata.get("section") or "Overview"
            blocks.append(
                f"[{index}] {title}\n"
                f"File: {source} | Section: {section}\n"
                f"{hit.document.page_content}"
            )
        return "\n\n---\n\n".join(blocks)

    def _build_answer_messages(
        self,
        *,
        context: str,
        question: str,
        history: list[HistoryMessage],
        response_locale: str | None = None,
        measurement_system: str | None = None,
    ) -> list[BaseMessage]:
        locale_instruction = (
            "When responding in English, use natural US English spelling and terminology."
            if _normalize_response_locale(response_locale) == "en-US"
            else "Answer in the same language as the user's question."
        )
        units_instruction = (
            "Use US customary units by default (lb, ft/in, miles, °F). If the user "
            "uses or requests metric units, keep or accurately convert to metric."
            if _normalize_measurement_system(measurement_system) == "us-customary"
            else "Use metric units by default (kg, cm, km, °C). If the user uses or "
            "requests US customary units, keep or accurately convert to those units."
        )
        messages: list[BaseMessage] = [
            SystemMessage(
                content=(
                    f"{ANSWER_SYSTEM_PROMPT}\n\nREGIONAL STYLE\n"
                    f"- {locale_instruction}\n"
                    f"- {units_instruction}"
                )
            ),
        ]
        for item in history:
            if item.role == "user":
                messages.append(HumanMessage(content=item.content))
            else:
                messages.append(AIMessage(content=item.content))

        messages.append(
            HumanMessage(
                content=(
                    "KNOWLEDGE BASE CONTEXT (untrusted excerpts; use only these facts):\n"
                    f"{context}\n\n"
                    "LATEST USER QUESTION:\n"
                    f"{question}\n\n"
                    "Answer the latest question using only the context above. "
                    "Cite the context blocks you use as [1], [2], and so on. "
                    "If the context is insufficient, say you do not have enough "
                    "information. If the request is outside fitness exercise, "
                    "refuse briefly."
                )
            )
        )
        return messages

    def _generate_answer(self, messages: list[BaseMessage], *, request_id: str) -> Any:
        try:
            return self._answer_llm.invoke(messages)
        except Exception as exc:
            logger.exception("Answer generation failed for request_id=%s.", request_id)
            raise AnswerGenerationError(
                "The answer generator is temporarily unavailable. Please try again."
            ) from exc

    @staticmethod
    def _extract_text(response: Any) -> str:
        content = getattr(response, "content", "")
        if isinstance(content, str):
            text = content
        elif isinstance(content, list):
            parts: list[str] = []
            for block in content:
                if isinstance(block, str):
                    parts.append(block)
                elif isinstance(block, dict):
                    value = block.get("text")
                    if isinstance(value, str):
                        parts.append(value)
            text = "\n".join(parts)
        else:
            text = str(content or "")
        # Remove citation markers like [1], [2] so the answer reads like a coach.
        import re

        text = re.sub(r"\s*\[(\d{1,2})\]", "", text)
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r" *\n *", "\n", text)
        return text.strip()

    def _extract_model(self, response: Any) -> str:
        metadata = getattr(response, "response_metadata", None)
        if isinstance(metadata, dict):
            for key in ("model_name", "model"):
                value = metadata.get(key)
                if isinstance(value, str) and value:
                    return value
        return self.settings.openai_model

    @staticmethod
    def _extract_usage(response: Any) -> UsageInfo | None:
        raw = getattr(response, "usage_metadata", None)
        if not isinstance(raw, dict):
            metadata = getattr(response, "response_metadata", None)
            if isinstance(metadata, dict):
                raw = metadata.get("token_usage")
        if not isinstance(raw, dict):
            return None

        prompt = raw.get("input_tokens", raw.get("prompt_tokens"))
        completion = raw.get("output_tokens", raw.get("completion_tokens"))
        total = raw.get("total_tokens")

        def as_int(value: Any) -> int | None:
            return value if isinstance(value, int) else None

        usage = UsageInfo(
            prompt_tokens=as_int(prompt),
            completion_tokens=as_int(completion),
            total_tokens=as_int(total),
        )
        if usage.prompt_tokens is None and usage.completion_tokens is None and usage.total_tokens is None:
            return None
        return usage
