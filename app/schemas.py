"""Pydantic models used by the API and the scope classifier."""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ScopeCategory(str, Enum):
    EXERCISE_TECHNIQUE = "exercise_technique"
    WORKOUT_PROGRAMMING = "workout_programming"
    STRENGTH_TRAINING = "strength_training"
    HYPERTROPHY = "hypertrophy"
    CARDIO_CONDITIONING = "cardio_conditioning"
    MOBILITY_FLEXIBILITY = "mobility_flexibility"
    WARM_UP_COOL_DOWN = "warm_up_cool_down"
    RECOVERY = "recovery"
    INJURY_PREVENTION = "injury_prevention"
    HOME_WORKOUTS = "home_workouts"
    OTHER_FITNESS = "other_fitness"
    OUT_OF_SCOPE = "out_of_scope"


class ScopeDecision(BaseModel):
    """Structured output returned by the LLM scope classifier."""

    in_scope: bool = Field(
        description=(
            "True only if the latest user request asks for fitness/exercise guidance "
            "that this assistant is allowed to answer. Otherwise false."
        )
    )
    category: ScopeCategory = Field(
        description=(
            "Best fitness category for an in-scope request. Use out_of_scope "
            "whenever in_scope is false."
        )
    )
    search_query: str = Field(
        description=(
            "A short standalone search query for the fitness knowledge base. "
            "Resolve pronouns and follow-ups using the conversation history. "
            "Use the same language as the latest user request."
        )
    )
    reason: str = Field(
        description="One short sentence explaining the scope decision."
    )


class HistoryMessage(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)


class AskRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(
        min_length=1,
        max_length=1500,
        description="A fitness/exercise question.",
        examples=["How many sets per week should I do for hypertrophy?"],
    )
    history: list[HistoryMessage] = Field(
        default_factory=list,
        max_length=20,
        description=(
            "Optional prior conversation turns, oldest first. Used only to resolve "
            "follow-up questions and to keep answers consistent."
        ),
    )
    top_k: int | None = Field(
        default=None,
        ge=1,
        le=10,
        description="Optional retrieval depth for this request. Defaults to TOP_K.",
    )


class SourceReference(BaseModel):
    index: int = Field(description="Citation number used in the answer, e.g. [1].")
    title: str
    source: str = Field(description="Knowledge-base file name.")
    section: str
    category: str
    score: float = Field(description="Cosine similarity score after filtering.")


class AskResponse(BaseModel):
    answer: str


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    service: str
    version: str
    environment: str
    openai_configured: bool
    index_ready: bool
    auth_enabled: bool
    chat_model: str
    classifier_model: str
    embedding_model: str
    documents: int
    chunks: int
    detail: str | None = None


class ReadinessResponse(BaseModel):
    status: Literal["ready"]
    chunks: int
