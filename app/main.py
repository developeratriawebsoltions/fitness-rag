"""FastAPI application exposing the fitness-only RAG API."""

import logging
import secrets
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
from fastapi.security import APIKeyHeader
from starlette.concurrency import run_in_threadpool

from app.config import Settings, get_settings
from app.rag import (
    AnswerGenerationError,
    FitnessRAG,
    RAGNotReadyError,
    RetrievalError,
    ScopeCheckError,
)
from app.schemas import (
    AskRequest,
    AskResponse,
    HealthResponse,
    ReadinessResponse,
)

logger = logging.getLogger(__name__)

API_DESCRIPTION = """\
A **fitness-exercise-only** retrieval-augmented generation (RAG) API.

**Scope:** exercise technique, workout programming, strength/hypertrophy/cardio
training, mobility, warm-ups, recovery from training, and exercise-related injury
prevention. Nutrition, medical diagnosis/treatment, and all non-fitness topics are
refused.

Every in-scope answer is grounded in the curated knowledge base and returns its
sources. Off-topic requests are blocked before retrieval by an LLM scope gate;
retrieved chunks must also pass a relevance threshold.
"""

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def _configure_logging(settings: Settings) -> None:
    level = getattr(logging, settings.log_level.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )
    logging.getLogger("app").setLevel(level)


def create_app(
    settings: Settings | None = None,
    service: FitnessRAG | None = None,
) -> FastAPI:
    """Create the FastAPI app. ``service`` can be injected for tests."""

    if settings is None:
        settings = service.settings if service is not None else get_settings()
    rag = service or FitnessRAG(settings)
    _configure_logging(settings)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        await run_in_threadpool(rag.initialize)
        yield

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=API_DESCRIPTION,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )
    app.state.rag = rag
    app.state.settings = settings

    if settings.cors_origin_list:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origin_list,
            allow_credentials=False,
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=[
                "Content-Type",
                "X-API-Key",
                "Authorization",
                "Accept-Language",
                "X-Measurement-System",
            ],
        )

    def require_api_key(
        x_api_key: Annotated[str | None, Depends(api_key_header)] = None,
        authorization: Annotated[str | None, Header()] = None,
    ) -> None:
        """Validate X-API-Key or Authorization: Bearer when RAG_API_KEY is set."""

        expected = settings.rag_api_key_value
        if expected is None:
            return

        provided: str | None = None
        if x_api_key and x_api_key.strip():
            provided = x_api_key.strip()
        elif authorization:
            scheme, _, token = authorization.partition(" ")
            if scheme.lower() == "bearer" and token.strip():
                provided = token.strip()

        if not provided or not secrets.compare_digest(
            provided.encode("utf-8"), expected.encode("utf-8")
        ):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing API key.",
                headers={"WWW-Authenticate": "Bearer"},
            )

    @app.get("/", include_in_schema=False)
    def root() -> dict[str, str]:
        return {
            "service": settings.app_name,
            "version": settings.app_version,
            "docs": "/docs",
            "health": "/health",
            "ask": "POST /v1/ask",
        }

    @app.get("/health", response_model=HealthResponse, tags=["Health"])
    def health() -> HealthResponse:
        """Liveness and configuration summary (always HTTP 200 while running)."""

        return rag.health()

    @app.get("/health/ready", response_model=ReadinessResponse, tags=["Health"])
    def ready() -> ReadinessResponse:
        """Readiness probe used by Docker: 200 only when the index is usable."""

        current = rag.health()
        if current.status != "ok":
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=current.detail or "Service is not ready.",
            )
        return ReadinessResponse(status="ready", chunks=current.chunks)

    @app.post(
        "/v1/ask",
        response_class=PlainTextResponse,
        tags=["Fitness RAG"],
        summary="Ask a fitness/exercise question",
    )
    def ask(
        payload: AskRequest,
        _: Annotated[None, Depends(require_api_key)],
        accept_language: Annotated[
            str | None, Header(alias="Accept-Language")
        ] = None,
        measurement_system: Annotated[
            str | None, Header(alias="X-Measurement-System")
        ] = None,
    ) -> PlainTextResponse:
        try:
            result = rag.ask(
                question=payload.question,
                history=payload.history,
                top_k=payload.top_k,
                response_locale=accept_language,
                measurement_system=measurement_system,
            )
            return PlainTextResponse(result.answer)
        except RAGNotReadyError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
            ) from exc
        except (ScopeCheckError, RetrievalError) as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
            ) from exc
        except AnswerGenerationError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)
            ) from exc

    return app


app = create_app()
