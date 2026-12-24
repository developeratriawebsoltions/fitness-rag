from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.main import create_app
from app.prompts import INSUFFICIENT_CONTEXT_MESSAGE, OUT_OF_SCOPE_MESSAGE
from app.rag import FitnessRAG
from app.schemas import ScopeCategory
from tests.support import make_decision, make_rag, make_settings


def _client(settings, service: FitnessRAG) -> TestClient:
    return TestClient(create_app(settings=settings, service=service))


def test_health_and_readiness(settings) -> None:
    rag, _, _, _ = make_rag(settings)
    with _client(settings, rag) as client:
        health = client.get("/health")
        ready = client.get("/health/ready")
        root = client.get("/")

    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert body["index_ready"] is True
    assert body["openai_configured"] is True
    assert health.json()["documents"] == 15
    assert health.json()["chunks"] >= 100
    assert "test-key-not-real" not in health.text
    assert "api_key" not in health.json()
    assert ready.status_code == 200
    assert ready.json()["status"] == "ready"
    assert root.status_code == 200
    assert root.json()["ask"] == "POST /v1/ask"


def test_ask_in_scope_then_out_of_scope(settings) -> None:
    in_scope = make_decision(
        category=ScopeCategory.EXERCISE_TECHNIQUE,
        search_query="How do I squat with good form?",
    )
    out_of_scope = make_decision(
        in_scope=False,
        search_query="Who won the match yesterday?",
    )
    rag, _, classifier, answer_llm = make_rag(
        settings,
        decisions=[in_scope, out_of_scope],
        answer_content="Brace your trunk, keep your feet planted, and squat to a depth you can control.",
    )

    with _client(settings, rag) as client:
        first = client.post("/v1/ask", json={"question": "How do I squat with good form?"})
        second = client.post("/v1/ask", json={"question": "Who won the match yesterday?"})

    assert first.status_code == 200
    assert "text/plain" in first.headers["content-type"]
    assert "Brace your trunk" in first.text
    assert "[1]" not in first.text

    assert second.status_code == 200
    assert second.text == OUT_OF_SCOPE_MESSAGE

    assert len(classifier.calls) == 2
    assert len(answer_llm.calls) == 1


@pytest.mark.parametrize(
    ("measurement_system", "expected_instruction"),
    [
        ("us-customary", "Use US customary units by default"),
        ("metric", "Use metric units by default"),
    ],
)
def test_ask_uses_locale_and_measurement_headers(
    settings, measurement_system: str, expected_instruction: str
) -> None:
    decision = make_decision(
        category=ScopeCategory.EXERCISE_TECHNIQUE,
        search_query="How do I squat with good form?",
    )
    rag, _, _, answer_llm = make_rag(settings, decisions=decision)

    with _client(settings, rag) as client:
        response = client.post(
            "/v1/ask",
            json={"question": "How do I squat with good form?"},
            headers={
                "Accept-Language": "en-US",
                "X-Measurement-System": measurement_system,
            },
        )

    assert response.status_code == 200
    answer_system_prompt = answer_llm.calls[0][0].content
    assert "US English spelling and terminology" in answer_system_prompt
    assert expected_instruction in answer_system_prompt


def test_ask_accepts_history_and_follow_up(settings) -> None:
    decision = make_decision(
        category=ScopeCategory.HYPERTROPHY,
        search_query="How many sets per week for hypertrophy?",
    )
    rag, _, classifier, _ = make_rag(
        settings,
        decisions=decision,
        answer_content="Start with 10-20 hard sets per muscle group per week, spread across 2-3 sessions.",
    )
    payload = {
        "question": "How many sets per week?",
        "top_k": 6,
        "history": [
            {"role": "user", "content": "I want to build muscle."},
            {"role": "assistant", "content": "What equipment do you have?"},
        ],
    }

    with _client(settings, rag) as client:
        response = client.post("/v1/ask", json=payload)

    assert response.status_code == 200
    assert response.text
    assert "[1]" not in response.text
    assert "I want to build muscle." in classifier.calls[0][-1].content


@pytest.mark.parametrize(
    "payload",
    [
        {"question": ""},
        {"question": "   "},
        {"question": "x" * 1501},
        {"question": "How do I squat?", "top_k": 11},
        {"question": "How do I squat?", "top_k": 0},
        {"question": "How do I squat?", "history": [{"role": "system", "content": "hi"}]},
        {
            "question": "How do I squat?",
            "history": [{"role": "user", "content": "hi"}] * 21,
        },
        {"question": "How do I squat?", "history": [{"role": "user", "content": ""}]},
    ],
)
def test_request_validation_rejects_bad_payloads(settings, payload) -> None:
    rag, _, classifier, _ = make_rag(settings)
    with _client(settings, rag) as client:
        response = client.post("/v1/ask", json=payload)

    assert response.status_code == 422
    assert classifier.calls == []


def test_api_key_auth_supports_x_api_key_and_bearer(settings) -> None:
    protected = settings.model_copy(update={"rag_api_key": SecretStr("super-secret-key")})
    in_scope = make_decision(search_query="How do I squat with good form?")
    rag, _, _, _ = make_rag(protected, decisions=[in_scope, in_scope, in_scope])
    body = {"question": "How do I squat with good form?"}

    with _client(protected, rag) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/health").json()["auth_enabled"] is True
        assert client.post("/v1/ask", json=body).status_code == 401
        assert (
            client.post("/v1/ask", json=body, headers={"X-API-Key": "wrong"}).status_code
            == 401
        )
        assert (
            client.post(
                "/v1/ask", json=body, headers={"Authorization": "Bearer wrong"}
            ).status_code
            == 401
        )
        via_header = client.post(
            "/v1/ask", json=body, headers={"X-API-Key": "super-secret-key"}
        )
        via_bearer = client.post(
            "/v1/ask",
            json=body,
            headers={"Authorization": "Bearer super-secret-key"},
        )

    assert via_header.status_code == 200
    assert via_bearer.status_code == 200


def test_service_not_ready_returns_503(tmp_path) -> None:
    settings = make_settings(tmp_path, openai_api_key=None)
    rag = FitnessRAG(settings)

    with _client(settings, rag) as client:
        health = client.get("/health")
        ready = client.get("/health/ready")
        ask = client.post("/v1/ask", json={"question": "How do I squat?"})

    assert health.status_code == 200
    assert health.json()["status"] == "degraded"
    assert health.json()["openai_configured"] is False
    assert health.json()["detail"] == "OPENAI_API_KEY is not configured."
    assert ready.status_code == 503
    assert ask.status_code == 503
    assert "OPENAI_API_KEY" in ask.json()["detail"]


def test_scope_checker_failure_returns_503(settings) -> None:
    rag, _, _, _ = make_rag(settings, decisions=RuntimeError("classifier unavailable"))
    with _client(settings, rag) as client:
        response = client.post("/v1/ask", json={"question": "How do I squat?"})

    assert response.status_code == 503
    assert "scope checker" in response.json()["detail"].lower()


def test_answer_generation_failure_returns_502(settings) -> None:
    rag, _, _, _ = make_rag(settings, answer_error=RuntimeError("model unavailable"))
    with _client(settings, rag) as client:
        response = client.post("/v1/ask", json={"question": "How do I squat?"})

    assert response.status_code == 502
    assert "answer generator" in response.json()["detail"].lower()


def test_low_relevance_returns_insufficient_context(settings, monkeypatch) -> None:
    rag, _, _, answer_llm = make_rag(settings)
    assert rag._vector_store is not None
    sample = rag._vector_store.similarity_search_with_score("squat", k=1)[0]
    monkeypatch.setattr(
        rag._vector_store,
        "similarity_search_with_score",
        lambda query, k=4: [(sample[0], 0.95)],
    )

    with _client(settings, rag) as client:
        response = client.post("/v1/ask", json={"question": "How do I squat?"})

    assert response.status_code == 200
    assert response.text == INSUFFICIENT_CONTEXT_MESSAGE
    assert answer_llm.calls == []
