"""Integration tests for FastAPI endpoints against the indexed knowledge base."""

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_root_and_health_endpoints(client):
    r_root = client.get("/")
    assert r_root.status_code == 200
    assert r_root.json()["status"] == "running"

    r_health = client.get("/health")
    assert r_health.status_code == 200
    body = r_health.json()
    assert body["status"] == "healthy"
    assert body["documents_indexed"] == 6
    assert body["total_chunks"] > 500


def test_documents_and_stats_endpoints(client):
    r_docs = client.get("/api/documents")
    assert r_docs.status_code == 200
    docs = r_docs.json()
    assert len(docs) == 6
    assert all(d["chunk_count"] > 0 for d in docs)

    r_stats = client.get("/api/stats")
    assert r_stats.status_code == 200
    assert r_stats.json()["total_chunks"] > 500


def test_chat_rejects_empty_question(client):
    res = client.post("/api/chat", json={"question": "   "})
    assert res.status_code == 422


def test_chat_grounded_answer_and_followup_and_abstention(client):
    session_id = "pytest_session_01"

    # Grounded personal loan foreclosure question
    r1 = client.post(
        "/api/chat",
        json={
            "question": "What is the foreclosure charge if I close my personal loan before 24 months?",
            "conversation_id": session_id,
        },
    )
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["grounded"] is True
    assert "3%" in d1["answer"]
    assert any(s["document"] == "sample_5.pdf" for s in d1["sources"])

    # Follow-up question test using memory
    r_fd = client.post(
        "/api/chat",
        json={
            "question": "What is the interest rate for a 1-year fixed deposit?",
            "conversation_id": "pytest_session_fd",
        },
    )
    assert r_fd.status_code == 200
    assert r_fd.json()["grounded"] is True

    r_fu = client.post(
        "/api/chat",
        json={
            "question": "What about senior citizens?",
            "conversation_id": "pytest_session_fd",
        },
    )
    assert r_fu.status_code == 200
    fu_data = r_fu.json()
    assert "fixed deposit" in fu_data["standalone_query"].lower()
    assert fu_data["grounded"] is True
    assert any(s["document"] == "sample_1.pdf" for s in fu_data["sources"])

    # Out-of-domain abstention test
    r_oom = client.post(
        "/api/chat",
        json={
            "question": "Does FinBase offer a 30-year home loan and what is its floating interest rate?",
            "conversation_id": "pytest_session_oom",
        },
    )
    assert r_oom.status_code == 200
    d_oom = r_oom.json()
    assert d_oom["grounded"] is False
    assert d_oom["sources"] == []

    # Clear conversation
    r_del = client.delete(f"/api/conversations/{session_id}")
    assert r_del.status_code == 200
    assert r_del.json()["cleared"] is True


def test_evaluation_endpoint(client):
    res = client.get("/api/evaluation")
    assert res.status_code == 200
    data = res.json()
    assert "primary" in data
    assert data["primary"]["summary"]["hit_at_k"] >= 0.9
