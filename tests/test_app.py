import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


@pytest.fixture(autouse=True)
def no_key(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)


def test_app_starts_and_serves_ui():
    r = client.get("/")
    assert r.status_code == 200 and "Prototype only" in r.text


def test_health():
    j = client.get("/api/health").json()
    assert j["status"] == "ok" and j["kb_entries"] == 8 and j["llm"] == "disabled"


def test_harmless_question_returns_answer():
    j = client.post("/api/chat", json={"message": "What should I eat when pregnant?"}).json()
    assert j["answer"] and j["retrieved_entry_id"] == "nutrition"


def test_offline_mode_returns_draft_answer_without_llm():
    j = client.post("/api/chat", json={"message": "nausea in early pregnancy", "history": []}).json()
    assert j["used_llm"] is False
    assert j["retrieved_entry_id"] == "nausea_early_pregnancy"
    assert "nausea" in j["answer"].lower()
