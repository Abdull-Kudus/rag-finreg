from fastapi.testclient import TestClient

from finrag import api
from finrag.retrieve import Hit


class FakeLLM:
    def chat(self, system: str, user: str) -> str:
        return "Incidents must be reported within 24 hours [1]."


def make_client(monkeypatch, hits):
    monkeypatch.setattr(api, "search", lambda conn, q, k, mode: hits)
    api.app.dependency_overrides[api.get_conn] = lambda: None
    api.app.dependency_overrides[api.get_llm] = lambda: FakeLLM()
    return TestClient(api.app)  # no `with`: skips the lifespan, so no database is needed


def test_ask_returns_answer_citations_and_sources(monkeypatch):
    hits = [Hit(9, "bog-cyber", 31, "Report within 24 hours.", "Cyber Directive", "Bank of Ghana", 0.5)]
    resp = make_client(monkeypatch, hits).post("/ask", json={"question": "How fast must incidents be reported?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["refused"] is False
    assert body["citations"][0]["doc_id"] == "bog-cyber" and body["citations"][0]["page"] == 31
    assert body["sources"][0]["number"] == 1 and body["sources"][0]["doc_id"] == "bog-cyber"


def test_home_serves_the_web_page(monkeypatch):
    resp = make_client(monkeypatch, []).get("/")
    assert resp.status_code == 200 and "<form" in resp.text


def test_ask_validates_input(monkeypatch):
    client = make_client(monkeypatch, [])
    assert client.post("/ask", json={"question": "hi"}).status_code == 422
    assert client.post("/ask", json={"question": "valid question", "k": 50}).status_code == 422
    assert client.post("/ask", json={"question": "valid question", "mode": "magic"}).status_code == 422
