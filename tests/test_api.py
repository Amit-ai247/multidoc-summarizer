"""API tests. The extractive path is exercised for real (it needs no key and no
network); the full path is checked only for its guards, because calling OpenAI in
a test would cost money and need a key."""

import dataclasses

import pytest
from fastapi.testclient import TestClient

from app import main

DOCS = [
    "The central bank raised interest rates by half a percent on Tuesday. Markets reacted calmly to the news.",
    "On Tuesday the central bank raised interest rates by half a percent. Analysts had expected the move.",
    "Separately, the government announced a new highway project connecting the northern cities. "
    "Construction will begin next spring and should finish within four years.",
]


@pytest.fixture(autouse=True)
def reset_limiters():
    main.visitor_limiter.reset()
    main.global_limiter.reset()


@pytest.fixture
def client():
    return TestClient(main.app)


def post(client, **kwargs):
    body = {"documents": DOCS, "mode": "extractive"}
    body.update(kwargs)
    return client.post("/api/summarize", json=body)


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and "extractive" in body["modes"]


def test_index_page_served(client):
    res = client.get("/")
    assert res.status_code == 200 and "Multi-Document Summarizer" in res.text


def test_extractive_mode_works_without_a_key(client):
    res = post(client)
    assert res.status_code == 200
    body = res.json()
    assert body["mode"] == "extractive"
    assert body["summary"]
    assert body["stats"]["documents"] == 3
    assert body["stats"]["selected_words"] <= body["stats"]["input_words"]


def test_selected_sentences_carry_document_and_score(client):
    item = post(client).json()["selected"][0]
    assert item["document"] in (1, 2, 3) and 0.0 <= item["score"] <= 1.0
    assert item["text"]


def test_redundant_fact_is_not_repeated(client):
    body = post(client, max_sentences=3).json()
    rate_hits = sum("interest" in s["text"].lower() for s in body["selected"])
    assert rate_hits <= 2


def test_full_mode_without_a_key_is_401(client, monkeypatch):
    monkeypatch.setattr(main, "settings", dataclasses.replace(main.settings, openai_api_key=None))
    assert post(client, mode="full").status_code == 401


def test_unknown_mode_rejected(client):
    assert post(client, mode="magic").status_code == 422


def test_blank_documents_rejected(client):
    assert post(client, documents=["   ", ""]).status_code == 422


def test_too_many_documents_rejected(client):
    assert post(client, documents=["text here."] * 50).status_code == 422


def test_oversized_input_rejected(client):
    assert post(client, documents=["word " * 20_000]).status_code == 422


def test_rate_limit_returns_429(client, monkeypatch):
    monkeypatch.setattr(main, "visitor_limiter", main.RateLimiter(1, 3600))
    assert post(client).status_code == 200
    res = post(client)
    assert res.status_code == 429 and "Too many" in res.json()["detail"]


def test_global_limit_caps_total_spend(client, monkeypatch):
    monkeypatch.setattr(main, "global_limiter", main.RateLimiter(1, 3600))
    assert post(client).status_code == 200
    assert post(client).status_code == 429


def test_forwarded_header_trusted_only_when_configured(monkeypatch):
    from starlette.requests import Request

    scope = {"type": "http", "headers": [(b"x-forwarded-for", b"9.9.9.9, 10.0.0.1")], "client": ("1.2.3.4", 5)}
    request = Request(scope)
    assert main.client_ip(request) == "1.2.3.4"
    monkeypatch.setattr(main, "settings", dataclasses.replace(main.settings, trust_proxy=True))
    assert main.client_ip(request) == "9.9.9.9"
