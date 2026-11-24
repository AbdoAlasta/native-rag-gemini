"""Fresh content (quiz, flashcards, summary...): varied passages and a higher temperature. db, embeddings and Gemini
are replaced by stand-ins, so no database or network is needed."""
import random

import pytest
from fastapi.testclient import TestClient

from app import config, db, embedding, llm, main, service


def pool(n_docs=4, per_doc=10):
    """Candidate rows best first, as db.search returns them: (source, doc_id, page, content, score)."""
    rows = [(f"lec{d}.pdf", f"doc{d}", p, f"lecture {d} page {p} topic{d}x{p} word{d * 100 + p}", 0.9 - 0.001 * (p * n_docs + d))
            for p in range(per_doc) for d in range(n_docs)]
    return sorted(rows, key=lambda r: -r[4])


@pytest.fixture()
def calls(monkeypatch):
    seen = {"k": [], "gen": []}
    rows = pool()
    monkeypatch.setattr(embedding, "embed_query", lambda text: [0.0])
    monkeypatch.setattr(db, "search", lambda course, vec, k: seen["k"].append(k) or rows[:k])
    monkeypatch.setattr(config, "TOP_K", 8)
    monkeypatch.setattr(config, "MIN_SCORE", 0.6)
    monkeypatch.setattr(config, "FRESH_TEMPERATURE", 0.8)

    def fake_generate(prompt, system=None, **kw):
        seen["gen"].append(kw)
        return "Q1 [1]. Q2 [3]."
    monkeypatch.setattr(llm, "generate", fake_generate)
    return seen


def test_not_fresh_keeps_the_old_path(calls):
    out = service.answer("c1", "Make flashcards", instructions="Respond with JSON")
    again = service.answer("c1", "Make flashcards", instructions="Respond with JSON")
    best = pool()[:8]
    assert calls["k"] == [16, 16]  # TOP_K * 2, as before
    assert [r["snippet"] for r in out["references"]] == [r[3] for r in best]  # the closest passages, in order
    assert out["references"] == again["references"]
    assert calls["gen"] == [{}, {}]  # no temperature passed: the default 0.2 call


def test_fresh_varies_passages_and_raises_the_temperature(calls):
    random.seed(1)
    a = service.answer("c1", "Make flashcards", instructions="Respond with JSON", fresh=True)
    b = service.answer("c1", "Make flashcards", instructions="Respond with JSON", fresh=True)
    assert calls["k"] == [40, 40]  # wider pool: TOP_K * 5
    assert calls["gen"] == [{"temperature": 0.8}, {"temperature": 0.8}]
    sa, sb = ([r["snippet"] for r in x["references"]] for x in (a, b))
    assert len(sa) == len(sb) == 8 and sa != sb
    for refs in (a["references"], b["references"]):
        docs = [r["doc_id"] for r in refs]
        assert set(docs) == {"doc0", "doc1", "doc2", "doc3"} and max(map(docs.count, set(docs))) == 2  # spread out
        assert [r["ref"] for r in refs] == list(range(1, 9))
        assert [r["cited"] for r in refs] == [i in (1, 3) for i in range(1, 9)]  # citations match the passages used


def test_fresh_with_history_also_gets_the_temperature(calls, monkeypatch):
    monkeypatch.setattr(llm, "rewrite_question", lambda q, h, s="": q)
    service.answer("c1", "Make a quiz", history=[("What is ATP?", "Energy [1].")], instructions="JSON", fresh=True)
    assert calls["gen"] == [{"temperature": 0.8}]


def test_vary_passages_small_course_and_single_document():
    few = pool(n_docs=2, per_doc=2)
    assert sorted(service.vary_passages(list(few), 8)) == sorted(few)  # fewer chunks than TOP_K: all of them
    one = pool(n_docs=1, per_doc=20)
    got = service.vary_passages(list(one), 8, random.Random(3))
    assert len(got) == 8 and len(set(got)) == 8  # one document still fills the set
    mixed = pool(n_docs=1, per_doc=20) + [("other.pdf", "docX", 1, "other text", 0.7)]
    got = service.vary_passages(mixed, 8, random.Random(3))
    assert ("other.pdf", "docX", 1, "other text", 0.7) in got  # a second document is always included
    assert service.vary_passages([], 8) == []


def test_api_accepts_fresh_and_defaults_to_false(monkeypatch):
    seen = []
    monkeypatch.setattr(config, "SERVICE_API_KEY", "k")
    monkeypatch.setattr(service, "answer", lambda *a, **kw: seen.append(kw["fresh"]) or {"answer": "x", "references": []})
    c = TestClient(main.app)  # no lifespan: the database is not opened
    h = {"X-API-Key": "k"}
    assert c.post("/query", headers=h, json={"question": "Quiz me", "course_id": "c1", "fresh": True}).status_code == 200
    assert c.post("/query", headers=h, json={"question": "What is ATP?", "course_id": "c1"}).status_code == 200
    assert seen == [True, False]


def test_generate_sends_the_temperature_to_gemini(monkeypatch):
    from types import SimpleNamespace
    sent = []

    def generate_content(**kw):
        sent.append(kw["config"].temperature)
        return SimpleNamespace(text="ok", usage_metadata=None, prompt_feedback=None, candidates=[])
    monkeypatch.setattr(llm, "_client", SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)))
    llm.generate("q")
    llm.generate("q", temperature=0.8)
    assert sent == [0.2, 0.8]
