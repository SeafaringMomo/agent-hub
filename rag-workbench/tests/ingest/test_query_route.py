"""The query route: engine for retrieval, service layer for the answer.

The six-method contract has no "generate an answer" — that is deliberate.
Retrieval is what an engine does; composing retrieved slices into an answer is
orchestration, and every engine's hits feed the same prompt. Keeping the two
apart is what lets the answer path stay put when the engine changes.

So the route is: pick the engine, ask it for hits, then ask the model to answer
over those hits. These tests pin the seam, not the prompt's wording.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from rag_core.engine_api import Hit, RetrievalMode
from rag_ingest import routes


def _hit(chunk_id: str, content: str) -> Hit:
    return Hit(chunk_id=chunk_id, score=0.9, doc_id="d1",
               doc_name="汽轮机说明书.pdf", content=content, chunk_index=0)


class FakeEngine:
    """Records the retrieval it was asked for; returns two slices."""

    name = "lightrag"

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def search_hybrid(self, query, *, collection, workspace, mode, top_k):
        self.calls.append({"query": query, "collection": collection,
                           "workspace": workspace, "mode": mode,
                           "top_k": top_k})
        return [_hit("c1", "高压缸预暖应在盘车投入后进行。"),
                _hit("c2", "冷段再热管道疏水阀须全开。")]


@pytest.fixture()
def engine(monkeypatch):
    fake = FakeEngine()
    monkeypatch.setattr(routes, "_query_engine", lambda _req: (fake, "coll", "ws"))
    routes._ENGINES = None
    spoken: list[dict] = []

    def fake_chat(model, messages, **kw):
        spoken.append({"messages": messages, "model": model})
        return SimpleNamespace(content="先投入盘车，再打开疏水阀。",
                               usage=SimpleNamespace(total_tokens=42))

    import rag_core.model_registry as registry_module
    monkeypatch.setattr(registry_module.registry, "chat", fake_chat)
    return fake, spoken


def test_retrieval_goes_through_the_adapter_not_the_old_engine() -> None:
    """The route must not reach for `lightrag_engine.get_engine()`.

    That path reads LightRAG's own KV, which a port-layer write no longer
    populates — the split that made a freshly ingested document invisible.
    """
    import inspect

    source = inspect.getsource(routes)
    assert "answer_with_sources" not in source, (
        "the answer path moved to the service layer; reaching for LightRAG's "
        "own answer call re-introduces the write/read split")


def test_the_answer_is_composed_from_the_retrieved_slices(engine) -> None:
    _, spoken = engine

    result = routes._answer_query(routes.QueryRequest(message="怎么预暖？"))

    prompt = spoken[0]["messages"][-1]["content"]
    assert "高压缸预暖应在盘车投入后进行。" in prompt, "slices must reach the prompt"
    assert result["answer"] == "先投入盘车，再打开疏水阀。"


def test_the_response_keeps_the_sources_the_page_cites(engine) -> None:
    result = routes._answer_query(routes.QueryRequest(message="问"))

    assert [source["chunk_id"] for source in result["sources"]] == ["c1", "c2"]
    assert result["sources"][0]["doc_name"] == "汽轮机说明书.pdf"


def test_the_requested_mode_reaches_the_engine(engine) -> None:
    fake, _ = engine

    routes._answer_query(routes.QueryRequest(message="问", mode="vector"))

    assert fake.calls[0]["mode"] is RetrievalMode.VECTOR


def test_a_legacy_mode_spelling_still_resolves(engine) -> None:
    """An older client sends `mix`; refusing it would strand a working page."""
    fake, _ = engine

    routes._answer_query(routes.QueryRequest(message="问", mode="mix"))

    assert fake.calls[0]["mode"] is RetrievalMode.HYBRID


def test_an_unknown_mode_is_a_422_not_a_500(engine) -> None:
    """The caller's mistake, so it is the caller's status code."""
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as raised:
        routes._answer_query(routes.QueryRequest(message="问", mode="nonsense"))

    assert raised.value.status_code == 422


def test_no_retrieved_slice_answers_without_calling_the_model(engine) -> None:
    """Nothing to ground on: say so instead of inventing an answer."""
    fake, spoken = engine
    fake.search_hybrid = lambda *a, **k: []

    result = routes._answer_query(routes.QueryRequest(message="问"))

    assert result["sources"] == []
    assert "知识库" in result["answer"]
    assert spoken == [], "an empty retrieval must not pay for a model call"
