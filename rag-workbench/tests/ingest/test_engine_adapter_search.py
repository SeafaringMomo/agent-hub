"""The adapter's two retrieval methods.

The mapping from the contract's neutral modes to LightRAG's own vocabulary is
the whole point of these tests: `HYBRID` must reach LightRAG as a mode that
actually fuses graph and vectors, not as a name it happens to accept.

The engine instance is faked here. Real retrieval needs Milvus and Neo4j and a
30-second engine construction; what this pins is the translation and the
result-shape conversion, which is where an engine swap would break silently.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from rag_core.engine_api import Hit, RetrievalMode
from rag_ingest.engines.lightrag import LightRAGEngineAdapter
from rag_ingest.engines.lightrag import searching as searching_module


class FakeRag:
    """Records what LightRAG was asked, and answers one chunk."""

    def __init__(self) -> None:
        self.queries: list[dict] = []

    async def aquery(self, question, param=None):
        self.queries.append({"question": question, "mode": param.mode,
                             "top_k": param.top_k,
                             "chunk_top_k": param.chunk_top_k})
        return "an answer"


@pytest.fixture()
def engine(monkeypatch):
    """An adapter whose engine is a recording fake on the calling thread."""
    fake = FakeRag()
    instance = SimpleNamespace(
        rag=fake,
        # `_run` normally submits to the engine's loop thread; here the fake is
        # async, so running it inline keeps the test synchronous and honest.
        _run=lambda coro: _drive(coro),
        binding=SimpleNamespace(chat_model="cm", embedding_model="em"),
    )
    monkeypatch.setattr(searching_module, "_engine", lambda: instance)
    return fake


def _drive(coro):
    import asyncio

    return asyncio.run(coro)


# ------------------------------------------------------------ mode mapping
def test_hybrid_maps_to_a_mode_that_fuses_both(engine) -> None:
    """`hybrid` in the contract must not become `naive` (vectors only)."""
    LightRAGEngineAdapter().search_hybrid(
        "问", collection="c", workspace="w", mode=RetrievalMode.HYBRID, top_k=5)

    assert engine.queries[0]["mode"] == "mix"


def test_graph_maps_to_the_entity_side(engine) -> None:
    LightRAGEngineAdapter().search_hybrid(
        "问", collection="c", workspace="w", mode=RetrievalMode.GRAPH, top_k=5)

    assert engine.queries[0]["mode"] == "local"


def test_vector_maps_to_the_vector_only_mode(engine) -> None:
    LightRAGEngineAdapter().search_hybrid(
        "问", collection="c", workspace="w", mode=RetrievalMode.VECTOR, top_k=5)

    assert engine.queries[0]["mode"] == "naive"


def test_search_vectors_does_not_consult_the_graph(engine) -> None:
    """It is the vector path, so it must not drift into a hybrid one."""
    LightRAGEngineAdapter().search_vectors(
        "问", collection="c", top_k=5)

    assert engine.queries[0]["mode"] == "naive"


def test_an_unknown_mode_is_refused() -> None:
    """A caller passing a LightRAG spelling gets a clear error, not a crash
    from deep inside the query layer."""
    with pytest.raises(ValueError, match="mode"):
        searching_module.mode_for("mix")


# ------------------------------------------------------------ result shape
def test_hits_come_back_in_the_contract_shape(monkeypatch) -> None:
    class ChunkRag:
        async def aquery(self, question, param=None):
            return {"chunks": [
                {"chunk_id": "c1", "similarity": 0.9,
                 "content": "正文", "file_path": "a.pdf", "chunk_index": 2},
            ]}

    instance = SimpleNamespace(rag=ChunkRag(), _run=_drive,
                              binding=SimpleNamespace(chat_model="cm",
                                                      embedding_model="em"))
    monkeypatch.setattr(searching_module, "_engine", lambda: instance)

    hits = LightRAGEngineAdapter().search_vectors(
        "问", collection="c", top_k=5)

    assert hits == [Hit(chunk_id="c1", score=0.9, doc_id="", doc_name="a.pdf",
                        content="正文", chunk_index=2)]
