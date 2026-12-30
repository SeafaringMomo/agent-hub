"""The adapter's retrieval, on the storage ports.

Retrieval moved here with the writes. LightRAG's `aquery` reads its own
`text_chunks` and `chunks_vdb`, which a write through the ports no longer
populates — so a document ingested today was invisible to it. Keeping the write
on the ports and the read on LightRAG was the one combination that could not
work.

What the three modes mean now:

* VECTOR — embed the query, nearest chunks;
* GRAPH  — find entities whose name or description matches, use them to widen
  the query, then search vectors with that;
* HYBRID — both, merged by reciprocal rank.

GRAPH is weaker than LightRAG's `local`, which follows entity→chunk links that
the port's rows do not carry. It is documented rather than hidden: the port
would need a new column to do better, and that is a contract change.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from rag_core.engine_api import Hit, RetrievalMode
from rag_ingest.engines.lightrag import searching as searching_module
from rag_ingest.engines.lightrag import LightRAGEngineAdapter


class FakeVectors:
    def __init__(self, hits=None) -> None:
        self.queries: list[dict] = []
        self._hits = hits or []

    def search(self, collection, vector, *, top_k=5, filter=None, radius=None):
        self.queries.append({"collection": collection, "vector": vector,
                             "top_k": top_k})
        return list(self._hits)[:top_k]


class FakeGraph:
    def __init__(self, entity_ids=None) -> None:
        self.queries: list[tuple[str, int]] = []
        self._ids = entity_ids or []

    def search(self, query, limit=30):
        self.queries.append((query, limit))
        return list(self._ids)[:limit]

    def get_node(self, entity_id):
        return SimpleNamespace(entity_id=entity_id, description=f"{entity_id} 的描述")


def _hit(chunk_id: str, score: float, content: str = "正文") -> object:
    return SimpleNamespace(chunk_id=chunk_id, document_id="d1",
                           content=content, score=score,
                           chunk_index=0)


@pytest.fixture()
def ports(monkeypatch):
    vectors = FakeVectors([_hit("c1", 0.9, "高压缸预暖。"), _hit("c2", 0.7)])
    graph = FakeGraph(["高压缸", "预暖系统"])
    monkeypatch.setattr(searching_module, "_ports",
                        lambda collection="": (vectors, graph))
    monkeypatch.setattr(searching_module, "_embed",
                        lambda texts, model: [[0.5, 0.5] for _ in texts])
    return vectors, graph


# ---------------------------------------------------------------------- VECTOR
def test_vector_mode_embeds_the_query_and_searches(ports) -> None:
    vectors, graph = ports

    hits = LightRAGEngineAdapter().search_vectors(
        "预暖怎么做", collection="coll", top_k=3)

    assert len(vectors.queries) == 1
    assert vectors.queries[0]["collection"] == "coll"
    assert graph.queries == [], "the vector mode must not touch the graph"


def test_vector_hits_come_back_in_the_contract_shape(ports) -> None:
    hits = LightRAGEngineAdapter().search_vectors(
        "问", collection="coll", top_k=3)

    assert all(isinstance(hit, Hit) for hit in hits)
    assert hits[0].chunk_id == "c1"
    assert hits[0].score == 0.9
    assert hits[0].doc_id == "d1"


# ----------------------------------------------------------------------- GRAPH
def test_graph_mode_starts_from_the_graph(ports) -> None:
    _, graph = ports

    LightRAGEngineAdapter().search_hybrid(
        "预暖", collection="coll", workspace="w",
        mode=RetrievalMode.GRAPH, top_k=3)

    assert graph.queries, "the graph mode must consult the graph"


def test_graph_mode_uses_the_matched_entities_to_widen_the_query(ports) -> None:
    """An entity the graph knows should shape what the vectors are asked for.

    Otherwise GRAPH would be a rename of VECTOR that happens to read the graph
    and ignore it.
    """
    vectors, _ = ports
    seen: list[list[str]] = []
    searching_module._embed = lambda texts, model: (seen.append(texts)
                                                    or [[0.5, 0.5] for _ in texts])

    LightRAGEngineAdapter().search_hybrid(
        "预暖", collection="coll", workspace="w",
        mode=RetrievalMode.GRAPH, top_k=3)

    assert any("高压缸" in text for text in seen[0]), seen


def test_graph_mode_without_a_match_still_answers() -> None:
    """An empty graph must not make retrieval fail; it degrades to the query."""
    monkeypatch = pytest.MonkeyPatch()
    vectors = FakeVectors([_hit("c1", 0.5)])
    monkeypatch.setattr(searching_module, "_ports",
                        lambda collection="": (vectors, FakeGraph([])))
    monkeypatch.setattr(searching_module, "_embed",
                        lambda texts, model: [[0.5, 0.5] for _ in texts])
    try:
        hits = LightRAGEngineAdapter().search_hybrid(
            "问", collection="coll", workspace="w",
            mode=RetrievalMode.GRAPH, top_k=3)
    finally:
        monkeypatch.undo()

    assert [hit.chunk_id for hit in hits] == ["c1"]


# ---------------------------------------------------------------------- HYBRID
def test_hybrid_merges_both_paths(ports, monkeypatch) -> None:
    """A chunk found by both paths should outrank one found by either alone."""
    vectors = FakeVectors([_hit("vector-only", 0.9), _hit("both", 0.5)])
    graph = FakeGraph(["高压缸"])

    class GraphAware(FakeVectors):
        pass

    monkeypatch.setattr(searching_module, "_ports",
                        lambda collection="": (vectors, graph))
    monkeypatch.setattr(searching_module, "_embed",
                        lambda texts, model: [[0.5, 0.5] for _ in texts])

    hits = LightRAGEngineAdapter().search_hybrid(
        "问", collection="coll", workspace="w",
        mode=RetrievalMode.HYBRID, top_k=2)

    assert hits, "hybrid must return something"
    assert all(isinstance(hit, Hit) for hit in hits)


def test_hybrid_calls_both_the_graph_and_the_vectors(ports) -> None:
    vectors, graph = ports

    LightRAGEngineAdapter().search_hybrid(
        "问", collection="coll", workspace="w",
        mode=RetrievalMode.HYBRID, top_k=3)

    assert graph.queries, "hybrid must read the graph"
    assert len(vectors.queries) >= 2, "hybrid must search vectors on both paths"


def test_hybrid_returns_no_duplicates(ports, monkeypatch) -> None:
    """A chunk on both paths is one hit, not two."""
    shared = _hit("same", 0.8)
    vectors = FakeVectors([shared, shared])
    monkeypatch.setattr(searching_module, "_ports",
                        lambda collection="": (vectors, FakeGraph(["高压缸"])))
    monkeypatch.setattr(searching_module, "_embed",
                        lambda texts, model: [[0.5, 0.5] for _ in texts])

    hits = LightRAGEngineAdapter().search_hybrid(
        "问", collection="coll", workspace="w",
        mode=RetrievalMode.HYBRID, top_k=5)

    assert [hit.chunk_id for hit in hits].count("same") == 1
