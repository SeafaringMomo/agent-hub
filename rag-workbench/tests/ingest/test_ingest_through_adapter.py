"""What an ingest must make retrievable, end to end.

Every other test in this group exercises one piece. This file exists because
that was not enough: the adapter's six methods all passed while the production
ingest path still called LightRAG's `ainsert`, which writes `<doc_id>-chunk-NNN`
into LightRAG's own storages — and retrieval read the ports, which hold
`<doc_id>-<index>`. Every method worked; nothing a user ingested could be found.

So this test asserts the thing a user cares about: write a document through the
ingest strategy, then search for it through the adapter, and get it back.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from rag_core.engine_api import Hit, RetrievalMode, Slice
from rag_core.shared.settings import RunSettings
from rag_ingest.strategies import IndexRequest
from rag_ingest.strategies.lightrag_graph import LightRAGGraphStrategy


class RecordingVectors:
    """Stands in for the vector port, remembering what was written."""

    def __init__(self) -> None:
        self.rows: dict[str, list] = {}

    def ensure(self, collection, dimension):
        pass

    def upsert(self, collection, document_id, rows, *, replace=False):
        self.rows[document_id] = list(rows)
        return len(rows)

    def search(self, collection, vector, *, top_k=5, filter=None, radius=None):
        written = [row for rows in self.rows.values() for row in rows]
        return [SimpleNamespace(chunk_id=f"d1-{index}", document_id="d1",
                                content=row.content, score=0.9,
                                chunk_index=index, doc_name="a.md")
                for index, row in enumerate(written)][:top_k]


class RecordingGraph:
    def __init__(self) -> None:
        self.nodes: list = []
        self.edges: list = []

    def upsert_nodes(self, nodes):
        self.nodes.extend(nodes)
        return len(nodes)

    def upsert_edges(self, edges):
        self.edges.extend(edges)
        return len(edges)

    def search(self, query, limit=30):
        return [node.entity_id for node in self.nodes][:limit]


@pytest.fixture()
def ports(monkeypatch):
    vectors, graph = RecordingVectors(), RecordingGraph()
    import rag_storage.runtime as storage_runtime
    monkeypatch.setattr(storage_runtime, "runtime",
                        lambda: SimpleNamespace(vectors=lambda: vectors,
                                                graphs=lambda: graph))
    import rag_core.model_registry as registry_module
    monkeypatch.setattr(registry_module.registry, "embed",
                        lambda texts, model=None: [[0.1, 0.2] for _ in texts])
    return vectors, graph


def _request() -> IndexRequest:
    return IndexRequest(
        doc_id="d1", filename="a.md",
        chunks=["高压缸预暖应在盘车投入后进行。"],
        text="高压缸预暖应在盘车投入后进行。",
        manifest={"filename": "a.md", "chunker": "llm_semantic",
                  "embedding_model": "bge-m3", "chunk_size": 1200},
        targets=SimpleNamespace(resolved_milvus_database="mdb",
                                resolved_neo4j_database="ndb",
                                resolved_workspace="ws", bucket="b"),
        run=RunSettings.snapshot(), profile="full")


def test_an_ingested_document_is_written_through_the_ports(ports, monkeypatch) -> None:
    """The legs a user's document actually takes.

    Before this, the strategy called LightRAG's `ainsert`, whose rows land under
    a different id scheme in storages the read path no longer consults.
    """
    vectors, _ = ports
    _stub_extraction(monkeypatch)

    LightRAGGraphStrategy().index(_request())

    assert vectors.rows, "nothing reached the vector port"


def test_what_was_ingested_can_be_searched_back(ports, monkeypatch) -> None:
    """The whole point: write, then read, and find it."""
    from rag_ingest.engines.lightrag import LightRAGEngineAdapter

    _stub_extraction(monkeypatch)

    LightRAGGraphStrategy().index(_request())
    hits = LightRAGEngineAdapter().search_vectors(
        "预暖", collection="coll", top_k=3)

    assert hits, "a document that was just ingested must be findable"
    assert any("盘车" in hit.content for hit in hits)


def test_the_strategy_no_longer_calls_lightrags_own_insert() -> None:
    """Guard the split directly: `ainsert` is the path this work removed.

    A future refactor could quietly restore it and every test above would still
    pass while nothing a user ingested became retrievable.
    """
    import inspect

    source = inspect.getsource(LightRAGGraphStrategy.index)
    # The docstring may name the old call to explain the change; what must not
    # be there is the call itself.
    code = inspect.getsource(LightRAGGraphStrategy.index).split('"""')[-1]
    assert "index_document_lightrag(" not in code, (
        "the strategy must index through the adapter, not LightRAG's own insert")
    assert "LightRAGEngineAdapter" in source


def _stub_extraction(monkeypatch):
    """Extraction needs a live LightRAG engine; these tests are about wiring.

    Stubbed at the adapter so the strategy's own flow still runs for real.
    """
    from rag_core.engine_api import GraphExtraction
    from rag_ingest.engines.lightrag import LightRAGEngineAdapter

    monkeypatch.setattr(
        LightRAGEngineAdapter, "extract_graph",
        lambda self, document, slices: GraphExtraction(entities=[],
                                                       relations=[]))
