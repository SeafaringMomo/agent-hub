"""The whole lifecycle: written, found, deleted, gone.

Each half of this was tested on its own and each half passed while the system
did not work. Ingest wrote through LightRAG's storages and retrieval read the
ports, so nothing a user ingested was findable. Then the write moved and delete
did not, so a deleted document stayed in the index and a query still found it.

Both bugs had the same shape — one path moved, its counterpart did not — and
neither was visible to a test that exercised one path at a time. So this file
follows a document through all three: ingest it, find it, delete it, and check
that it is really gone.

The store is a fake that behaves like the ports: `upsert` stores rows keyed by
document, `search` returns what is stored, `delete_document` removes them. A
delete that forgets the port therefore leaves the row behind and the final
assertion sees it.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from rag_core.shared.settings import RunSettings
from rag_ingest import ingest
from rag_ingest.engines.lightrag import LightRAGEngineAdapter
from rag_ingest.strategies import IndexRequest
from rag_ingest.strategies.lightrag_graph import LightRAGGraphStrategy


class FakeVectors:
    """A vector store that keeps what it is given and honours deletes."""

    def __init__(self) -> None:
        self.rows: dict[str, list] = {}

    def ensure(self, collection, dimension):
        pass

    def upsert(self, collection, document_id, rows, *, replace=False):
        self.rows[document_id] = list(rows)
        return len(rows)

    def delete_document(self, collection, document_id):
        self.rows.pop(document_id, None)

    def search(self, collection, vector, *, top_k=5, filter=None, radius=None):
        hits = []
        for document_id, rows in self.rows.items():
            for index, row in enumerate(rows):
                hits.append(SimpleNamespace(
                    chunk_id=f"{document_id}-{index}", document_id=document_id,
                    content=row.content, score=0.9, chunk_index=index,
                    doc_name=row.doc_name or ""))
        return hits[:top_k]


class FakeGraph:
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

    def delete_node(self, entity_id):
        before = len(self.nodes)
        self.nodes = [node for node in self.nodes if node.entity_id != entity_id]
        return len(self.nodes) != before


@pytest.fixture()
def store(monkeypatch):
    """The whole storage layer as one fake, shared by ingest and retrieval."""
    vectors, graph = FakeVectors(), FakeGraph()
    import rag_storage.runtime as storage_runtime
    monkeypatch.setattr(storage_runtime, "runtime",
                        lambda: SimpleNamespace(vectors=lambda: vectors,
                                                graphs=lambda: graph))
    import rag_core.model_registry as registry_module
    monkeypatch.setattr(registry_module.registry, "embed",
                        lambda texts, model=None: [[0.1, 0.2] for _ in texts])
    # The archive/object/staging side is not what this file is about.
    monkeypatch.setattr(ingest, "_remove_archived_objects", lambda doc_id: None)
    monkeypatch.setattr(ingest.staging, "remove_document", lambda doc_id: None)
    return vectors, graph


def _index(monkeypatch, doc_id: str = "d1") -> None:
    """Put one document through the real ingest strategy."""
    from rag_core.engine_api import GraphExtraction, Entity

    monkeypatch.setattr(
        LightRAGEngineAdapter, "extract_graph",
        lambda self, document, slices: GraphExtraction(
            entities=[Entity("高压缸", "高压缸", "EQUIPMENT", "汽轮机部件")],
            relations=[]))

    LightRAGGraphStrategy().index(IndexRequest(
        doc_id=doc_id, filename="a.md",
        chunks=["高压缸预暖应在盘车投入后进行。"],
        text="高压缸预暖应在盘车投入后进行。",
        manifest={"filename": "a.md", "embedding_model": "bge-m3"},
        targets=SimpleNamespace(resolved_milvus_database="mdb",
                                resolved_neo4j_database="ndb",
                                resolved_workspace="ws", bucket="b"),
        run=RunSettings.snapshot(), profile="full"))


def test_a_document_can_be_found_after_it_is_ingested(store, monkeypatch) -> None:
    _index(monkeypatch)

    hits = LightRAGEngineAdapter().search_vectors(
        "预暖", collection="coll", top_k=3)

    assert hits, "an ingested document must be findable"
    assert any("盘车" in hit.content for hit in hits)


def test_a_deleted_document_is_no_longer_found(store, monkeypatch) -> None:
    """The assertion the two half-fixes each failed.

    With the write on the ports and delete still on LightRAG's KV, the row
    survived and this returned a hit for a document the page called deleted.
    """
    _index(monkeypatch)
    assert LightRAGEngineAdapter().search_vectors(
        "预暖", collection="coll", top_k=3), "precondition: it was findable"

    ingest.delete_document("d1", profile="")

    assert LightRAGEngineAdapter().search_vectors(
        "预暖", collection="coll", top_k=3) == [], \
        "a deleted document must not come back from a query"


def test_deleting_one_document_leaves_another_alone(store, monkeypatch) -> None:
    """A delete keyed on the wrong thing would wipe the collection."""
    _index(monkeypatch, doc_id="d1")
    _index(monkeypatch, doc_id="d2")

    ingest.delete_document("d1", profile="")

    hits = LightRAGEngineAdapter().search_vectors(
        "预暖", collection="coll", top_k=10)
    assert hits, "the other document must survive"
    assert {hit.doc_id for hit in hits} == {"d2"}


def test_ingesting_the_same_document_twice_does_not_double_it(store,
                                                              monkeypatch) -> None:
    """Re-indexing is an update, and the port's `replace` is what makes it one."""
    _index(monkeypatch)
    _index(monkeypatch)

    hits = LightRAGEngineAdapter().search_vectors(
        "预暖", collection="coll", top_k=10)

    assert len(hits) == 1, f"a re-ingest doubled the rows: {hits}"
