"""The adapter's two write methods, on the storage port layer.

Choosing the port layer means the adapter owns the stores: one id scheme, one
place that knows how a document is removed, and no dependence on LightRAG's
Pydantic storages. The cost is that LightRAG is no longer the owner of the
index — it extracts, and the adapter writes.

These tests fake the ports because that is the boundary the design chose: what
matters is the rows that reach them, not Milvus's behaviour.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from rag_core.engine_api import Document, Entity, GraphExtraction, Relation, Slice
from rag_ingest.engines.lightrag import writing as writing_module
from rag_ingest.engines.lightrag import LightRAGEngineAdapter


DOCUMENT = Document(doc_id="d1", filename="汽轮机说明书.pdf",
                    collection="ws_chunks_bge_m3_1024d",
                    bucket="bucket-lightrag", embedding_model="bge-m3")


def _slices() -> list[Slice]:
    return [Slice(0, "高压缸预暖。", 10, 1, "3.1 准备"),
            Slice(1, "盘车必须投入。", 8, 2, "3.2 投入条件")]


class FakeVectors:
    def __init__(self) -> None:
        self.ensured: list[tuple[str, int]] = []
        self.writes: list[dict] = []

    def ensure(self, collection, dimension):
        self.ensured.append((collection, dimension))

    def upsert(self, collection, document_id, rows, *, replace=False):
        self.writes.append({"collection": collection, "document_id": document_id,
                            "rows": rows, "replace": replace})
        return len(rows)


class FakeGraph:
    def __init__(self) -> None:
        self.node_writes: list[list] = []
        self.edge_writes: list[list] = []

    def upsert_nodes(self, nodes):
        self.node_writes.append(list(nodes))
        return len(nodes)

    def upsert_edges(self, edges):
        self.edge_writes.append(list(edges))
        return len(edges)


@pytest.fixture()
def ports(monkeypatch):
    vectors, graph = FakeVectors(), FakeGraph()
    monkeypatch.setattr(writing_module, "_ports",
                        lambda collection="": (vectors, graph))
    monkeypatch.setattr(writing_module, "_embed",
                        lambda texts, model: [[0.1, 0.2] for _ in texts])
    return vectors, graph


# --------------------------------------------------------------- write_vectors
def test_vectors_are_written_with_the_document_s_own_collection(ports) -> None:
    vectors, _ = ports

    count = LightRAGEngineAdapter().write_vectors(DOCUMENT, _slices())

    assert count == 2
    assert vectors.writes[0]["collection"] == DOCUMENT.collection
    assert vectors.writes[0]["document_id"] == "d1"


def test_each_row_carries_its_provenance(ports) -> None:
    """A citation needs the page and the section, and they come from the slice."""
    vectors, _ = ports

    LightRAGEngineAdapter().write_vectors(DOCUMENT, _slices())

    rows = vectors.writes[0]["rows"]
    assert [row.page for row in rows] == [1, 2]
    assert [row.section for row in rows] == ["3.1 准备", "3.2 投入条件"]
    assert rows[0].doc_name == "汽轮机说明书.pdf"


def test_the_embedding_model_is_recorded_on_every_row(ports) -> None:
    """Retrieval compares against it; a row without it disables that guard."""
    vectors, _ = ports

    LightRAGEngineAdapter().write_vectors(DOCUMENT, _slices())

    assert all(row.embedding_model == "bge-m3"
               for row in vectors.writes[0]["rows"])


def test_a_rewrite_replaces_rather_than_appends(ports) -> None:
    """Writing the same document twice must not double its rows."""
    vectors, _ = ports

    LightRAGEngineAdapter().write_vectors(DOCUMENT, _slices())

    assert vectors.writes[0]["replace"] is True


def test_writing_no_slices_writes_nothing(ports) -> None:
    vectors, _ = ports

    assert LightRAGEngineAdapter().write_vectors(DOCUMENT, []) == 0
    assert vectors.writes == []


# ----------------------------------------------------------------- write_graph
def _extraction() -> GraphExtraction:
    return GraphExtraction(
        entities=[Entity("高压缸", "高压缸", "EQUIPMENT", "汽轮机部件"),
                  Entity("预暖系统", "预暖系统", "SYSTEM", "启动前预热")],
        relations=[Relation("高压缸", "预暖系统", "被预热", 1.0)])


def test_graph_nodes_and_edges_are_written_separately(ports) -> None:
    """Two port calls, because a store may accept one without the other."""
    _, graph = ports

    count = LightRAGEngineAdapter().write_graph(DOCUMENT, _extraction())

    assert count == 2
    assert len(graph.node_writes) == 1
    assert len(graph.edge_writes) == 1


def test_a_node_keeps_its_type_and_description(ports) -> None:
    _, graph = ports

    LightRAGEngineAdapter().write_graph(DOCUMENT, _extraction())

    nodes = graph.node_writes[0]
    assert nodes[0].entity_id == "高压缸"
    assert nodes[0].entity_type == "EQUIPMENT"
    assert nodes[0].description == "汽轮机部件"


def test_an_edge_names_both_endpoints_and_its_weight(ports) -> None:
    _, graph = ports

    LightRAGEngineAdapter().write_graph(DOCUMENT, _extraction())

    edge = graph.edge_writes[0][0]
    assert (edge.source, edge.target) == ("高压缸", "预暖系统")
    assert edge.description == "被预热"
    assert edge.weight == 1.0


def test_nodes_record_which_document_they_came_from(ports) -> None:
    """Deleting a document has to find its contribution to the graph."""
    _, graph = ports

    LightRAGEngineAdapter().write_graph(DOCUMENT, _extraction())

    assert all(node.source_id == "d1" for node in graph.node_writes[0])
    assert all(node.file_path == "汽轮机说明书.pdf"
               for node in graph.node_writes[0])


def test_writing_an_empty_extraction_writes_nothing(ports) -> None:
    _, graph = ports

    count = LightRAGEngineAdapter().write_graph(
        DOCUMENT, GraphExtraction(entities=[], relations=[]))

    assert count == 0
    assert graph.node_writes == []
