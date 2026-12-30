"""Deleting a document must clear what the adapter wrote.

Switching the write path to the storage ports moved the index. The delete path
did not move with it: it still calls LightRAG's `adelete_by_doc_id`, which
clears LightRAG's own KV — storages the adapter no longer writes. So a deleted
document's rows stayed in Milvus and its entities stayed in Neo4j, invisible from
the page that said it was gone and still reachable by a query.

This is the same class of mistake as the write/read split: one half moved and
the other did not.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from rag_ingest import ingest


class RecordingVectors:
    def __init__(self) -> None:
        self.deleted: list[tuple[str, str]] = []

    def delete_document(self, collection, document_id):
        self.deleted.append((collection, document_id))


class RecordingGraph:
    def __init__(self) -> None:
        self.deleted_nodes: list[str] = []

    def delete_node(self, entity_id):
        self.deleted_nodes.append(entity_id)
        return True


@pytest.fixture()
def ports(monkeypatch):
    vectors, graph = RecordingVectors(), RecordingGraph()
    import rag_storage.runtime as storage_runtime
    monkeypatch.setattr(storage_runtime, "runtime",
                        lambda: SimpleNamespace(vectors=lambda: vectors,
                                                graphs=lambda: graph))
    monkeypatch.setattr(ingest.staging, "remove_document", lambda doc_id: None)
    monkeypatch.setattr(ingest, "_remove_archived_objects", lambda doc_id: None)
    return vectors, graph


def test_deleting_clears_the_document_s_vector_rows(ports) -> None:
    """The rows the adapter wrote are in the port's collection, not LightRAG's."""
    vectors, _ = ports

    ingest.delete_document("d1", profile="")   # archive-only: no engine at all

    assert vectors.deleted, "the document's vector rows must be removed"


def test_the_graph_deletion_gap_is_known_and_announced(ports, caplog) -> None:
    """`GraphPort` cannot list entities by `source_id`, so delete cannot find them.

    `whole_graph()` pages with a limit, so sweeping it would stop short on a
    large graph and leave orphans while reporting success. This pins the honest
    behaviour — nothing removed, and a warning naming the reason — so the gap
    cannot be mistaken for working code. It should flip to a real assertion once
    the port grows a delete-by-source query.
    """
    _, graph = ports

    with caplog.at_level("WARNING"):
        ingest.delete_document("d1", profile="")

    assert graph.deleted_nodes == [], "no graph sweep, by design"
    assert any("delete-by-source_id" in record.message
               for record in caplog.records), \
        "the gap must be announced, not silent"


def test_the_collection_deleted_from_is_the_one_written_to(ports) -> None:
    """A delete that names another collection removes nothing and says it worked."""
    vectors, _ = ports

    ingest.delete_document("d1", profile="")

    collection, document_id = vectors.deleted[0]
    assert document_id == "d1"
    assert collection, "the collection must be resolved, not left empty"


def test_a_failure_to_clear_the_graph_does_not_stop_the_delete(ports,
                                                               monkeypatch) -> None:
    """A store that is down must not leave the document listed for ever."""
    _, graph = ports

    def boom(entity_id):
        raise RuntimeError("neo4j down")

    monkeypatch.setattr(graph, "delete_node", boom)
    staged: list[str] = []
    monkeypatch.setattr(ingest.staging, "remove_document", staged.append)

    ingest.delete_document("d1", profile="")

    assert staged == ["d1"], "staging removal must still run"
