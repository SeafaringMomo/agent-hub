"""The engine registry and router.

Two engines can be installed at once, so something has to answer "which one".
The rules are: an engine you name wins; otherwise the document's own engine;
otherwise the deployment default. A query that would span two engines is
refused, because a score from a vector index and a score from a graph index are
not on the same scale and a merged ranking would be a guess dressed as an
answer.
"""
from __future__ import annotations

import pytest

from rag_core import engine_api
from rag_ingest.engines import (EngineNotFound, EngineRegistry, EngineRouter,
                                 MixedEngineQuery)


class StubEngine(engine_api.RAGEngine):
    """The smallest engine that satisfies the contract."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.chunks_seen: list[str] = []

    def chunk(self, text, *, size, overlap):
        return [engine_api.Slice(0, text, None, None, None)]

    def extract_graph(self, document, slices):
        return engine_api.GraphExtraction(entities=[], relations=[])

    def write_vectors(self, document, slices):
        self.chunks_seen = [s.content for s in slices]
        return len(slices)

    def write_graph(self, document, extraction):
        return len(extraction.entities)

    def search_vectors(self, query, *, collection, top_k):
        return []

    def search_hybrid(self, query, *, collection, workspace, mode, top_k):
        return []


# ------------------------------------------------------------------ registry
def test_a_registered_engine_can_be_fetched_by_name() -> None:
    registry = EngineRegistry()
    engine = StubEngine("lightrag")

    registry.register(engine)

    assert registry.get("lightrag") is engine
    assert registry.names() == ["lightrag"]


def test_an_unknown_engine_is_named_in_the_error() -> None:
    """The message must say what is installed, not just "not found"."""
    registry = EngineRegistry()
    registry.register(StubEngine("lightrag"))

    with pytest.raises(EngineNotFound, match="lightrag"):
        registry.get("weknora")


def test_registering_an_unnamed_engine_is_refused() -> None:
    """A nameless engine could be fetched by nobody and would shadow nothing."""
    with pytest.raises(ValueError, match="name"):
        EngineRegistry().register(StubEngine(""))


def test_the_first_registered_engine_becomes_the_default() -> None:
    """A fresh install has one engine; the router must still answer."""
    registry = EngineRegistry()
    first = StubEngine("lightrag")
    registry.register(first)
    registry.register(StubEngine("agentic-rag"))

    assert registry.default() is first


def test_an_empty_registry_cannot_answer() -> None:
    """Failing loudly beats a router that silently returns None."""
    with pytest.raises(EngineNotFound):
        EngineRegistry().default()


# -------------------------------------------------------------------- router
def test_a_named_engine_wins_over_everything_else() -> None:
    registry = EngineRegistry()
    lightrag, other = StubEngine("lightrag"), StubEngine("other")
    registry.register(lightrag)
    registry.register(other)
    router = EngineRouter(registry, document_engine=lambda _doc: "other")

    assert router.for_query(engine="lightrag", doc_ids=["d1"]) is lightrag


def test_without_a_name_the_document_decides() -> None:
    """A document indexed by one engine cannot be read by another."""
    registry = EngineRegistry()
    lightrag, other = StubEngine("lightrag"), StubEngine("other")
    registry.register(lightrag)
    registry.register(other)
    router = EngineRouter(registry, document_engine=lambda doc: "other" if doc == "d1" else "")

    assert router.for_query(doc_ids=["d1"]) is other


def test_a_document_with_no_engine_falls_back_to_the_default() -> None:
    registry = EngineRegistry()
    lightrag = StubEngine("lightrag")
    registry.register(lightrag)
    router = EngineRouter(registry, document_engine=lambda _doc: "")

    assert router.for_query(doc_ids=["unknown"]) is lightrag


def test_a_query_spanning_two_engines_is_refused() -> None:
    """Two index structures, two score scales; a merged ranking would be a guess.

    The error names both engines so the caller can split the query instead of
    wondering which one was rejected.
    """
    registry = EngineRegistry()
    registry.register(StubEngine("lightrag"))
    registry.register(StubEngine("other"))
    owners = {"d1": "lightrag", "d2": "other"}
    router = EngineRouter(registry, document_engine=lambda doc: owners.get(doc, ""))

    with pytest.raises(MixedEngineQuery, match="lightrag.*other|other.*lightrag"):
        router.for_query(doc_ids=["d1", "d2"])


def test_no_documents_and_no_name_uses_the_default() -> None:
    registry = EngineRegistry()
    lightrag = StubEngine("lightrag")
    registry.register(lightrag)
    router = EngineRouter(registry, document_engine=lambda _doc: "")

    assert router.for_query() is lightrag


def test_documents_from_one_engine_are_fine() -> None:
    """The common case: several documents, all from the same engine."""
    registry = EngineRegistry()
    lightrag = StubEngine("lightrag")
    registry.register(lightrag)
    router = EngineRouter(registry, document_engine=lambda _doc: "lightrag")

    assert router.for_query(doc_ids=["d1", "d2", "d3"]) is lightrag


def test_a_named_engine_skips_the_document_lookup() -> None:
    """Naming an engine must not query the ledger at all.

    A caller that already knows the engine should not pay for a document read,
    and a broken lookup must not break a query that did not need it.
    """
    registry = EngineRegistry()
    registry.register(StubEngine("lightrag"))
    calls: list[str] = []

    def lookup(doc: str) -> str:
        calls.append(doc)
        raise AssertionError("document_engine must not be called")

    router = EngineRouter(registry, document_engine=lookup)

    assert router.for_query(engine="lightrag", doc_ids=["d1"]) is not None
    assert calls == []
