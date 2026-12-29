"""The engine contract: what any RAG engine must be able to do.

These tests use a fake engine on purpose. They pin that the contract is
implementable without LightRAG, and that a caller reaching an engine through the
registry only ever touches the six methods and the capability declaration.

The point of the contract is that replacing LightRAG costs a new adapter and no
change at the call sites, so a test that needs LightRAG to run would be testing
the wrong boundary.
"""
from __future__ import annotations

import pytest

from rag_core import engine_api


# --------------------------------------------------------------- the shapes
def test_a_slice_carries_what_the_splitter_knows() -> None:
    """Slices are the unit every write and every citation starts from."""
    slice_ = engine_api.Slice(index=0, content="正文", tokens=12,
                              page=3, section="3.2 预暖阶段")

    assert slice_.index == 0
    assert slice_.tokens == 12
    assert slice_.page == 3
    assert slice_.section == "3.2 预暖阶段"


def test_a_slice_may_carry_no_token_count() -> None:
    """The character chunker does not count tokens; `None`, not 0."""
    assert engine_api.Slice(index=0, content="x", tokens=None,
                            page=None, section=None).tokens is None


def test_an_extraction_holds_entities_and_relations_separately() -> None:
    """Two lists, not one graph blob: a store may write either or both."""
    entity = engine_api.Entity(id="e1", name="高压缸", type="EQUIPMENT",
                               description="汽轮机部件")
    relation = engine_api.Relation(source="e1", target="e2",
                                   description="预暖对象", weight=1.0)
    extraction = engine_api.GraphExtraction(entities=[entity], relations=[relation])

    assert extraction.entities == [entity]
    assert extraction.relations == [relation]


def test_a_document_names_the_stores_it_belongs_to() -> None:
    """A write must not have to guess its collection or bucket.

    With more than one engine installed, each has its own namespace; an adapter
    that fell back to a default would write into the wrong one.
    """
    document = engine_api.Document(doc_id="d1", filename="a.pdf",
                                   collection="ws_chunks_m_3d",
                                   bucket="bucket-lightrag",
                                   embedding_model="bge-m3")

    assert document.collection == "ws_chunks_m_3d"
    assert document.bucket == "bucket-lightrag"


def test_a_hit_uses_a_neutral_shape() -> None:
    """Callers must not have to read LightRAG's own result objects."""
    hit = engine_api.Hit(chunk_id="c1", score=0.9, doc_id="d1",
                         doc_name="a.pdf", content="正文", chunk_index=0)

    assert hit.score == 0.9
    assert hit.doc_name == "a.pdf"


def test_retrieval_modes_are_neutral() -> None:
    """Three values an engine maps onto its own mechanism.

    LightRAG says `mix`; another engine will say something else. The frontend
    sends these, so an engine swap must not rename them.
    """
    assert {mode.value for mode in engine_api.RetrievalMode} == {
        "vector", "graph", "hybrid"}


# ------------------------------------------------------------ the interface
def test_an_engine_must_implement_all_six_methods() -> None:
    """A partial engine is not an engine.

    `capabilities` says what is *useful* to call on a given engine; it does not
    excuse a missing method. Without this, the registry would accept anything
    with a `name`.
    """
    for method in ("chunk", "extract_graph", "write_vectors", "write_graph",
                   "search_vectors", "search_hybrid"):
        assert hasattr(engine_api.RAGEngine, method), method

    class Incomplete(engine_api.RAGEngine):
        name = "incomplete"

    # Defining the subclass is legal; *instantiating* it is what must fail.
    with pytest.raises(TypeError):
        Incomplete()


def test_a_complete_engine_can_be_instantiated() -> None:
    class Complete(engine_api.RAGEngine):
        name = "complete"

        def chunk(self, text, *, size, overlap):
            return []

        def extract_graph(self, document, slices):
            return engine_api.GraphExtraction(entities=[], relations=[])

        def write_vectors(self, document, slices):
            return 0

        def write_graph(self, document, extraction):
            return 0

        def search_vectors(self, query, *, collection, top_k):
            return []

        def search_hybrid(self, query, *, collection, workspace, mode, top_k):
            return []

    engine = Complete()

    assert engine.name == "complete"
    assert engine.capabilities.chunk_unit == "token"


def test_capabilities_default_to_the_conservative_reading() -> None:
    """An engine that declares nothing is assumed to do the least."""
    class Minimal(engine_api.RAGEngine):
        name = "minimal"

        def chunk(self, text, *, size, overlap):
            return []

        def extract_graph(self, document, slices):
            raise engine_api.EngineUnsupported("no extraction")

        def write_vectors(self, document, slices):
            return 0

        def write_graph(self, document, extraction):
            raise engine_api.EngineUnsupported("no graph")

        def search_vectors(self, query, *, collection, top_k):
            return []

        def search_hybrid(self, query, *, collection, workspace, mode, top_k):
            return []

    capabilities = Minimal().capabilities

    assert capabilities.supports_graph is False
    assert capabilities.supports_hybrid is False
    assert capabilities.modes == (engine_api.RetrievalMode.VECTOR,)


def test_an_unsupported_capability_raises_rather_than_returning_empty() -> None:
    """Silently empty is indistinguishable from "nothing matched"."""
    class NoGraph(engine_api.RAGEngine):
        name = "no-graph"

        def chunk(self, text, *, size, overlap):
            return []

        def extract_graph(self, document, slices):
            raise engine_api.EngineUnsupported("this engine has no extraction")

        def write_vectors(self, document, slices):
            return 0

        def write_graph(self, document, extraction):
            return 0

        def search_vectors(self, query, *, collection, top_k):
            return []

        def search_hybrid(self, query, *, collection, workspace, mode, top_k):
            return []

    with pytest.raises(engine_api.EngineUnsupported):
        NoGraph().extract_graph(engine_api.Document("d", "f", "c", "b", "m"), [])
