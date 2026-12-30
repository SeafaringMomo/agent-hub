"""The LightRAG adapter: LightRAG behind the neutral engine contract.

Everything above this package speaks `rag_core.engine_api`; everything below it
speaks LightRAG. Keeping the translation here is what lets the workbench swap
engines — a replacement adds a sibling package, and nothing above changes.

Two of LightRAG's habits need care and are handled per method:

* it owns a single event-loop thread, and driving it from that thread is
  refused, so every call that reaches LightRAG goes through `EngineCache`'s
  instance and its `_run`;
* it spells retrieval modes its own way (`mix`/`local`/`global`/`hybrid`/
  `naive`), while the contract has three neutral values. The mapping lives here
  and nowhere else.
"""
from __future__ import annotations

from rag_core.engine_api import (Document, EngineCapabilities, GraphExtraction,
                                 Hit, RAGEngine, RetrievalMode, Slice)
from rag_ingest.engines.lightrag import extraction, searching, writing
from rag_ingest.engines.lightrag.chunking import split


class LightRAGEngineAdapter(RAGEngine):
    """LightRAG as one implementation of the six-method contract."""

    name = "lightrag"

    @property
    def capabilities(self) -> EngineCapabilities:
        return EngineCapabilities(
            chunk_unit="token",
            supports_graph=True,
            supports_hybrid=True,
            modes=(RetrievalMode.VECTOR, RetrievalMode.GRAPH,
                   RetrievalMode.HYBRID),
        )

    def chunk(self, text: str, *, size: int, overlap: int) -> list[Slice]:
        """Split with LightRAG's own token chunker.

        Delegating rather than re-implementing is the point: a lookalike
        tokenizer would make the downloaded slices differ from the indexed ones,
        and every citation offset after that would be wrong.
        """
        return split(text, size=size, overlap=overlap)

    def extract_graph(self, document: Document,
                      slices: list[Slice]) -> GraphExtraction:
        """Entities and relations from the slices; writes no graph, no vectors.

        Pure on purpose: a vector-only rebuild can reuse an extraction instead
        of paying for the model again.
        """
        return extraction.extract(document, slices)

    def write_vectors(self, document: Document, slices: list[Slice]) -> int:
        """Embed and write through the storage port, replacing stale rows."""
        return writing.write_vectors(document, slices)

    def write_graph(self, document: Document, extraction: GraphExtraction) -> int:
        """Write the extraction's nodes and edges through the storage port."""
        return writing.write_graph(document, extraction)

    def search_vectors(self, query: str, *, collection: str,
                       top_k: int) -> list[Hit]:
        """Vectors only, through LightRAG's `naive` mode.

        `collection` is ignored: LightRAG resolves its own collection from the
        workspace and the embedding model at construction. The parameter exists
        because an engine that can hold several collections needs it.
        """
        return searching.search(query, collection=collection, workspace="",
                                mode=RetrievalMode.VECTOR, top_k=top_k)

    def search_hybrid(self, query: str, *, collection: str, workspace: str,
                      mode: RetrievalMode, top_k: int) -> list[Hit]:
        """Graph and vectors together, per `mode`.

        `workspace` is ignored for the same reason as `collection`: the pooled
        engine is already bound to one namespace, and rebinding it in place
        would let two concurrent requests read each other's.
        """
        return searching.search(query, collection=collection,
                                workspace=workspace, mode=mode, top_k=top_k)
