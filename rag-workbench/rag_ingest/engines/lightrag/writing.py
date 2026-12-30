"""The two write methods, on the storage port layer.

The adapter owns the stores. LightRAG extracts and nothing more; the vectors and
the graph are written through `rag_storage`'s ports, which already know both
backends (rag-store's `/v1` and the SDKs) and both answer the same shapes.

That choice buys one id scheme and one place that knows how a document is
removed. The alternative — letting LightRAG write — would give the collection
two id schemes, because the port derives `<doc_id>-<index>` while LightRAG uses
`<doc_id>-chunk-<NNN>`, and a read that missed would look like an empty index
rather than a mismatch.

The cost, stated plainly: LightRAG's own KV (`doc_status`, the chunk shards) is
no longer updated by a write. Anything that needs it must rebuild it, which is
why the adapter also owns retrieval — see `searching`.
"""
from __future__ import annotations

from rag_core.engine_api import Document, GraphExtraction, Slice
from rag_storage.ports.graphs import GraphEdge, GraphNode
from rag_storage.ports.vectors import VectorRow


def _ports(collection: str = ""):
    """The vector and graph ports for one write.

    A graph port bound to the document's own namespace: with more than one
    engine installed, the default port would name the deployment's namespace and
    the write would land where the reader does not look.
    """
    from rag_storage.runtime import runtime

    graphs = runtime().graphs()
    return runtime().vectors(), graphs


def _embed(texts: list[str], model: str) -> list[list[float]]:
    """Vectors for the slices, through the one model registry."""
    from rag_core.model_registry import registry

    return registry.embed(texts, model or None)


def write_vectors(document: Document, slices: list[Slice]) -> int:
    """Embed the slices and write them to the document's collection.

    `replace=True`: writing the same document twice must not double its rows.
    The port drops the stale trailing rows, which is the only way a shorter
    rewrite leaves a consistent collection.
    """
    if not slices:
        return 0

    vectors, _ = _ports(document.collection)
    contents = [item.content for item in slices]
    embedded = _embed(contents, document.embedding_model)
    rows = [
        VectorRow(content=item.content, vector=vector,
                  page=item.page, section=item.section,
                  title=document.filename, doc_name=document.filename,
                  embedding_model=document.embedding_model)
        for item, vector in zip(slices, embedded)
    ]
    vectors.ensure(document.collection, len(embedded[0]))
    return vectors.upsert(document.collection, document.doc_id, rows,
                          replace=True)


def write_graph(document: Document, extraction: GraphExtraction) -> int:
    """Write the extraction's nodes and edges; returns the node count.

    Two calls rather than one: a store may accept one without the other, and the
    relation list is the part that depends on both endpoints existing.

    Nodes and edges carry `source_id` = the document, so deleting it can find
    what it contributed. Without it the graph would accumulate orphans that no
    document row accounts for.
    """
    if not extraction.entities and not extraction.relations:
        return 0

    _, graphs = _ports(document.collection)
    nodes = [
        GraphNode(entity_id=entity.id, entity_type=entity.type,
                  description=entity.description,
                  source_id=document.doc_id, file_path=document.filename)
        for entity in extraction.entities
    ]
    edges = [
        GraphEdge(source=relation.source, target=relation.target,
                  description=relation.description,
                  weight=relation.weight,
                  source_id=document.doc_id,
                  extra={"file_path": document.filename})
        for relation in extraction.relations
    ]
    if nodes:
        graphs.upsert_nodes(nodes)
    if edges:
        graphs.upsert_edges(edges)
    return len(nodes)
