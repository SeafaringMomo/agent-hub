"""Retrieval, on the storage ports.

Retrieval moved here when the writes did. LightRAG's `aquery` reads its own
`text_chunks` and `chunks_vdb`; a write through the ports no longer populates
them, so a document ingested today was invisible to it. Write-through-ports plus
read-through-LightRAG was the one combination that could not work.

The three contract modes, and what each means now:

* **VECTOR** — embed the query, take the nearest chunks. No graph read.
* **GRAPH** — find entities whose name or description matches the query, fold
  them into the query text, then search vectors with that widened query.
* **HYBRID** — run both and merge by reciprocal rank.

**GRAPH is weaker than LightRAG's `local`, on purpose and visibly.** `local`
follows entity→chunk links stored alongside the index; the port's vector rows
carry no such link, so there is nothing to follow. Adding one is a contract
change to `VectorRow`, not a patch here. Until then GRAPH is "the graph tells me
which concepts are relevant, and I search for those".

Fusion is reciprocal rank, not score arithmetic: a cosine similarity and a graph
match count live on different scales, and adding them would need a weight that
means nothing outside this file. RRF only uses each path's *ordering*, so a
change to either side's scoring cannot silently rebalance the result.
"""
from __future__ import annotations

from rag_core.engine_api import Hit, RetrievalMode

# How many candidates each path contributes before the merge. A wider pool than
# `top_k` so a chunk that only one path ranks highly can still surface.
_CANDIDATE_FACTOR = 4
# RRF's damping. 60 is the value the original paper uses; it keeps the head of
# each list from dominating entirely.
_RRF_K = 60


def _ports(collection: str = ""):
    """The vector and graph ports for one read."""
    from rag_storage.runtime import runtime

    return runtime().vectors(), runtime().graphs()


def _embed(texts: list[str], model: str = "") -> list[list[float]]:
    """Vectors for a query, through the one model registry."""
    from rag_core.model_registry import registry

    return registry.embed(texts, model or None)


def mode_for(mode: RetrievalMode | str) -> RetrievalMode:
    """A contract mode, from the enum or its value.

    An unknown value is refused here rather than forwarded. LightRAG's own
    spellings (`mix`, `local`, `naive`) are no longer valid: they named modes
    that no longer exist, and accepting them would let a stale caller silently
    get a different search from the one it asked for.
    """
    try:
        return RetrievalMode(mode)
    except ValueError:
        raise ValueError(
            f"unknown retrieval mode {mode!r}; expected one of "
            f"{', '.join(item.value for item in RetrievalMode)}") from None


def _hits(hits) -> list[Hit]:
    """Port hits as contract hits."""
    return [
        Hit(chunk_id=item.chunk_id, score=float(item.score or 0.0),
            doc_id=item.document_id,
            doc_name=getattr(item, "doc_name", "") or "",
            content=item.content,
            chunk_index=getattr(item, "chunk_index", 0))
        for item in hits
    ]


def _vector_hits(collection: str, query: str, top_k: int,
                 model: str = "") -> list[Hit]:
    vectors, _ = _ports(collection)
    vector = _embed([query], model)[0]
    return _hits(vectors.search(collection, vector, top_k=top_k))


def _entity_terms(query: str, limit: int = 10) -> list[str]:
    """Entity names the graph associates with the query.

    Names and descriptions are what the graph port matches on. An engine whose
    graph store cannot answer this returns nothing, and GRAPH degrades to the
    plain query — degraded, not broken.
    """
    _, graphs = _ports()
    try:
        return [str(name) for name in graphs.search(query, limit=limit) if name]
    except Exception:
        return []


def _graph_hits(collection: str, query: str, top_k: int,
                model: str = "") -> list[Hit]:
    """Widen the query with the graph's entity names, then search vectors."""
    terms = _entity_terms(query)
    widened = " ".join([query, *terms]) if terms else query
    return _vector_hits(collection, widened, top_k, model)


def _merge(first: list[Hit], second: list[Hit], top_k: int) -> list[Hit]:
    """Merge two ranked lists by reciprocal rank, keeping one hit per chunk.

    RRF scores a hit by `1/(k + rank)` summed over the lists it appears in, so a
    chunk both paths rank well jumps ahead of one that only a single path liked.
    Scores from the two lists are never compared — they are on different scales.
    """
    scores: dict[str, float] = {}
    best: dict[str, Hit] = {}
    for ranked in (first, second):
        for rank, hit in enumerate(ranked):
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + 1.0 / (_RRF_K + rank + 1)
            # Keep the higher reported score for display; the merge order comes
            # from RRF, not from this.
            if hit.chunk_id not in best or hit.score > best[hit.chunk_id].score:
                best[hit.chunk_id] = hit
    ordered = sorted(scores, key=lambda chunk_id: scores[chunk_id], reverse=True)
    merged: list[Hit] = []
    for chunk_id in ordered[:top_k]:
        hit = best[chunk_id]
        merged.append(hit._replace(score=round(scores[chunk_id], 6)))
    return merged


def search(question: str, *, collection: str, workspace: str,
           mode: RetrievalMode, top_k: int, model: str = "") -> list[Hit]:
    """Search the ports in the requested mode."""
    resolved = mode_for(mode)
    pool = max(top_k * _CANDIDATE_FACTOR, top_k)

    if resolved is RetrievalMode.VECTOR:
        return _vector_hits(collection, question, top_k, model)

    if resolved is RetrievalMode.GRAPH:
        return _graph_hits(collection, question, top_k, model)

    return _merge(_vector_hits(collection, question, pool, model),
                  _graph_hits(collection, question, pool, model),
                  top_k)
