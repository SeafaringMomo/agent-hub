"""Retrieval: the neutral modes, translated, and the result reshaped.

LightRAG spells retrieval five ways (`local`, `global`, `hybrid`, `naive`,
`mix`) and the contract has three. The mapping is the reason this module exists:
it is the one thing an engine swap would otherwise leak all the way to the
frontend, because the control the user sees is named after it.

| contract | LightRAG | what it means                        |
|----------|----------|--------------------------------------|
| VECTOR   | `naive`  | vectors only                         |
| GRAPH    | `local`  | entity-anchored, the graph side      |
| HYBRID   | `mix`    | both, fused                          |

`mix` rather than LightRAG's own `hybrid`: both exist, and `mix` is the mode
that combines the graph and the chunk vectors. `hybrid` is local+global inside
the graph, which is not what the contract's HYBRID means.
"""
from __future__ import annotations

from rag_core.engine_api import Hit, RetrievalMode

# The contract mode → LightRAG mode. Total on purpose: an incomplete mapping
# would let a mode reach LightRAG unchecked.
_MODES = {
    RetrievalMode.VECTOR: "naive",
    RetrievalMode.GRAPH: "local",
    RetrievalMode.HYBRID: "mix",
}


def mode_for(mode: RetrievalMode | str) -> str:
    """LightRAG's name for a contract mode.

    Accepts the enum or its value, so a JSON body that reached this far as a
    string still works. An unknown value is refused with the word `mode` in the
    message: a caller that passed a LightRAG spelling by mistake should be told,
    not have it silently forwarded as a query parameter.
    """
    try:
        return _MODES[RetrievalMode(mode)]
    except (KeyError, ValueError):
        raise ValueError(
            f"unknown retrieval mode {mode!r}; expected one of "
            f"{', '.join(item.value for item in RetrievalMode)}") from None


def _engine():
    """The pooled LightRAG engine.

    The pool, not a fresh instance: LightRAG keeps its document and entity KV in
    a working directory and permits one live backing file per namespace, so a
    second instance on the same workspace would either conflict or read a
    different index.
    """
    from rag_ingest.lightrag import engine as lightrag_engine

    return lightrag_engine.get_engine()


def _hits_from(payload) -> list[Hit]:
    """LightRAG's chunk records as contract hits.

    `similarity` is LightRAG's score field. `doc_id` is not on the chunk record
    (the graph knows it as `full_doc_id`, which the chunk dict may omit), so it
    stays empty rather than being guessed from the file name.
    """
    # `aquery` answers with a string when asked without `only_need_context`;
    # only the dict form carries the chunks, and a plain answer has no hits to
    # report rather than being an error.
    if not isinstance(payload, dict):
        return []
    hits: list[Hit] = []
    for record in payload.get("chunks") or []:
        hits.append(Hit(
            chunk_id=str(record.get("chunk_id") or ""),
            score=float(record.get("similarity") or 0.0),
            doc_id=str(record.get("full_doc_id") or ""),
            doc_name=str(record.get("file_path") or ""),
            content=str(record.get("content") or ""),
            chunk_index=(int(record["chunk_index"])
                         if record.get("chunk_index") is not None else None),
        ))
    return hits


def search(question: str, *, mode: RetrievalMode, top_k: int) -> list[Hit]:
    """Ask the pooled engine, with the mode already translated."""
    from lightrag import QueryParam

    engine = _engine()
    rag_mode = mode_for(mode)
    # The graph retriever wants a wider candidate pool than the final answer:
    # `chunk_top_k` is how many of those candidates survive.
    param = QueryParam(mode=rag_mode, top_k=max(top_k * 10, 20),
                       chunk_top_k=top_k, enable_rerank=False)
    payload = engine._run(engine.rag.aquery(question, param=param))
    return _hits_from(payload)
