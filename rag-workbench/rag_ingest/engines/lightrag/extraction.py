"""Extraction on its own: entities and relations, no writes.

The spike (2026-12-29) established that `LightRAG._process_extract_entities`
is already the seam the contract needs — an instance method that gathers
`global_config`, the LLM cache and the chunk storage itself, extracts, and
returns candidates while the caller does the writing in a later stage. This
module wraps it and adds the one thing the spike found missing.

**The slices must be in `text_chunks` first.** Extraction records per-chunk LLM
cache references by looking the chunk up; a chunk that is not there produces

    Skipping LLM cache write ... will be recomputed on the next run

— which reads like a warning and behaves like a bill, because every later
extraction calls the model again for the same text.

Registration is a side effect on LightRAG's own KV, not on the graph: it is what
makes the cached extraction addressable. The contract's purity is about the
graph and the vectors, and both stay untouched here.
"""
from __future__ import annotations

from rag_core.engine_api import (Document, Entity, GraphExtraction, Relation,
                                 Slice)


def _engine():
    """The pooled engine, never a fresh one.

    LightRAG keeps its document and entity KV in a per-workspace working
    directory and permits one live backing file per namespace; a second instance
    would either refuse to open or read a different index.
    """
    from rag_ingest.lightrag import engine as lightrag_engine

    return lightrag_engine.get_engine()


def _chunk_rows(document: Document, slices: list[Slice]) -> dict[str, dict]:
    """The rows `text_chunks` and extraction both expect.

    The id shape is LightRAG's own (`<doc_id>-chunk-<NNN>`), so a slice extracted
    here addresses the same record a later insert would.
    """
    rows: dict[str, dict] = {}
    for item in slices:
        chunk_id = f"{document.doc_id}-chunk-{item.index:03d}"
        rows[chunk_id] = {
            "content": item.content,
            "full_doc_id": document.doc_id,
            "tokens": item.tokens if item.tokens is not None else 0,
            "chunk_order_index": item.index,
            "file_path": document.filename,
        }
    return rows


def _flatten(extracted) -> GraphExtraction:
    """LightRAG's `[(entities_by_chunk, relations_by_chunk), ...]` as two lists.

    Entities are keyed by name and relations name their endpoints by name, so
    the entity's id is its name: two mentions of 高压缸 must land on one node,
    and a per-mention counter would split it. Duplicates are folded on the way
    out — the same entity extracted from two chunks is one entity.
    """
    entities: dict[str, Entity] = {}
    relations: dict[tuple[str, str], Relation] = {}

    for entry in extracted or []:
        if not isinstance(entry, (tuple, list)) or len(entry) < 2:
            continue
        entity_batch, relation_batch = entry[0], entry[1]
        for records in (entity_batch or {}).values():
            for record in records or []:
                name = str(record.get("entity_name") or "").strip()
                if not name:
                    continue
                entities.setdefault(name, Entity(
                    id=name, name=name,
                    type=str(record.get("entity_type") or ""),
                    description=str(record.get("description") or "")))
        for records in (relation_batch or {}).values():
            for record in records or []:
                source = str(record.get("src_id") or "").strip()
                target = str(record.get("tgt_id") or "").strip()
                if not source or not target:
                    continue
                relations.setdefault((source, target), Relation(
                    source=source, target=target,
                    description=str(record.get("description") or ""),
                    weight=float(record.get("weight") or 1.0)))

    return GraphExtraction(entities=list(entities.values()),
                           relations=list(relations.values()))


def extract(document: Document, slices: list[Slice]) -> GraphExtraction:
    """Register the slices, extract, and hand back candidates only."""
    if not slices:
        return GraphExtraction(entities=[], relations=[])

    engine = _engine()
    rag = engine.rag
    rows = _chunk_rows(document, slices)
    # Staging before extraction is what lets the model's answer be cached
    # against the chunk. Without it the extraction still succeeds — and is paid
    # for again on every later call.
    engine._run(rag.text_chunks.upsert(rows))
    extracted = engine._run(rag._process_extract_entities(rows))
    return _flatten(extracted)
