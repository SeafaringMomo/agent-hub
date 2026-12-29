"""Extraction, on its own.

The contract makes `extract_graph` pure: it returns entities and relations and
writes nothing. That purity is what lets a vector rebuild skip extraction —
today LightRAG re-runs it, paying for the LLM twice — so these tests care most
about what extraction must *not* do.

The spike (2026-12-29) found `LightRAG._process_extract_entities` already does
what is needed, and warned about one trap: it must be given chunks already
registered in `text_chunks`, or it cannot record its cache references and pays
for the LLM again on every call. That registration is pinned here.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from rag_core.engine_api import Document, Entity, GraphExtraction, Relation, Slice
from rag_ingest.engines.lightrag import extraction as extraction_module
from rag_ingest.engines.lightrag import LightRAGEngineAdapter


DOCUMENT = Document(doc_id="d1", filename="汽轮机说明书.pdf",
                    collection="ws_chunks_bge_m3_1024d",
                    bucket="bucket-lightrag", embedding_model="bge-m3")


def _slice(index: int, content: str) -> Slice:
    return Slice(index=index, content=content, tokens=10, page=None, section=None)


class FakeTextChunks:
    """Records what was registered; extraction reads it back by id."""

    def __init__(self) -> None:
        self.rows: list[dict] = []

    async def upsert(self, data):
        self.rows.append(dict(data))

    async def get_by_id(self, chunk_id):
        for batch in self.rows:
            if chunk_id in batch:
                return batch[chunk_id]
        return None


@pytest.fixture()
def engine(monkeypatch):
    """A fake engine whose extraction returns two entities and one relation."""

    class FakeRag:
        def __init__(self) -> None:
            self.text_chunks = FakeTextChunks()
            self.extracted_with: list[dict] = []

        async def _process_extract_entities(self, chunks):
            self.extracted_with.append(dict(chunks))
            (chunk_id,) = chunks.keys()
            return [(
                {chunk_id: [
                    {"entity_name": "高压缸", "entity_type": "EQUIPMENT",
                     "description": "汽轮机部件"},
                    {"entity_name": "预暖系统", "entity_type": "SYSTEM",
                     "description": "启动前预热"},
                ]},
                {chunk_id: [
                    {"src_id": "高压缸", "tgt_id": "预暖系统",
                     "description": "被预热", "weight": 1.0},
                ]},
            )]

    fake = FakeRag()
    instance = SimpleNamespace(rag=fake, _run=lambda coro: _drive(coro),
                              binding=SimpleNamespace(chat_model="cm",
                                                      embedding_model="em"))
    monkeypatch.setattr(extraction_module, "_engine", lambda: instance)
    return fake


def _drive(coro):
    import asyncio

    return asyncio.run(coro)


# ----------------------------------------------------------- chunk registration
def test_slices_are_registered_before_extraction_runs(engine) -> None:
    """Extraction cannot record cache refs for a chunk it cannot find.

    The spike showed the consequence: `Skipping LLM cache write ... will be
    recomputed on the next run` — a silent pay-for-it-twice on every call.
    """
    LightRAGEngineAdapter().extract_graph(DOCUMENT, [_slice(0, "高压缸预暖。")])

    registered = engine.text_chunks.rows[0]
    assert registered, "the chunks must be upserted into text_chunks first"
    (chunk_id,) = registered.keys()
    assert registered[chunk_id]["full_doc_id"] == "d1"
    assert registered[chunk_id]["content"] == "高压缸预暖。"
    assert registered[chunk_id]["file_path"] == "汽轮机说明书.pdf"


def test_the_registered_chunk_id_matches_what_extraction_receives(engine) -> None:
    """A different id in the two calls is the same as not registering."""
    LightRAGEngineAdapter().extract_graph(DOCUMENT, [_slice(0, "正文。")])

    registered = set(engine.text_chunks.rows[0])
    handed_to_extraction = set(engine.extracted_with[0])
    assert registered == handed_to_extraction


# ------------------------------------------------------------------- the result
def test_extraction_returns_contract_entities_and_relations(engine) -> None:
    result = LightRAGEngineAdapter().extract_graph(
        DOCUMENT, [_slice(0, "高压缸预暖。")])

    assert isinstance(result, GraphExtraction)
    assert [entity.name for entity in result.entities] == ["高压缸", "预暖系统"]
    assert all(isinstance(entity, Entity) for entity in result.entities)
    assert result.entities[0].type == "EQUIPMENT"
    assert result.relations == [
        Relation(source="高压缸", target="预暖系统", description="被预热",
                 weight=1.0)]


def test_entity_and_relation_ids_are_derived_from_their_names(engine) -> None:
    """LightRAG keys entities by name; the contract calls that the id.

    Two mentions of 高压缸 must land on one entity, so the id cannot be a
    per-mention counter.
    """
    result = LightRAGEngineAdapter().extract_graph(
        DOCUMENT, [_slice(0, "高压缸预暖。")])

    assert result.entities[0].id == "高压缸"
    assert result.entities[1].id == "预暖系统"


def test_extraction_of_no_slices_returns_nothing_and_calls_no_model(engine) -> None:
    result = LightRAGEngineAdapter().extract_graph(DOCUMENT, [])

    assert result == GraphExtraction(entities=[], relations=[])
    assert engine.extracted_with == []


def test_extraction_writes_no_graph(engine) -> None:
    """The contract's purity rule, pinned.

    `extract_graph` reaching for a graph store would make a vector-only rebuild
    re-extract *and* re-write the graph it did not ask to touch.
    """
    result = LightRAGEngineAdapter().extract_graph(
        DOCUMENT, [_slice(0, "高压缸预暖。")])

    assert result.entities, "this fake does extract something"
    # The fake exposes no graph storage at all: touching one would raise.
    assert not hasattr(engine, "chunk_entity_relation_graph")
