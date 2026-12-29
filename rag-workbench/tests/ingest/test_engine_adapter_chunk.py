"""The LightRAG adapter, method by method.

The adapter is the one place that knows LightRAG, so these tests may speak its
vocabulary. Everything above it speaks the neutral contract.

`chunk` comes first because it is the thinnest: LightRAG already has the
splitter, and the adapter's job is to say so through the contract's shape —
slices with token counts, and no `page`/`section` (the tokenizer does not know
about them; provenance is recovered later from the text).
"""
from __future__ import annotations

from rag_core.engine_api import RetrievalMode, Slice
from rag_ingest.engines.lightrag import LightRAGEngineAdapter


def test_chunk_returns_slices_in_the_contract_shape() -> None:
    adapter = LightRAGEngineAdapter()

    slices = adapter.chunk("第一段内容。\n\n# 标题\n\n第二段内容。", size=200, overlap=20)

    assert slices, "a non-empty text must produce at least one slice"
    assert all(isinstance(item, Slice) for item in slices)
    assert all(item.content for item in slices)


def test_chunk_reports_token_counts() -> None:
    """LightRAG measures tokens, so the count is real, not a placeholder."""
    adapter = LightRAGEngineAdapter()

    slices = adapter.chunk("汽轮机预暖系统在启动前对高压缸进行预热。", size=200, overlap=0)

    assert all(isinstance(item.tokens, int) and item.tokens > 0 for item in slices)


def test_chunk_leaves_provenance_unset() -> None:
    """The tokenizer knows text, not pages.

    Provenance is recovered by locating each slice in the document afterwards,
    which is `rag_core.parsing.document_parser.chunk_provenance`'s job. An
    adapter that invented a page number would make a citation wrong.
    """
    adapter = LightRAGEngineAdapter()

    slices = adapter.chunk("一些文本。", size=200, overlap=0)

    assert all(item.page is None and item.section is None for item in slices)


def test_chunk_indexes_are_sequential() -> None:
    """Indexes are the slice's position; a gap would break the citation order."""
    adapter = LightRAGEngineAdapter()

    slices = adapter.chunk("句子。" * 400, size=64, overlap=0)

    assert [item.index for item in slices] == list(range(len(slices)))


def test_chunk_of_empty_text_is_empty() -> None:
    adapter = LightRAGEngineAdapter()

    assert adapter.chunk("   \n\n  ", size=200, overlap=0) == []


def test_the_adapter_declares_its_capabilities() -> None:
    """LightRAG extracts a graph and can search it together with the vectors."""
    capabilities = LightRAGEngineAdapter().capabilities

    assert capabilities.chunk_unit == "token"
    assert capabilities.supports_graph is True
    assert capabilities.supports_hybrid is True
    assert RetrievalMode.HYBRID in capabilities.modes


def test_the_adapter_is_named_lightrag() -> None:
    assert LightRAGEngineAdapter().name == "lightrag"
