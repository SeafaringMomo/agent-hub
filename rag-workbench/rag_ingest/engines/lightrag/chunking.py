"""Splitting, delegated to LightRAG's own token chunker.

`chunk` is thin on purpose. The workbench already has the right splitter —
`rag_core.chunkers.token.split_lightrag`, which calls LightRAG's
`chunking_by_fixed_token` with its `TiktokenTokenizer` and its pre-chunk
normalisation — and a second implementation would drift. The adapter's only job
is to present the result in the contract's shape.
"""
from __future__ import annotations

from rag_core.chunkers.token import split_lightrag
from rag_core.engine_api import Slice


def split(text: str, *, size: int, overlap: int) -> list[Slice]:
    """LightRAG's slices as `Slice` values.

    `page` and `section` stay `None`: the tokenizer has no idea where it is in
    the document. Provenance is recovered afterwards by locating each slice in
    the source text, so guessing here would put a wrong page in a citation.
    """
    body = (text or "").strip()
    if not body:
        return []

    raw = split_lightrag(text, size, overlap)
    return [
        Slice(index=int(item.get("chunk_order_index", position)),
              content=item["content"],
              tokens=int(item["tokens"]) if item.get("tokens") is not None else None,
              page=None,
              section=None)
        for position, item in enumerate(raw)
    ]
