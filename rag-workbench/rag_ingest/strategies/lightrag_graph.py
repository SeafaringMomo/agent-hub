"""The LightRAG destination: a graph index plus its vectors.

LightRAG extracts entities and relations from the slices and writes them to
Neo4j and Milvus, using the same embedding model the workbench is configured
with (`services/lightrag_bridge.py` makes that true). Which of the two it writes
is the ingest profile's decision, which the engine's storages encode at
construction and is why engines come from `engine_cache` rather than being built
here: LightRAG allows one live backing file per namespace.

Two units must not be confused here: the workbench's slices are characters,
LightRAG's chunk sizes are tokens. The manifest records which chunker produced
the slices; a semantic split registers its slices by content hash so the index
holds exactly the downloaded slices, and a fixed split hands LightRAG the text to
chunk with its own tokenizer.
"""
from __future__ import annotations

import logging
from typing import Callable

from rag_core.config import settings
from rag_ingest.strategies.base import IndexRequest, IndexResult

logger = logging.getLogger(__name__)


class LightRAGGraphStrategy:
    name = "lightrag-graph"
    engine = "lightrag"

    def index(self, request: IndexRequest,
              progress: Callable[[str, str], None] | None = None) -> IndexResult:
        """Write the document through the engine contract.

        This used to call LightRAG's own `index_document_lightrag`, which writes
        `<doc_id>-chunk-NNN` into LightRAG's storages. Retrieval reads the
        storage ports, which hold `<doc_id>-<index>` — so a document ingested
        that way was written somewhere nothing looked, and the two halves of the
        system disagreed without either raising.

        Now the slices are the input: the adapter embeds and writes them, then
        extracts and writes the graph. The slices come from the split service, so
        the index holds exactly what the user downloaded.
        """
        from rag_core.engine_api import Document, Slice
        from rag_ingest.engines.lightrag import LightRAGEngineAdapter

        def step(key: str, message: str) -> None:
            if progress:
                progress(key, message)

        slices = [
            Slice(index=position, content=content,
                  tokens=None, page=None, section=None)
            for position, content in enumerate(request.chunks)
        ]
        if not slices:
            raise ValueError("The staged chunk set is empty")

        document = Document(
            doc_id=request.doc_id, filename=request.filename,
            collection=self._collection(request),
            bucket=request.bucket or "",
            embedding_model=(request.manifest.get("embedding_model")
                             or settings.embedding_model))

        adapter = LightRAGEngineAdapter()
        # One step name, the one the dispatcher closes (`lightrag`). Emitting a
        # second name here would leave it at `processing` for ever, because
        # nothing else knows to mark it done.
        step("lightrag", f"正在为 {len(slices)} 个切片生成向量")
        written = adapter.write_vectors(document, slices)

        nodes = 0
        if not request.skip_kg:
            step("lightrag", f"已写入 {written} 条向量，正在抽取实体与关系")
            extraction = adapter.extract_graph(document, slices)
            nodes = adapter.write_graph(document, extraction)
            step("lightrag", f"抽取到 {len(extraction.entities)} 个实体、"
                             f"{len(extraction.relations)} 条关系")

        logger.info("Index written doc_id=%s profile=%s chunks=%d nodes=%d "
                    "skip_kg=%s", request.doc_id, request.profile, written,
                    nodes, request.skip_kg)
        return IndexResult(doc_id=request.doc_id, indexed=True, chunks=written,
                           profile=request.profile,
                           collection=document.collection)

    @staticmethod
    def _collection(request: IndexRequest) -> str:
        """The collection this document belongs in.

        Resolved the same way the query route resolves it — from the ingest
        service's own model pair — so a write and the read that follows name the
        same collection. Two spellings here would repeat the split this change
        closes.
        """
        from rag_core import engines
        from rag_ingest import settings as ingest_settings

        model_pair = ingest_settings.ingest_model()
        return engines.lightrag_collection("chunks", model=model_pair[1])

    @staticmethod
    def _token_size(request: IndexRequest) -> int:
        # The manifest's `chunk_size` on a LightRAG document is already a token
        # count: the split served this engine and recorded its native unit. The
        # snapshot fills a manifest that predates the field.
        return int(request.manifest.get("chunk_size")
                   or request.run.chunking.token_size)

    @staticmethod
    def _token_overlap(request: IndexRequest) -> int:
        return int(request.manifest.get("chunk_overlap")
                   or request.run.chunking.overlap)
