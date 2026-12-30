"""What a RAG engine must be able to do, independent of which engine it is.

The workbench indexes with LightRAG today and will likely move to something
stronger — agenticRAG, OAG, weknora. What makes that move expensive is not the
engine switch itself but that LightRAG's `insert` fuses four jobs in one call:
its own token chunking, entity extraction, and writes to Milvus and Neo4j. A
caller cannot ask for one of them, and a replacement has to reproduce all four.

So the contract is six methods, each doing exactly one thing:

* `chunk`         — text in, slices out;
* `extract_graph` — slices in, entities and relations out, **writes nothing**;
* `write_vectors` — slices in, vectors written;
* `write_graph`   — an extraction in, graph written;
* `search_vectors`— a query in, hits out, vectors only;
* `search_hybrid` — a query in, hits out, graph and vectors together.

Keeping extraction pure is what lets the two writes run independently. Today a
LightRAG vector rebuild also re-runs extraction, paying for the LLM twice; with
this split, a caller extracts once and writes twice, or rewrites only the
vectors.

This module lives in `rag_core`, which imports no sibling package, so a future
`rag_ingest/engines/agentic_rag/` is free to depend on it. It also knows nothing
about HTTP, agents or function calling: adapting an engine for an agent is the
agent service's job, and putting a tool schema here would drag its framework
into the contract layer.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import NamedTuple


class Slice(NamedTuple):
    """One piece of a document, as the splitter produced it."""

    index: int
    content: str
    # Token count when the chunker counts tokens; `None` for the character
    # chunker, which does not. Never 0 as a stand-in for "unknown".
    tokens: int | None
    page: int | None
    section: str | None


class Entity(NamedTuple):
    id: str
    name: str
    type: str
    description: str


class Relation(NamedTuple):
    source: str
    target: str
    description: str
    weight: float


class GraphExtraction(NamedTuple):
    """What extraction produced, before anything is written.

    Entities and relations are separate lists because an engine may be able to
    write one without the other.
    """

    entities: list[Entity]
    relations: list[Relation]


class Document(NamedTuple):
    """A document's identity on the write path.

    `collection` and `bucket` are named rather than derived: with more than one
    engine installed each has its own namespace, and an adapter that fell back
    to a default would write into the wrong one.
    """

    doc_id: str
    filename: str
    collection: str
    bucket: str
    embedding_model: str


class RetrievalMode(str, Enum):
    """How to search, in terms no engine owns.

    LightRAG spells "both" as `mix`; the next engine will spell it differently.
    The workbench's UI and API speak these three, and each engine maps them onto
    its own mechanism, so swapping engines does not rename the control the user
    sees.
    """

    VECTOR = "vector"
    GRAPH = "graph"
    HYBRID = "hybrid"


class Hit(NamedTuple):
    """One retrieved slice, in a shape no engine owns."""

    chunk_id: str
    score: float
    doc_id: str
    doc_name: str
    content: str
    chunk_index: int | None


class EngineUnsupported(RuntimeError):
    """The engine does not do this; distinct from "it found nothing".

    An empty result and a missing capability must not look the same to a
    caller — one means "no match", the other means "do not ask me".
    """


@dataclass(frozen=True)
class EngineCapabilities:
    """What is worth calling on this engine.

    The six methods are all abstract, so a partial engine is still not an
    engine. This declaration exists because a real one may have nothing to put
    behind a method: an end-to-end agent engine has no separate extraction step
    to expose, and forcing it to answer would mean returning an empty extraction
    that reads like "this document has no entities".

    The defaults are the conservative reading — an engine that declares nothing
    is assumed to do the least.
    """

    # How `chunk`'s `size` and `overlap` are counted.
    chunk_unit: str = "token"
    supports_graph: bool = False
    supports_hybrid: bool = False
    modes: tuple[RetrievalMode, ...] = (RetrievalMode.VECTOR,)


class RAGEngine(ABC):
    """One engine, behind the six things the workbench needs from any of them."""

    name: str = ""

    @property
    def capabilities(self) -> EngineCapabilities:
        """What this engine can usefully be asked to do."""
        return EngineCapabilities()

    @abstractmethod
    def chunk(self, text: str, *, size: int, overlap: int) -> list[Slice]:
        """Split `text`. The unit of `size`/`overlap` is `capabilities.chunk_unit`."""
        raise NotImplementedError

    @abstractmethod
    def extract_graph(self, document: Document,
                      slices: list[Slice]) -> GraphExtraction:
        """Extract entities and relations. **Writes nothing.**

        Pure on purpose: the caller decides whether and where to write, so an
        extraction can be reused and the two writes can run independently.
        """
        raise NotImplementedError

    @abstractmethod
    def write_vectors(self, document: Document, slices: list[Slice]) -> int:
        """Embed `slices` and write them to `document.collection`; return the count."""
        raise NotImplementedError

    @abstractmethod
    def write_graph(self, document: Document, extraction: GraphExtraction) -> int:
        """Write an extraction to the graph; return the number of nodes written."""
        raise NotImplementedError

    @abstractmethod
    def search_vectors(self, query: str, *, collection: str,
                       top_k: int) -> list[Hit]:
        """Vector similarity only."""
        raise NotImplementedError

    @abstractmethod
    def search_hybrid(self, query: str, *, collection: str, workspace: str,
                      mode: RetrievalMode, top_k: int) -> list[Hit]:
        """Graph and vectors together; `mode=VECTOR` degenerates to `search_vectors`.

        `workspace` names the graph namespace. An engine without that concept
        ignores it.
        """
        raise NotImplementedError
