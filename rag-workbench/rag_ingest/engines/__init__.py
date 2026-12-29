"""Which engine answers a query, when more than one is installed.

The registry is a name → engine map; the router turns a request into one engine.
The rules, in order: an engine named by the caller wins; otherwise the engine
that indexed the documents; otherwise the deployment default.

**A query may not span two engines.** Two index structures produce scores that
are not comparable — a vector distance and a graph traversal score mean
different things — so a merged ranking would look like an answer while being a
guess. The router refuses instead, naming both engines, so the caller can split
the query rather than wonder which one was rejected.

This module knows nothing about LightRAG. It holds `RAGEngine` instances and
reads no storage; the document → engine lookup is injected, so a test can drive
every branch without a ledger.
"""
from __future__ import annotations

from collections.abc import Callable

from rag_core.engine_api import RAGEngine


class EngineNotFound(LookupError):
    """No engine is registered under that name, or none is registered at all."""


class MixedEngineQuery(ValueError):
    """The request would have to consult more than one engine."""


class EngineRegistry:
    """The engines this process can use, by name."""

    def __init__(self) -> None:
        self._engines: dict[str, RAGEngine] = {}

    def register(self, engine: RAGEngine) -> None:
        """Add an engine under its own `name`.

        A nameless engine is refused: nothing could fetch it, and it would
        silently occupy the default slot.
        """
        name = (getattr(engine, "name", "") or "").strip()
        if not name:
            raise ValueError("an engine must have a non-empty `name` to be registered")
        self._engines[name] = engine

    def get(self, name: str) -> RAGEngine:
        try:
            return self._engines[name]
        except KeyError:
            installed = ", ".join(sorted(self._engines)) or "none"
            raise EngineNotFound(
                f"no engine named {name!r}; installed: {installed}") from None

    def names(self) -> list[str]:
        return sorted(self._engines)

    def default(self) -> RAGEngine:
        """The first engine registered.

        Registration order is the deployment's preference order, so a fresh
        install with one engine answers without any configuration.
        """
        if not self._engines:
            raise EngineNotFound("no engines are registered")
        return next(iter(self._engines.values()))


class EngineRouter:
    """Turn a request into the one engine that can answer it."""

    def __init__(self, registry: EngineRegistry,
                 document_engine: Callable[[str], str]) -> None:
        """`document_engine` maps a doc_id to the engine that indexed it.

        Injected rather than imported so the router holds no storage knowledge
        and a test can drive every branch without a ledger.
        """
        self._registry = registry
        self._document_engine = document_engine

    def for_query(self, *, engine: str | None = None,
                  doc_ids: list[str] | None = None) -> RAGEngine:
        """Pick the engine for one query.

        A named engine short-circuits the document lookup: a caller that already
        knows the engine should not pay for a ledger read.
        """
        if engine:
            return self._registry.get(engine)

        owners = {self._document_engine(doc) for doc in (doc_ids or [])}
        owners.discard("")
        if len(owners) > 1:
            raise MixedEngineQuery(
                "a query cannot span engines (found: "
                f"{', '.join(sorted(owners))}); a vector score and a graph score "
                "are not comparable. Split the query per engine or name one.")
        if owners:
            return self._registry.get(next(iter(owners)))
        return self._registry.default()
