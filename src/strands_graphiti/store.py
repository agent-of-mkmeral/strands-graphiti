"""Graphiti-backed :class:`MemoryStore` for Strands Agents.

:class:`GraphitiMemoryStore` adapts `Graphiti <https://github.com/getzep/graphiti>`_
--- a bi-temporal knowledge-graph memory layer --- to the Strands ``MemoryStore``
contract. It maps Graphiti's hybrid (vector + keyword) edge search onto
:meth:`~GraphitiMemoryStore.search` and Graphiti's episode ingestion onto
:meth:`~GraphitiMemoryStore.add` / :meth:`~GraphitiMemoryStore.add_messages`,
preserving Graphiti's bi-temporal model (``valid_at`` / ``invalid_at`` /
``created_at`` / ``expired_at``) in each entry's ``metadata``.

``graphiti-core`` is an *optional* dependency. Install it (and a backing graph
database such as Neo4j, FalkorDB, or Kuzu) with::

    pip install "strands-graphiti[graphiti]"

This module performs no eager import of ``graphiti-core``; the dependency is
only touched when you build a client via :meth:`GraphitiMemoryStore.from_connection`
(or when an :class:`~enum.Enum` episode type needs resolving against a *real*
client). Injecting your own pre-built ``Graphiti`` client keeps this module
import-clean.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from strands_graphiti._types import (
    AddMessagesContext,
    MemoryEntry,
    Metadata,
    SearchOptions,
)

if TYPE_CHECKING:  # pragma: no cover - typing only, never imported at runtime.
    from collections.abc import Sequence

logger = logging.getLogger(__name__)

# Graphiti's own default search limit, mirrored so we never silently fetch more
# than the caller asked for when no limit is configured.
_DEFAULT_MAX_SEARCH_RESULTS = 10

_GRAPHITI_INSTALL_HINT = (
    "GraphitiMemoryStore requires the optional 'graphiti-core' dependency. "
    'Install it with:\n\n    pip install "strands-graphiti[graphiti]"\n\n'
    "Graphiti also needs a backing graph database (e.g. Neo4j, FalkorDB, or "
    "Kuzu). See https://github.com/getzep/graphiti for setup."
)


def _import_graphiti() -> Any:
    """Lazily import the :class:`graphiti_core.Graphiti` class.

    Returns:
        The ``Graphiti`` class.

    Raises:
        ImportError: If ``graphiti-core`` is not installed, with an actionable
            install hint.
    """
    try:
        from graphiti_core import Graphiti
    except ImportError as exc:  # pragma: no cover - depends on env.
        raise ImportError(_GRAPHITI_INSTALL_HINT) from exc
    return Graphiti


def _resolve_episode_type(episode_type: str) -> Any:
    """Resolve a string episode type to Graphiti's ``EpisodeType`` enum.

    Falls back to returning the raw string when ``graphiti-core`` is not
    importable (e.g. unit tests with a mocked client). A *real* Graphiti client
    always has ``graphiti-core`` installed, so the enum path is taken in
    production; the string fallback only ever reaches a test double.

    Args:
        episode_type: One of ``"text"``, ``"message"``, ``"json"``.

    Returns:
        A ``graphiti_core.nodes.EpisodeType`` member, or the original string if
        the enum cannot be imported.
    """
    try:
        from graphiti_core.nodes import EpisodeType
    except ImportError:
        return episode_type
    return EpisodeType.from_str(episode_type)


def _iso(value: Any) -> Any:
    """Render a ``datetime`` as an ISO-8601 string; pass other values through.

    Keeps ``metadata`` JSON-compatible (Graphiti returns ``datetime`` objects on
    its edges).
    """
    if isinstance(value, datetime):
        return value.isoformat()
    return value


class GraphitiMemoryStore:
    """A Strands ``MemoryStore`` backed by a Graphiti temporal knowledge graph.

    The store satisfies the structural ``strands.memory.MemoryStore`` Protocol:
    it exposes the declarative identity attributes (``name``, ``description``,
    ``max_search_results``, ``writable``, ``extraction``), implements the
    required async :meth:`search`, and provides the optional write sinks
    :meth:`add` and :meth:`add_messages`.

    Search maps onto Graphiti's hybrid edge search; each returned
    :class:`~strands_graphiti._types.MemoryEntry` carries the matched *fact* as
    its ``content`` and the edge's bi-temporal fields, UUIDs, and any relevance
    score in ``metadata``. Writes map onto Graphiti episode ingestion, which the
    backend extracts into graph nodes and edges.

    Example:
        ```python
        from graphiti_core import Graphiti
        from strands_graphiti import GraphitiMemoryStore

        client = Graphiti("bolt://localhost:7687", "neo4j", "password")
        await client.build_indices_and_constraints()

        store = GraphitiMemoryStore(client, group_id="user-123")
        await store.add("Kendra prefers window seats on flights.")
        results = await store.search("seating preference")
        for entry in results:
            print(entry.content, entry.metadata["valid_at"])
        ```

    Args:
        client: A pre-built ``graphiti_core.Graphiti`` client. Inject your own to
            keep construction explicit and to avoid this module importing
            ``graphiti-core``. Use :meth:`from_connection` to build one lazily.
        name: Unique store identifier used to target it in memory tools.
        description: Human-readable description included in tool descriptions.
        max_search_results: Default maximum results per search when a caller does
            not pass a per-call ``max_search_results``.
        writable: Whether this store accepts writes. When ``False`` the manager
            will not route writes here even though the sinks exist.
        extraction: Automatic-extraction configuration passed through to the
            manager (``bool`` or an ``ExtractionConfig``). Graphiti performs its
            own server-side extraction on ingest, so this is typically left off.
        group_id: Graphiti graph partition to read from and write to. Maps to
            Graphiti's per-tenant ``group_id``; ``None`` uses the default
            partition.
        source_description: Default ``source_description`` recorded on episodes
            created via :meth:`add` / :meth:`add_messages`.
        episode_type: Default Graphiti episode type for :meth:`add`
            (``"text"``, ``"message"``, or ``"json"``).
    """

    def __init__(
        self,
        client: Any,
        *,
        name: str = "graphiti",
        description: str | None = "Graphiti temporal knowledge-graph memory.",
        max_search_results: int | None = _DEFAULT_MAX_SEARCH_RESULTS,
        writable: bool = True,
        extraction: Any = False,
        group_id: str | None = None,
        source_description: str = "strands-graphiti",
        episode_type: str = "text",
    ) -> None:
        if client is None:
            raise ValueError(
                "GraphitiMemoryStore requires a Graphiti client. Pass one "
                "directly or use GraphitiMemoryStore.from_connection(...)."
            )

        self.client = client
        self.name = name
        self.description = description
        self.max_search_results = max_search_results
        self.writable = writable
        self.extraction = extraction
        self.group_id = group_id
        self.source_description = source_description
        self.episode_type = episode_type

    @classmethod
    def from_connection(
        cls,
        uri: str,
        user: str,
        password: str,
        *,
        store_kwargs: dict[str, Any] | None = None,
        **graphiti_kwargs: Any,
    ) -> GraphitiMemoryStore:
        """Build a store and its Graphiti client from connection parameters.

        Lazily imports ``graphiti-core`` (raising a helpful :class:`ImportError`
        if missing) and constructs a ``Graphiti`` client. Remember to call
        ``await store.client.build_indices_and_constraints()`` once before first
        use, per Graphiti's setup.

        Args:
            uri: Graph database connection URI (e.g. ``"bolt://localhost:7687"``).
            user: Database user.
            password: Database password.
            store_kwargs: Keyword arguments forwarded to :class:`GraphitiMemoryStore`.
            **graphiti_kwargs: Additional keyword arguments forwarded to the
                ``Graphiti`` constructor.

        Returns:
            A configured :class:`GraphitiMemoryStore`.
        """
        graphiti_cls = _import_graphiti()
        client = graphiti_cls(uri, user, password, **graphiti_kwargs)
        return cls(client, **(store_kwargs or {}))

    def _resolve_limit(self, options: SearchOptions | None) -> int:
        """Resolve the effective result limit for a search call.

        Precedence: per-call ``max_search_results`` > store default >
        Graphiti's default. Always a positive int.
        """
        caller_max = options.get("max_search_results") if options else None
        if caller_max is not None:
            limit = caller_max
        elif self.max_search_results is not None:
            limit = self.max_search_results
        else:
            limit = _DEFAULT_MAX_SEARCH_RESULTS
        return max(1, int(limit))

    def _edge_to_entry(self, edge: Any) -> MemoryEntry:
        """Convert a Graphiti ``EntityEdge`` into a :class:`MemoryEntry`.

        The edge's ``fact`` becomes the entry content; UUIDs, the bi-temporal
        timestamps, source/target nodes, episode provenance, any relevance
        score, and edge attributes are preserved (JSON-safe) in ``metadata``.
        """
        metadata: Metadata = {
            "uuid": getattr(edge, "uuid", None),
            "name": getattr(edge, "name", None),
            "group_id": getattr(edge, "group_id", None),
            "source_node_uuid": getattr(edge, "source_node_uuid", None),
            "target_node_uuid": getattr(edge, "target_node_uuid", None),
            "episodes": getattr(edge, "episodes", None),
            # Bi-temporal model: when the fact was learned/created vs. the
            # real-world validity window it describes.
            "created_at": _iso(getattr(edge, "created_at", None)),
            "valid_at": _iso(getattr(edge, "valid_at", None)),
            "invalid_at": _iso(getattr(edge, "invalid_at", None)),
            "expired_at": _iso(getattr(edge, "expired_at", None)),
        }

        # Relevance score is only present on reranked/advanced results
        # (Graphiti's ``search_()``); the basic ``search()`` path used here
        # returns plain ``EntityEdge`` objects with no ``.score``. The defensive
        # ``getattr`` keeps this forward-compatible without crashing today.
        score = getattr(edge, "score", None)
        if score is not None:
            metadata["score"] = score

        attributes = getattr(edge, "attributes", None)
        if attributes:
            metadata["attributes"] = attributes

        # Drop keys that are None so entries stay tidy (but always keep uuid).
        metadata = {k: v for k, v in metadata.items() if v is not None or k == "uuid"}

        content = getattr(edge, "fact", None)
        if content is None:
            content = str(edge)

        return MemoryEntry(content=content, metadata=metadata)

    async def search(self, query: str, options: SearchOptions | None = None) -> list[MemoryEntry]:
        """Search the graph for facts matching ``query``, ordered by relevance.

        Delegates to Graphiti's hybrid (vector + keyword, RRF-reranked) edge
        search and maps each resulting edge to a :class:`MemoryEntry`. Honours
        the effective ``max_search_results`` both as the Graphiti ``num_results``
        and as a defensive slice on the returned list.

        Args:
            query: The natural-language search query.
            options: Optional per-call options (``max_search_results``).

        Returns:
            Relevance-ordered memory entries (possibly empty).
        """
        limit = self._resolve_limit(options)
        group_ids = [self.group_id] if self.group_id is not None else None

        edges = await self.client.search(query, group_ids=group_ids, num_results=limit)

        entries = [self._edge_to_entry(edge) for edge in (edges or [])]
        # Defensive cap: never return more than requested even if the backend does.
        return entries[:limit]

    async def add(self, content: str, metadata: Metadata | None = None) -> Any:
        """Ingest a single piece of content as a Graphiti episode.

        Graphiti extracts entities and relationships from the episode body and
        merges them into the temporal graph. Extraction writes are
        at-least-once, so this tolerates duplicate calls (Graphiti deduplicates
        on its side).

        Args:
            content: The text to ingest.
            metadata: Optional metadata. Recognised keys: ``name`` (episode
                name), ``source_description``, ``reference_time`` (a ``datetime``
                or ISO string; naive values are treated as UTC), ``episode_type``,
                and ``group_id`` (per-call partition override; defaults to the
                store's ``group_id``). Unknown keys are ignored.

        Returns:
            The Graphiti ``AddEpisodeResults`` (store-specific; not consumed by
            the manager).
        """
        meta = metadata or {}
        reference_time = meta.get("reference_time")
        if isinstance(reference_time, str):
            reference_time = datetime.fromisoformat(reference_time)
        if reference_time is None:
            reference_time = datetime.now(timezone.utc)
        # Graphiti's bi-temporal fields are tz-aware (UTC). A tz-naive
        # reference_time (e.g. from ``datetime.fromisoformat("2024-01-01")`` or a
        # naive datetime passed directly) would raise "can't compare
        # offset-naive and offset-aware datetimes" inside Graphiti. Coerce to UTC.
        if reference_time.tzinfo is None:
            reference_time = reference_time.replace(tzinfo=timezone.utc)

        episode_type = meta.get("episode_type", self.episode_type)
        name = meta.get("name") or f"episode-{reference_time.isoformat()}"
        # Allow a per-call partition override; default to the store's group_id.
        group_id = meta.get("group_id", self.group_id)

        return await self.client.add_episode(
            name=name,
            episode_body=content,
            source_description=meta.get("source_description", self.source_description),
            reference_time=reference_time,
            source=_resolve_episode_type(episode_type),
            group_id=group_id,
        )

    async def add_messages(
        self,
        messages: Sequence[Any],
        context: AddMessagesContext | None = None,
    ) -> Any:
        """Ingest a batch of conversation messages as a single message episode.

        Flattens the messages into Graphiti's ``"actor: content"`` message
        format (one line per message) and ingests them as a single
        ``message``-type episode, preserving role structure for Graphiti's
        extraction.

        Args:
            messages: A sequence of Strands ``Message`` mappings
                (``{"role": ..., "content": [...]}``).
            context: Manager-supplied context (currently unused).

        Returns:
            The Graphiti ``AddEpisodeResults``.
        """
        body = "\n".join(_format_message(message) for message in messages)
        reference_time = datetime.now(timezone.utc)

        return await self.client.add_episode(
            name=f"messages-{reference_time.isoformat()}",
            episode_body=body,
            source_description=self.source_description,
            reference_time=reference_time,
            source=_resolve_episode_type("message"),
            group_id=self.group_id,
        )


def _format_message(message: Any) -> str:
    """Render a Strands ``Message`` as a Graphiti ``"role: text"`` line.

    Extracts the concatenated text from the message's content blocks. Robust to
    plain-string content and to non-text blocks (which are skipped).
    """
    role = message.get("role", "user") if isinstance(message, dict) else "user"
    content = message.get("content") if isinstance(message, dict) else message

    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        parts = [block["text"] for block in content if isinstance(block, dict) and "text" in block]
        text = " ".join(parts)
    else:
        text = str(content)

    return f"{role}: {text}"
