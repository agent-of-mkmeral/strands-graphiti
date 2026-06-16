"""Memory contract types for :mod:`strands_graphiti`.

This module mirrors the ``MemoryStore`` contract types from the Strands
``strands.memory`` package so that :class:`~strands_graphiti.store.GraphitiMemoryStore`
can be used both today (against published ``strands-agents`` releases that do
not yet ship the memory module) and tomorrow (once the memory module is
released).

Strategy
--------
The Strands ``MemoryStore`` contract is a *structural* :class:`typing.Protocol`,
and the ``MemoryManager`` only ever duck-types the entries a store returns --- it
reads ``entry.content`` / ``entry.metadata`` and re-wraps them in its own
``MemoryEntry``. That means a store does not have to return the *identical*
``MemoryEntry`` class to interoperate.

To stay forward-compatible we therefore:

1. Try to import the real :class:`strands.memory.MemoryEntry` /
   :class:`strands.memory.SearchOptions` / :class:`strands.memory.AddMessagesContext`.
   If present, we re-export them verbatim so entries are byte-for-byte the type
   the manager expects.
2. Otherwise we fall back to local mirrors with the same public shape.

Either way, ``GraphitiMemoryStore`` is written against these names and behaves
identically.
"""

from __future__ import annotations

from typing import Any

# JSON-compatible metadata mapping (scores, ids, timestamps, etc.). Mirrors
# ``strands.memory.types.Metadata``.
Metadata = dict[str, Any]

try:  # pragma: no cover - exercised only when the memory module is installed.
    from strands.memory import (  # type: ignore[attr-defined]
        AddMessagesContext,
        MemoryEntry,
        SearchOptions,
    )

    _USING_REAL_MEMORY_TYPES = True
except ImportError:  # pragma: no cover - the common case on published releases.
    from dataclasses import dataclass

    from typing_extensions import TypedDict

    _USING_REAL_MEMORY_TYPES = False

    @dataclass
    class MemoryEntry:  # type: ignore[no-redef]
        """A single memory entry retrieved from or stored to a memory store.

        Mirror of ``strands.memory.types.MemoryEntry``.

        Attributes:
            content: The textual content of the entry.
            store_name: Name of the store this entry came from. Populated by the
                ``MemoryManager`` during search; stores need not set it.
            metadata: JSON-compatible metadata (scores, ids, timestamps, etc.).
        """

        content: str
        store_name: str | None = None
        metadata: Metadata | None = None

    class SearchOptions(TypedDict, total=False):  # type: ignore[no-redef]
        """Options passed to ``MemoryStore.search``.

        Mirror of ``strands.memory.types.SearchOptions``.
        """

        max_search_results: int

    @dataclass
    class AddMessagesContext:  # type: ignore[no-redef]
        """Context the manager supplies to ``MemoryStore.add_messages``.

        Mirror of ``strands.memory.types.AddMessagesContext``. Intentionally
        empty so fields can be added later without a breaking change.
        """


__all__ = [
    "AddMessagesContext",
    "MemoryEntry",
    "Metadata",
    "SearchOptions",
]
