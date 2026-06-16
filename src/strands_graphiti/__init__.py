"""Strands Graphiti — a temporal knowledge-graph ``MemoryStore`` for Strands Agents.

Backed by `Graphiti <https://github.com/getzep/graphiti>`_ (Apache-2.0), this
package provides :class:`GraphitiMemoryStore`, an implementation of the Strands
``strands.memory.MemoryStore`` Protocol over a bi-temporal knowledge graph.

``graphiti-core`` is an optional dependency. Install it (and a graph backend
such as Neo4j, FalkorDB, or Kuzu) with::

    pip install "strands-graphiti[graphiti]"
"""

from strands_graphiti._types import AddMessagesContext, MemoryEntry, Metadata, SearchOptions
from strands_graphiti.store import GraphitiMemoryStore

__all__ = [
    "AddMessagesContext",
    "GraphitiMemoryStore",
    "MemoryEntry",
    "Metadata",
    "SearchOptions",
]
