<div align="center">
  <div>
    <a href="https://strandsagents.com">
      <img src="https://strandsagents.com/latest/assets/logo-github.svg" alt="Strands Agents" width="55px" height="105px">
    </a>
  </div>
  <h1>strands-graphiti</h1>
  <h2>A Graphiti temporal knowledge-graph <code>MemoryStore</code> for Strands Agents.</h2>
  <p>
    <a href="https://strandsagents.com/">Strands Docs</a> ◆
    <a href="https://github.com/strands-agents/sdk-python">Python SDK</a> ◆
    <a href="https://github.com/getzep/graphiti">Graphiti</a> ◆
    <a href="https://strandsagents.com/latest/community/community-packages/">Community Packages</a>
  </p>
</div>

`strands-graphiti` provides **`GraphitiMemoryStore`**, an implementation of the
Strands `MemoryStore` contract backed by [Graphiti](https://github.com/getzep/graphiti)
(Apache-2.0) — a **bi-temporal knowledge-graph** memory layer. It maps Graphiti's
hybrid (vector + keyword) search onto `MemoryStore.search()` and Graphiti's
episode ingestion onto `MemoryStore.add()` / `add_messages()`, preserving the
bi-temporal model (`valid_at` / `invalid_at` / `created_at` / `expired_at`) in
each entry's metadata.

> [!IMPORTANT]
> **Copy, read, and review before production.** This is a community package, not
> an official Strands component. Treat it as a starting point: read the source,
> understand how it talks to your graph backend, and adapt it to your security,
> tenancy, and cost requirements before relying on it.

## Installation

```bash
pip install "strands-graphiti[graphiti]"
```

`graphiti-core` is an **optional** dependency declared under the `graphiti`
extra. Installing it bare (`pip install strands-graphiti`) lets you import the
package and run your own tests, but you must install the extra to actually talk
to a graph.

### Backend requirement

Graphiti needs a backing graph database — **Neo4j**, **FalkorDB**, or **Kuzu** —
plus an embedding/LLM provider for entity extraction. See the
[Graphiti quickstart](https://github.com/getzep/graphiti#quick-start) for setup.
`strands-graphiti` itself never starts a database; you inject a configured
Graphiti client (or build one via `from_connection`).

## Usage

```python
import asyncio

from graphiti_core import Graphiti
from strands_graphiti import GraphitiMemoryStore


async def main() -> None:
    # Bring your own configured Graphiti client.
    client = Graphiti("bolt://localhost:7687", "neo4j", "password")
    await client.build_indices_and_constraints()  # once, per Graphiti setup

    store = GraphitiMemoryStore(client, group_id="user-123", max_search_results=5)

    # Write: ingested as a Graphiti episode and extracted into the graph.
    await store.add("Kendra prefers window seats on long-haul flights.")

    # Read: hybrid search over the temporal graph.
    for entry in await store.search("seating preference"):
        print(entry.content)
        print("  valid_at:", entry.metadata["valid_at"])


asyncio.run(main())
```

### With a `MemoryManager`

Once the Strands `memory` module is available in your `strands-agents` release,
register the store with a `MemoryManager` plugin. Because `MemoryStore` is a
structural `Protocol`, `GraphitiMemoryStore` satisfies it without any subclassing:

```python
from strands import Agent
from strands.memory import MemoryManager  # available once released

manager = MemoryManager(stores=[store])
agent = Agent(plugins=[manager])
```

### Building the client lazily

```python
from strands_graphiti import GraphitiMemoryStore

store = GraphitiMemoryStore.from_connection(
    "bolt://localhost:7687",
    "neo4j",
    "password",
    store_kwargs={"name": "kg", "group_id": "tenant-7"},
)
await store.client.build_indices_and_constraints()
```

## The `MemoryStore` contract

`GraphitiMemoryStore` exposes the declarative identity attributes and methods of
the Strands `MemoryStore` Protocol:

| Member | Type | Notes |
|--------|------|-------|
| `name` | `str` | Store identifier used to target it in memory tools. |
| `description` | `str \| None` | Included in tool descriptions. |
| `max_search_results` | `int \| None` | Default per-search cap (falls back to Graphiti's default of 10). |
| `writable` | `bool` | Whether the manager routes writes here. |
| `extraction` | `bool \| ExtractionConfig \| None` | Passed through; Graphiti extracts server-side, so usually left off. |
| `async search(query, options)` | → `list[MemoryEntry]` | Hybrid edge search; honours `max_search_results`. |
| `async add(content, metadata)` | → backend result | Ingests one episode. |
| `async add_messages(messages, context)` | → backend result | Ingests a message batch as one episode. |

### Metadata mapping

Each `MemoryEntry` from `search()` carries the matched **fact** as `content` and
preserves Graphiti's edge fields in `metadata` (timestamps are ISO-8601 strings
so the metadata stays JSON-safe):

`uuid`, `name`, `group_id`, `source_node_uuid`, `target_node_uuid`, `episodes`,
`created_at`, `valid_at`, `invalid_at`, `expired_at`, `score` (when reranked),
and any edge `attributes`.

## Compatibility note

The Strands `MemoryStore` contract is a structural `typing.Protocol`. This
package imports `MemoryEntry` / `SearchOptions` from `strands.memory` when that
module is present and otherwise falls back to local, identically-shaped mirrors —
so it works against current published `strands-agents` releases *and* future
ones that ship the memory module, with no code change on your side.

## Development

```bash
pip install -e ".[dev]"
hatch run prepare    # format + lint + typecheck + test
```

Individual checks:

```bash
hatch run test
hatch run lint
hatch run typecheck
hatch run format
```

Unit tests mock the Graphiti client entirely — they do **not** require
`graphiti-core` or a running graph database.

## License

Apache 2.0 — see [LICENSE](LICENSE). Graphiti is also Apache-2.0.
