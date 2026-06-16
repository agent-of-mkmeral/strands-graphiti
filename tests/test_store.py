"""Unit tests for :class:`strands_graphiti.GraphitiMemoryStore`.

These tests mock the Graphiti client entirely --- they never touch
``graphiti-core`` or a running graph database. They verify the search/add
mapping, metadata fidelity (including the bi-temporal model), ``max_search_results``
handling, optional write-sink detection, and lazy-import behaviour.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import pytest

from strands_graphiti import GraphitiMemoryStore, MemoryEntry


@dataclass
class FakeEntityEdge:
    """A stand-in for ``graphiti_core.edges.EntityEdge``."""

    uuid: str
    fact: str
    name: str = "RELATES_TO"
    group_id: str = "default"
    source_node_uuid: str = "src-uuid"
    target_node_uuid: str = "tgt-uuid"
    episodes: list[str] = field(default_factory=lambda: ["ep-1"])
    created_at: datetime = field(default_factory=lambda: datetime(2024, 1, 1, tzinfo=timezone.utc))
    valid_at: datetime | None = field(default_factory=lambda: datetime(2024, 1, 2, tzinfo=timezone.utc))
    invalid_at: datetime | None = None
    expired_at: datetime | None = None
    attributes: dict[str, Any] = field(default_factory=dict)


class FakeGraphitiClient:
    """Minimal async fake of the ``graphiti_core.Graphiti`` client.

    Records the arguments of each call so tests can assert the mapping.
    """

    def __init__(self, search_results: list[Any] | None = None) -> None:
        self._search_results = search_results if search_results is not None else []
        self.search_calls: list[dict[str, Any]] = []
        self.add_episode_calls: list[dict[str, Any]] = []

    async def search(
        self,
        query: str,
        center_node_uuid: str | None = None,
        group_ids: list[str] | None = None,
        num_results: int = 10,
        **kwargs: Any,
    ) -> list[Any]:
        self.search_calls.append({"query": query, "group_ids": group_ids, "num_results": num_results})
        return list(self._search_results)

    async def add_episode(self, **kwargs: Any) -> dict[str, Any]:
        self.add_episode_calls.append(kwargs)
        return {"ok": True, "name": kwargs.get("name")}


# --------------------------------------------------------------------------- #
# Construction & identity attributes
# --------------------------------------------------------------------------- #


def test_requires_client() -> None:
    with pytest.raises(ValueError, match="requires a Graphiti client"):
        GraphitiMemoryStore(None)  # type: ignore[arg-type]


def test_identity_attributes_defaults() -> None:
    store = GraphitiMemoryStore(FakeGraphitiClient())
    assert store.name == "graphiti"
    assert store.description is not None
    assert store.max_search_results == 10
    assert store.writable is True
    assert store.extraction is False


def test_identity_attributes_overrides() -> None:
    store = GraphitiMemoryStore(
        FakeGraphitiClient(),
        name="memories",
        description="my graph",
        max_search_results=3,
        writable=False,
        extraction=True,
        group_id="tenant-7",
    )
    assert store.name == "memories"
    assert store.description == "my graph"
    assert store.max_search_results == 3
    assert store.writable is False
    assert store.extraction is True
    assert store.group_id == "tenant-7"


# --------------------------------------------------------------------------- #
# search() mapping & metadata fidelity
# --------------------------------------------------------------------------- #


async def test_search_maps_edges_to_entries() -> None:
    edge = FakeEntityEdge(uuid="e1", fact="Kendra prefers window seats.")
    client = FakeGraphitiClient([edge])
    store = GraphitiMemoryStore(client, group_id="g1")

    results = await store.search("seating")

    assert len(results) == 1
    entry = results[0]
    assert isinstance(entry, MemoryEntry)
    assert entry.content == "Kendra prefers window seats."
    assert entry.metadata is not None
    # group_ids forwarded
    assert client.search_calls[0]["group_ids"] == ["g1"]


async def test_search_metadata_bitemporal_fidelity() -> None:
    edge = FakeEntityEdge(
        uuid="e1",
        fact="A fact",
        created_at=datetime(2024, 3, 1, 12, 0, tzinfo=timezone.utc),
        valid_at=datetime(2024, 3, 2, tzinfo=timezone.utc),
        invalid_at=datetime(2024, 4, 1, tzinfo=timezone.utc),
        expired_at=datetime(2024, 4, 2, tzinfo=timezone.utc),
        attributes={"weight": 0.9},
    )
    store = GraphitiMemoryStore(FakeGraphitiClient([edge]))

    [entry] = await store.search("x")
    md = entry.metadata
    assert md is not None
    assert md["uuid"] == "e1"
    assert md["name"] == "RELATES_TO"
    assert md["source_node_uuid"] == "src-uuid"
    assert md["target_node_uuid"] == "tgt-uuid"
    assert md["episodes"] == ["ep-1"]
    # Bi-temporal timestamps serialized to ISO strings (JSON-safe).
    assert md["created_at"] == "2024-03-01T12:00:00+00:00"
    assert md["valid_at"] == "2024-03-02T00:00:00+00:00"
    assert md["invalid_at"] == "2024-04-01T00:00:00+00:00"
    assert md["expired_at"] == "2024-04-02T00:00:00+00:00"
    assert md["attributes"] == {"weight": 0.9}


async def test_search_includes_score_when_present() -> None:
    edge = FakeEntityEdge(uuid="e1", fact="scored fact")
    edge.score = 0.87  # type: ignore[attr-defined]
    store = GraphitiMemoryStore(FakeGraphitiClient([edge]))

    [entry] = await store.search("x")
    assert entry.metadata is not None
    assert entry.metadata["score"] == 0.87


async def test_search_omits_none_metadata_keys_but_keeps_uuid() -> None:
    edge = FakeEntityEdge(uuid="e1", fact="f", valid_at=None, invalid_at=None, expired_at=None)
    store = GraphitiMemoryStore(FakeGraphitiClient([edge]))

    [entry] = await store.search("x")
    md = entry.metadata
    assert md is not None
    assert "valid_at" not in md
    assert "invalid_at" not in md
    assert "expired_at" not in md
    assert md["uuid"] == "e1"
    # score absent because not set
    assert "score" not in md


async def test_search_empty_results() -> None:
    store = GraphitiMemoryStore(FakeGraphitiClient([]))
    assert await store.search("nothing") == []


async def test_search_handles_none_from_backend() -> None:
    client = FakeGraphitiClient()
    client._search_results = None  # type: ignore[assignment]

    async def _search(*args: Any, **kwargs: Any) -> Any:
        return None

    client.search = _search  # type: ignore[assignment, method-assign]
    store = GraphitiMemoryStore(client)
    assert await store.search("x") == []


async def test_search_content_fallback_when_no_fact() -> None:
    class NoFactEdge:
        uuid = "u1"

        def __str__(self) -> str:
            return "stringified-edge"

    store = GraphitiMemoryStore(FakeGraphitiClient([NoFactEdge()]))
    [entry] = await store.search("x")
    assert entry.content == "stringified-edge"


# --------------------------------------------------------------------------- #
# max_search_results handling
# --------------------------------------------------------------------------- #


async def test_search_uses_store_default_limit() -> None:
    client = FakeGraphitiClient([])
    store = GraphitiMemoryStore(client, max_search_results=5)
    await store.search("x")
    assert client.search_calls[0]["num_results"] == 5


async def test_search_per_call_limit_overrides_default() -> None:
    client = FakeGraphitiClient([])
    store = GraphitiMemoryStore(client, max_search_results=5)
    await store.search("x", {"max_search_results": 2})
    assert client.search_calls[0]["num_results"] == 2


async def test_search_falls_back_to_graphiti_default_when_unset() -> None:
    client = FakeGraphitiClient([])
    store = GraphitiMemoryStore(client, max_search_results=None)
    await store.search("x")
    assert client.search_calls[0]["num_results"] == 10


async def test_search_defensively_caps_returned_results() -> None:
    # Backend returns more than requested; store must slice.
    edges = [FakeEntityEdge(uuid=f"e{i}", fact=f"f{i}") for i in range(5)]
    store = GraphitiMemoryStore(FakeGraphitiClient(edges), max_search_results=2)
    results = await store.search("x")
    assert len(results) == 2


async def test_search_limit_floored_to_one() -> None:
    client = FakeGraphitiClient([])
    store = GraphitiMemoryStore(client)
    await store.search("x", {"max_search_results": 0})
    assert client.search_calls[0]["num_results"] == 1


async def test_search_no_group_id_forwards_none() -> None:
    client = FakeGraphitiClient([])
    store = GraphitiMemoryStore(client, group_id=None)
    await store.search("x")
    assert client.search_calls[0]["group_ids"] is None


# --------------------------------------------------------------------------- #
# add() mapping
# --------------------------------------------------------------------------- #


async def test_add_maps_to_episode() -> None:
    client = FakeGraphitiClient()
    store = GraphitiMemoryStore(client, group_id="g1", source_description="src")
    result = await store.add("Kendra likes tea.")

    assert result == {"ok": True, "name": client.add_episode_calls[0]["name"]}
    call = client.add_episode_calls[0]
    assert call["episode_body"] == "Kendra likes tea."
    assert call["group_id"] == "g1"
    assert call["source_description"] == "src"
    assert isinstance(call["reference_time"], datetime)


async def test_add_honours_metadata_overrides() -> None:
    client = FakeGraphitiClient()
    store = GraphitiMemoryStore(client)
    ref = datetime(2023, 5, 1, tzinfo=timezone.utc)
    await store.add(
        "content",
        metadata={
            "name": "custom-name",
            "source_description": "custom-src",
            "reference_time": ref,
        },
    )
    call = client.add_episode_calls[0]
    assert call["name"] == "custom-name"
    assert call["source_description"] == "custom-src"
    assert call["reference_time"] == ref


async def test_add_parses_iso_reference_time() -> None:
    client = FakeGraphitiClient()
    store = GraphitiMemoryStore(client)
    await store.add("c", metadata={"reference_time": "2022-07-04T00:00:00+00:00"})
    call = client.add_episode_calls[0]
    assert call["reference_time"] == datetime(2022, 7, 4, tzinfo=timezone.utc)


async def test_add_default_reference_time_is_utc() -> None:
    client = FakeGraphitiClient()
    store = GraphitiMemoryStore(client)
    await store.add("c")
    call = client.add_episode_calls[0]
    assert call["reference_time"].tzinfo is not None


async def test_add_coerces_naive_iso_reference_time_to_utc() -> None:
    client = FakeGraphitiClient()
    store = GraphitiMemoryStore(client)
    # Naive ISO string (no offset) must become tz-aware UTC.
    await store.add("c", metadata={"reference_time": "2024-01-01T00:00:00"})
    rt = client.add_episode_calls[0]["reference_time"]
    assert rt.tzinfo is not None
    assert rt == datetime(2024, 1, 1, tzinfo=timezone.utc)


async def test_add_coerces_naive_datetime_reference_time_to_utc() -> None:
    client = FakeGraphitiClient()
    store = GraphitiMemoryStore(client)
    await store.add("c", metadata={"reference_time": datetime(2024, 6, 1, 9, 30)})
    rt = client.add_episode_calls[0]["reference_time"]
    assert rt.tzinfo is not None


async def test_add_uses_store_group_id_by_default() -> None:
    client = FakeGraphitiClient()
    store = GraphitiMemoryStore(client, group_id="store-g")
    await store.add("c")
    assert client.add_episode_calls[0]["group_id"] == "store-g"


async def test_add_honours_per_call_group_id_override() -> None:
    client = FakeGraphitiClient()
    store = GraphitiMemoryStore(client, group_id="store-g")
    await store.add("c", metadata={"group_id": "call-g"})
    assert client.add_episode_calls[0]["group_id"] == "call-g"


# --------------------------------------------------------------------------- #
# add_messages() mapping
# --------------------------------------------------------------------------- #


async def test_add_messages_flattens_to_role_lines() -> None:
    client = FakeGraphitiClient()
    store = GraphitiMemoryStore(client)
    messages = [
        {"role": "user", "content": [{"text": "Hi there"}]},
        {"role": "assistant", "content": [{"text": "Hello!"}]},
    ]
    await store.add_messages(messages)
    body = client.add_episode_calls[0]["episode_body"]
    assert body == "user: Hi there\nassistant: Hello!"


async def test_add_messages_handles_string_content_and_non_text_blocks() -> None:
    client = FakeGraphitiClient()
    store = GraphitiMemoryStore(client)
    messages = [
        {"role": "user", "content": "plain string"},
        {"role": "assistant", "content": [{"toolUse": {"name": "x"}}, {"text": "after tool"}]},
    ]
    await store.add_messages(messages)
    body = client.add_episode_calls[0]["episode_body"]
    assert body == "user: plain string\nassistant: after tool"


async def test_add_messages_defaults_role() -> None:
    client = FakeGraphitiClient()
    store = GraphitiMemoryStore(client)
    await store.add_messages([{"content": [{"text": "no role"}]}])
    body = client.add_episode_calls[0]["episode_body"]
    assert body == "user: no role"


# --------------------------------------------------------------------------- #
# Optional-method / write-sink detection (mirrors the manager's _has_method)
# --------------------------------------------------------------------------- #


def _has_method(store: object, name: str, protocol: type | None = None) -> bool:
    """Faithful replica of ``strands.memory.types._has_method``.

    Inspects the store's *type* (so a method merely inherited from the Protocol
    stub counts as "not implemented"), defaulting to ``None`` when absent.
    """
    method = getattr(type(store), name, None)
    if method is None:
        return False
    if protocol is not None and method is getattr(protocol, name, None):
        return False
    return callable(method)


class _MemoryStoreProtocolStub:
    """Stand-in for the real ``MemoryStore`` Protocol's optional-method stubs.

    Used to exercise the manager's identity-based detection: a class that does
    not define a method (and does not inherit this stub) must be reported as
    "not implemented".
    """

    async def search(self, query: str, options: Any = None) -> Any: ...
    async def add(self, content: str, metadata: Any = None) -> Any: ...
    async def add_messages(self, messages: Any, context: Any = None) -> Any: ...
    def get_tools(self) -> Any: ...


def test_store_implements_required_and_optional_methods() -> None:
    store = GraphitiMemoryStore(FakeGraphitiClient())
    # Required + provided write sinks are detected as implemented.
    assert _has_method(store, "search", _MemoryStoreProtocolStub)
    assert _has_method(store, "add", _MemoryStoreProtocolStub)
    assert _has_method(store, "add_messages", _MemoryStoreProtocolStub)


def test_get_tools_correctly_detected_as_not_implemented() -> None:
    """The store deliberately omits ``get_tools``; detection must report absence.

    Mirrors the manager's logic exactly: ``getattr(type(store), "get_tools",
    None)`` is ``None`` for our non-inheriting class, so the manager will never
    call it. No AttributeError, no spurious "implemented" signal.
    """
    store = GraphitiMemoryStore(FakeGraphitiClient())
    assert getattr(type(store), "get_tools", None) is None
    assert _has_method(store, "get_tools", _MemoryStoreProtocolStub) is False


def test_writable_store_has_at_least_one_write_sink() -> None:
    """A writable store must provide ``add`` or ``add_messages`` (manager invariant)."""
    store = GraphitiMemoryStore(FakeGraphitiClient(), writable=True)
    has_sink = _has_method(store, "add", _MemoryStoreProtocolStub) or _has_method(
        store, "add_messages", _MemoryStoreProtocolStub
    )
    assert has_sink


def test_store_satisfies_memory_store_protocol_shape() -> None:
    """All MemoryStore Protocol attributes/methods are present and typed."""
    store = GraphitiMemoryStore(FakeGraphitiClient())
    for attr in ("name", "description", "max_search_results", "writable", "extraction"):
        assert hasattr(store, attr)
    import inspect

    assert inspect.iscoroutinefunction(store.search)
    assert inspect.iscoroutinefunction(store.add)
    assert inspect.iscoroutinefunction(store.add_messages)


# --------------------------------------------------------------------------- #
# Lazy import behaviour
# --------------------------------------------------------------------------- #


def test_import_graphiti_raises_helpful_error_when_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    from strands_graphiti import store as store_mod

    real_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "graphiti_core" or name.startswith("graphiti_core."):
            raise ImportError("no graphiti")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ImportError, match="strands-graphiti\\[graphiti\\]"):
        store_mod._import_graphiti()


def test_from_connection_lazy_imports(monkeypatch: pytest.MonkeyPatch) -> None:
    from strands_graphiti import store as store_mod

    captured: dict[str, Any] = {}

    class FakeGraphitiCls:
        def __init__(self, uri: str, user: str, password: str, **kwargs: Any) -> None:
            captured["args"] = (uri, user, password)
            captured["kwargs"] = kwargs

    monkeypatch.setattr(store_mod, "_import_graphiti", lambda: FakeGraphitiCls)
    store = GraphitiMemoryStore.from_connection("bolt://localhost:7687", "neo4j", "pw", store_kwargs={"name": "kg"})
    assert isinstance(store, GraphitiMemoryStore)
    assert store.name == "kg"
    assert captured["args"] == ("bolt://localhost:7687", "neo4j", "pw")


def test_resolve_episode_type_string_fallback() -> None:
    """Without graphiti-core importable, episode type resolves to the raw string."""
    import builtins

    from strands_graphiti import store as store_mod

    # The fallback path: if graphiti_core.nodes is unavailable, return the string.
    real_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name.startswith("graphiti_core"):
            raise ImportError("no graphiti")
        return real_import(name, *args, **kwargs)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(builtins, "__import__", fake_import)
        assert store_mod._resolve_episode_type("text") == "text"
