from kglib.core.models import Edge, Node
from kglib.retrieval.simple_retriever import SimpleGraphRetriever
from kglib.store.memory_store import InMemoryGraphStore


def test_memory_store_upsert_and_subgraph():
    store = InMemoryGraphStore()
    node_a = Node(id="A", type="Entity")
    node_b = Node(id="B", type="Entity")
    edge = Edge(id="E1", src="A", dst="B", type="RELATED")

    store.upsert_node(node_a)
    store.upsert_node(node_b)
    store.upsert_edge(edge)

    result = store.subgraph(["A"], depth=1)
    assert any(item.id == "A" for item in result if hasattr(item, "id"))
    assert any(getattr(item, "id", None) == "E1" for item in result)


def test_memory_store_search_and_dump():
    store = InMemoryGraphStore()
    node_a = Node(id="A", type="Entity", properties={"name": "Alice"})
    node_b = Node(id="B", type="Entity", properties={"name": "Bob"})
    edge = Edge(id="E1", src="A", dst="B", type="RELATED")

    store.upsert_node(node_a)
    store.upsert_node(node_b)
    store.upsert_edge(edge)

    matches = store.search_nodes("Alice", k=5)
    assert matches and matches[0].id == "A"

    exported = store.dump()
    assert len(exported["nodes"]) == 2
    assert len(exported["edges"]) == 1

    store2 = InMemoryGraphStore()
    store2.load(exported)
    exported2 = store2.dump()
    assert exported2 == exported


def test_simple_retriever_with_memory_store():
    store = InMemoryGraphStore()
    node_a = Node(id="A", type="Entity", properties={"name": "Alice"})
    node_b = Node(id="B", type="Entity", properties={"name": "Bob"})
    edge = Edge(id="E1", src="A", dst="B", type="RELATED")

    store.upsert_node(node_a)
    store.upsert_node(node_b)
    store.upsert_edge(edge)

    retriever = SimpleGraphRetriever(store)
    result = retriever.retrieve("Alice", k=5)
    assert any(node.id == "A" for node in result.nodes)


def test_memory_store_subgraph_missing_node():
    store = InMemoryGraphStore()
    result = store.subgraph(["missing"], depth=1)
    assert result == []


def test_memory_store_load_strict_raises():
    store = InMemoryGraphStore()
    data = {"nodes": [{"type": "Entity"}], "edges": []}
    try:
        store.load(data, strict=True)
        assert False, "Expected strict load to raise"
    except ValueError as exc:
        assert "rejected" in str(exc)


def test_memory_store_load_drops_dangling_edges():
    store = InMemoryGraphStore()
    data = {
        "nodes": [{"id": "A", "type": "Entity"}],
        "edges": [{"id": "E1", "src": "A", "dst": "B", "type": "RELATED"}],
    }
    stats = store.load(data, drop_dangling_edges=True)
    assert stats["edges_loaded"] == 0
    assert stats["edges_dangling"] == 1
    assert store.iter_edges() == []
