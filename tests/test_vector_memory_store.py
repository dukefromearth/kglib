from kglib.vector.memory_store import InMemoryVectorStore


def test_memory_vector_store_query_orders_by_score():
    store = InMemoryVectorStore(metric="cosine", normalize=True)
    store.upsert("A", [1.0, 0.0], {"tag": "alpha"})
    store.upsert("B", [0.0, 1.0], {"tag": "beta"})
    hits = store.query([1.0, 0.1], k=2)
    assert hits
    assert hits[0]["id"] == "A"


def test_memory_vector_store_filters_payload():
    store = InMemoryVectorStore(metric="dot", normalize=False)
    store.upsert("A", [1.0, 0.0], {"tag": "alpha"})
    store.upsert("B", [0.0, 1.0], {"tag": "beta"})
    hits = store.query([1.0, 1.0], k=2, filters={"tag": "beta"})
    assert len(hits) == 1
    assert hits[0]["id"] == "B"


def test_memory_vector_store_dimension_mismatch():
    store = InMemoryVectorStore()
    store.upsert("A", [1.0, 0.0], {})
    try:
        store.query([1.0, 0.0, 0.0], k=1)
        assert False, "Expected dimension mismatch"
    except ValueError as exc:
        assert "dimension mismatch" in str(exc).lower()


def test_memory_vector_store_delete():
    store = InMemoryVectorStore()
    store.upsert("A", [1.0, 0.0], {})
    store.delete("A")
    hits = store.query([1.0, 0.0], k=1)
    assert hits == []
