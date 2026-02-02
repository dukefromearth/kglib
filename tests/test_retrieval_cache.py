from kglib.core.models import Edge, Node
from kglib.retrieval.cache import CachedEmbedder, LRUCache
from kglib.retrieval.hybrid_retriever import HybridRetriever


class CountingEmbedder:
    def __init__(self) -> None:
        self.calls = 0
        self.texts = 0

    def embed(self, texts):  # type: ignore[no-untyped-def]
        self.calls += 1
        self.texts += len(texts)
        return [[0.0] for _ in texts]


class DummyVectorStore:
    def __init__(self, hits):
        self._hits = hits

    def upsert(self, id, vector, metadata):  # type: ignore[no-untyped-def]
        return None

    def query(self, vector, k, filters=None):  # type: ignore[no-untyped-def]
        return self._hits[:k]

    def delete(self, id):  # type: ignore[no-untyped-def]
        return None


class CountingGraphStore:
    def __init__(self, items):
        self.calls = 0
        self._items = items

    def subgraph(self, node_ids, depth=1):  # type: ignore[no-untyped-def]
        self.calls += 1
        return list(self._items)


def test_cached_embedder_reuses_vectors():
    base = CountingEmbedder()
    cache = LRUCache(max_entries=2)
    embedder = CachedEmbedder(base, cache=cache, namespace="test")
    embedder.embed(["hello"])
    embedder.embed(["hello"])
    assert base.calls == 1
    stats = embedder.last_stats()
    assert stats["hits"] == 1


def test_hybrid_retriever_uses_embedding_and_subgraph_cache():
    node_a = Node(id="A", type="Entity", properties={"name": "Alpha"})
    edge = Edge(id="E1", src="A", dst="A", type="SELF")
    store = CountingGraphStore([node_a, edge])
    vector_store = DummyVectorStore(
        [{"id": "A", "score": 0.9, "payload": {"node_id": "A"}}]
    )
    embedder = CountingEmbedder()
    embedding_cache = LRUCache(max_entries=8)
    subgraph_cache = LRUCache(max_entries=4)
    retriever = HybridRetriever(
        store,
        vector_store,
        embedder,
        embedding_cache=embedding_cache,
        subgraph_cache=subgraph_cache,
        cache_namespace="repo",
    )
    retriever.retrieve("alpha", k=1)
    retriever.retrieve("alpha", k=1)
    assert embedder.calls == 1
    assert store.calls == 1
