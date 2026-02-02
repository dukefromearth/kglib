from kglib.core.models import Edge, Node
from kglib.retrieval.hybrid_retriever import HybridRetriever
from kglib.retrieval.lexical import BM25Index, BM25Retriever
from kglib.store.memory_store import InMemoryGraphStore


class DummyEmbedder:
    def embed(self, texts):  # type: ignore[no-untyped-def]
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


def test_bm25_index_ranks_expected_node():
    nodes = [
        Node(id="A", type="Doc", properties={"name": "Alpha Beta"}),
        Node(id="B", type="Doc", properties={"name": "Gamma"}),
    ]
    index = BM25Index(nodes)
    hits = index.search("alpha", k=2)
    assert hits
    assert hits[0][0] == "A"


def test_bm25_retriever_returns_edges():
    store = InMemoryGraphStore()
    node_a = Node(id="A", type="Entity", properties={"name": "Alice"})
    node_b = Node(id="B", type="Entity", properties={"name": "Bob"})
    edge = Edge(id="E1", src="A", dst="B", type="RELATED")
    store.upsert_node(node_a)
    store.upsert_node(node_b)
    store.upsert_edge(edge)

    index = BM25Index(store.iter_nodes())
    retriever = BM25Retriever(store, index, depth=1)
    result = retriever.retrieve("Alice", k=5)
    assert any(node.id == "A" for node in result.nodes)
    assert any(e.id == "E1" for e in result.edges)


def test_hybrid_retriever_uses_lexical_scores():
    store = InMemoryGraphStore()
    node_a = Node(id="A", type="Entity", properties={"name": "Alpha"})
    node_b = Node(id="B", type="Entity", properties={"name": "Beta"})
    store.upsert_nodes([node_a, node_b])

    index = BM25Index(store.iter_nodes())
    vector_store = DummyVectorStore(
        [{"id": "A", "score": 0.1, "payload": {"node_id": "A"}}]
    )
    retriever = HybridRetriever(
        store,
        vector_store,
        DummyEmbedder(),
        lexical_index=index,
        vector_weight=0.2,
        lexical_weight=0.8,
    )
    result = retriever.retrieve("Beta", k=2)
    node_ids = {node.id for node in result.nodes}
    assert "B" in node_ids
