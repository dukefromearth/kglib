from kglib.core.models import Edge, Node, RetrievalResult
from kglib.retrieval.rerank import RerankingRetriever


class StaticRetriever:
    def __init__(self, nodes, edges=None):
        self._nodes = nodes
        self._edges = edges or []

    def retrieve(self, query: str, k: int = 10, strategy: str | None = None) -> RetrievalResult:
        return RetrievalResult(nodes=self._nodes[:k], edges=self._edges, citations=[])


class TokenEmbedder:
    def embed(self, texts):  # type: ignore[no-untyped-def]
        vectors = []
        for text in texts:
            low = text.lower()
            vectors.append(
                [
                    float("alpha" in low),
                    float("beta" in low),
                    float("gamma" in low),
                ]
            )
        return vectors


def test_reranking_retriever_orders_nodes():
    node_a = Node(id="A", type="Doc", properties={"name": "alpha"})
    node_b = Node(id="B", type="Doc", properties={"name": "beta"})
    base = StaticRetriever([node_b, node_a])
    retriever = RerankingRetriever(base, TokenEmbedder())
    result = retriever.retrieve("alpha", k=2)
    assert result.nodes
    assert result.nodes[0].id == "A"


def test_reranking_retriever_filters_edges():
    node_a = Node(id="A", type="Doc", properties={"name": "alpha"})
    node_b = Node(id="B", type="Doc", properties={"name": "beta"})
    edge = Edge(id="E1", src="A", dst="B", type="RELATED")
    base = StaticRetriever([node_a, node_b], edges=[edge])
    retriever = RerankingRetriever(base, TokenEmbedder(), min_score=0.9, edge_policy="both_in")
    result = retriever.retrieve("alpha", k=2)
    assert any(node.id == "A" for node in result.nodes)
    assert all(e.id != "E1" for e in result.edges)
