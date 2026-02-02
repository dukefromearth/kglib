from kglib.core.models import Edge, Node, RetrievalResult
from kglib.retrieval.ensemble import EnsembleRetriever


class StaticRetriever:
    def __init__(self, nodes, edges=None):
        self._nodes = nodes
        self._edges = edges or []

    def retrieve(self, query: str, k: int = 10, strategy: str | None = None) -> RetrievalResult:
        nodes = self._nodes[:k]
        return RetrievalResult(nodes=nodes, edges=self._edges, citations=[])


def test_ensemble_rrf_prefers_shared_nodes():
    node_a = Node(id="A", type="Doc", properties={"name": "Alpha"})
    node_b = Node(id="B", type="Doc", properties={"name": "Beta"})
    node_c = Node(id="C", type="Doc", properties={"name": "Gamma"})

    r1 = StaticRetriever([node_a, node_b])
    r2 = StaticRetriever([node_b, node_c])

    retriever = EnsembleRetriever([("lexical", r1), ("vector", r2)], rrf_k=10)
    result = retriever.retrieve("query", k=3)
    assert result.nodes
    assert result.nodes[0].id == "B"


def test_ensemble_edge_policy_filters_edges():
    node_a = Node(id="A", type="Entity", properties={"name": "Alice"})
    node_b = Node(id="B", type="Entity", properties={"name": "Bob"})
    node_c = Node(id="C", type="Entity", properties={"name": "Carol"})
    edge_ab = Edge(id="E1", src="A", dst="B", type="RELATED")
    edge_bc = Edge(id="E2", src="B", dst="C", type="RELATED")

    r1 = StaticRetriever([node_a, node_b], edges=[edge_ab])
    r2 = StaticRetriever([node_b, node_c], edges=[edge_bc])

    retriever = EnsembleRetriever(
        [("r1", r1), ("r2", r2)], rrf_k=10, edge_policy="both_in", per_retriever_k=2
    )
    result = retriever.retrieve("query", k=1)
    assert len(result.nodes) == 1
    assert result.nodes[0].id == "B"
    assert result.edges == []
