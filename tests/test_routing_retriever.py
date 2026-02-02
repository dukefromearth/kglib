from kglib.core.models import Node, RetrievalResult
from kglib.retrieval.routing import RoutingRetriever, SimpleQueryClassifier


class StaticRetriever:
    def __init__(self, node_id: str | None) -> None:
        self._node_id = node_id

    def retrieve(self, query: str, k: int = 10, strategy: str | None = None) -> RetrievalResult:
        nodes = []
        if self._node_id is not None:
            nodes.append(Node(id=self._node_id, type="Doc", properties={"name": self._node_id}))
        return RetrievalResult(nodes=nodes, edges=[], citations=[])


class FixedClassifier:
    def __init__(self, strategy: str) -> None:
        self._strategy = strategy

    def classify(self, query: str) -> str:
        return self._strategy


def test_simple_query_classifier_routes_lexical():
    classifier = SimpleQueryClassifier()
    assert classifier.classify("Where is function foo defined?") == "lexical"


def test_simple_query_classifier_routes_graph():
    classifier = SimpleQueryClassifier()
    assert classifier.classify("What does service A depend on?") == "graph"


def test_routing_retriever_uses_strategy():
    router = RoutingRetriever(
        routes={"graph": StaticRetriever("G"), "lexical": StaticRetriever("L")},
        classifier=FixedClassifier("lexical"),
    )
    result = router.retrieve("query", k=1)
    assert result.nodes[0].id == "L"
    assert result.metadata["strategy"] == "lexical"


def test_routing_retriever_fallback_on_empty():
    router = RoutingRetriever(
        routes={"lexical": StaticRetriever(None)},
        classifier=FixedClassifier("lexical"),
        fallback=StaticRetriever("F"),
        fallback_on_empty=True,
    )
    result = router.retrieve("query", k=1)
    assert result.nodes
    assert result.nodes[0].id == "F"
