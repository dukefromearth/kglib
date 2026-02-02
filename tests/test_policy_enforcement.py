import json
from pathlib import Path

from kglib.audit import AuditLogger
from kglib.core.models import Edge, Node, RetrievalResult
from kglib.policy import (
    PolicyEnforcedGraphStore,
    PolicyEnforcedRetriever,
    PropertyPolicyConfig,
    PropertyPolicyEngine,
)
from kglib.store.memory_store import InMemoryGraphStore


class StaticRetriever:
    def __init__(self, nodes, edges=None):
        self._nodes = nodes
        self._edges = edges or []

    def retrieve(self, query: str, k: int = 10, strategy: str | None = None) -> RetrievalResult:
        return RetrievalResult(nodes=self._nodes[:k], edges=self._edges, citations=[])


def test_property_policy_engine_denies_classification():
    policy = PropertyPolicyEngine(PropertyPolicyConfig(deny_classifications=("secret",)))
    node_secret = Node(id="S", type="Doc", properties={"classification": "Secret"})
    node_public = Node(id="P", type="Doc", properties={"classification": "public"})
    assert not policy.check_read_node(node_secret)
    assert policy.check_read_node(node_public)


def test_property_policy_engine_redacts_properties():
    policy = PropertyPolicyEngine(
        PropertyPolicyConfig(redact_node_properties=("pii",), redact_value=None)
    )
    node = Node(id="N", type="Doc", properties={"name": "alpha", "pii": "123"})
    redacted = policy.redact_node(node)
    assert "pii" not in redacted.properties
    assert redacted.properties.get("name") == "alpha"


def test_policy_enforced_retriever_filters_and_reports():
    policy = PropertyPolicyEngine(PropertyPolicyConfig(deny_classifications=("secret",)))
    node_secret = Node(id="S", type="Doc", properties={"classification": "secret"})
    node_public = Node(id="P", type="Doc", properties={"classification": "public"})
    edge = Edge(id="E1", src="S", dst="P", type="RELATED")
    base = StaticRetriever([node_secret, node_public], edges=[edge])
    retriever = PolicyEnforcedRetriever(base, policy)
    result = retriever.retrieve("query", k=2)
    node_ids = {node.id for node in result.nodes}
    assert node_ids == {"P"}
    assert not result.edges
    policy_meta = result.metadata.get("policy")
    assert policy_meta is not None
    assert policy_meta["nodes_dropped"] == 1


def test_policy_enforced_retriever_audit_logs(tmp_path: Path):
    policy = PropertyPolicyEngine(PropertyPolicyConfig(deny_classifications=("secret",)))
    node_secret = Node(id="S", type="Doc", properties={"classification": "secret"})
    node_public = Node(id="P", type="Doc", properties={"classification": "public"})
    base = StaticRetriever([node_secret, node_public])
    log_path = tmp_path / "audit.jsonl"
    logger = AuditLogger(log_path)
    retriever = PolicyEnforcedRetriever(base, policy, audit_logger=logger)
    retriever.retrieve("query", k=2)
    payload = json.loads(log_path.read_text(encoding="utf-8").splitlines()[0])
    assert payload["action"] == "policy_filter"
    assert payload["details"]["nodes_dropped"] == 1


def test_policy_enforced_graph_store_skips_denied_writes():
    policy = PropertyPolicyEngine(PropertyPolicyConfig(deny_node_types=("Secret",)))
    store = InMemoryGraphStore()
    wrapped = PolicyEnforcedGraphStore(store, policy, on_violation="skip")
    wrapped.upsert_node(Node(id="A", type="Secret"))
    wrapped.upsert_node(Node(id="B", type="Public"))
    node_ids = {node.id for node in store.iter_nodes()}
    assert node_ids == {"B"}


def test_policy_enforced_graph_store_audit_logs(tmp_path: Path):
    policy = PropertyPolicyEngine(PropertyPolicyConfig(deny_node_types=("Secret",)))
    store = InMemoryGraphStore()
    log_path = tmp_path / "audit.jsonl"
    logger = AuditLogger(log_path)
    wrapped = PolicyEnforcedGraphStore(store, policy, on_violation="skip", audit_logger=logger)
    wrapped.upsert_node(Node(id="A", type="Secret"))
    payload = json.loads(log_path.read_text(encoding="utf-8").splitlines()[0])
    assert payload["action"] == "policy_violation"
    assert payload["details"]["operation"] == "upsert_node"


def test_policy_enforced_graph_store_filters_reads():
    policy = PropertyPolicyEngine(PropertyPolicyConfig(deny_classifications=("secret",)))
    store = InMemoryGraphStore()
    store.upsert_node(Node(id="A", type="Doc", properties={"classification": "secret"}))
    store.upsert_node(Node(id="B", type="Doc", properties={"classification": "public"}))
    store.upsert_edge(Edge(id="E1", src="A", dst="B", type="RELATED"))
    wrapped = PolicyEnforcedGraphStore(store, policy, on_violation="skip")
    items = wrapped.subgraph(["A", "B"], depth=1)
    node_ids = {item.id for item in items if hasattr(item, "id")}
    assert "A" not in node_ids
    assert "B" in node_ids


def test_policy_enforced_graph_store_search_nodes():
    policy = PropertyPolicyEngine(PropertyPolicyConfig(deny_node_types=("Secret",)))
    store = InMemoryGraphStore()
    store.upsert_node(Node(id="A", type="Secret", properties={"name": "alpha"}))
    store.upsert_node(Node(id="B", type="Public", properties={"name": "alpha"}))
    wrapped = PolicyEnforcedGraphStore(store, policy, on_violation="skip")
    hits = wrapped.search_nodes("alpha", k=5)
    assert [node.id for node in hits] == ["B"]


def test_policy_enforced_graph_store_dump_filters_nodes_edges():
    policy = PropertyPolicyEngine(PropertyPolicyConfig(deny_classifications=("secret",)))
    store = InMemoryGraphStore()
    store.upsert_node(Node(id="A", type="Doc", properties={"classification": "secret"}))
    store.upsert_node(Node(id="B", type="Doc", properties={"classification": "public"}))
    store.upsert_edge(Edge(id="E1", src="A", dst="B", type="RELATED"))
    wrapped = PolicyEnforcedGraphStore(store, policy, on_violation="skip")
    dumped = wrapped.dump()
    node_ids = {node["id"] for node in dumped["nodes"]}
    edge_ids = {edge["id"] for edge in dumped["edges"]}
    assert node_ids == {"B"}
    assert edge_ids == set()
