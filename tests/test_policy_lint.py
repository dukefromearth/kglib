from kglib.core.models import Edge, Node
from kglib.policy import PropertyPolicyConfig, lint_policy


def test_lint_policy_flags_unprotected_nodes():
    config = PropertyPolicyConfig()
    nodes = [Node(id="N1", type="Doc", properties={"classification": "pii"})]
    result = lint_policy(nodes, [], config, sensitive_tags=("pii",))
    assert result.status == "warn"
    assert result.stats["nodes_unprotected"] == 1


def test_lint_policy_accepts_denied_classifications():
    config = PropertyPolicyConfig(deny_classifications=("pii",))
    nodes = [Node(id="N1", type="Doc", properties={"classification": "pii"})]
    result = lint_policy(nodes, [], config, sensitive_tags=("pii",))
    assert result.status == "ok"


def test_lint_policy_accepts_denied_edge_types():
    config = PropertyPolicyConfig(deny_edge_types=("Sensitive",))
    edges = [Edge(id="E1", src="A", dst="B", type="Sensitive", properties={"classification": "phi"})]
    result = lint_policy([], edges, config, sensitive_tags=("phi",))
    assert result.status == "ok"
