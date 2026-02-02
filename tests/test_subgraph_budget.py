from kglib.core.models import Edge, Node
from kglib.retrieval.subgraph import SubgraphBudget, budget_subgraph


def test_budget_keeps_seed_and_neighbor():
    node_a = Node(id="A", type="Function", properties={"name": "alpha"})
    node_b = Node(id="B", type="Function", properties={"name": "beta"})
    node_c = Node(id="C", type="Function", properties={"name": "gamma"})
    edge_ab = Edge(id="E1", src="A", dst="B", type="CALLS")
    edge_bc = Edge(id="E2", src="B", dst="C", type="CALLS")

    budget = SubgraphBudget(max_nodes=2, score_decay=0.5)
    nodes, edges, scores = budget_subgraph(
        [node_a, node_b, node_c],
        [edge_ab, edge_bc],
        seed_scores={"A": 1.0},
        budget=budget,
    )

    assert [n.id for n in nodes] == ["A", "B"]
    assert [e.id for e in edges] == ["E1"]
    assert scores["A"] > scores["B"] >= 0.0


def test_budget_edge_priority():
    node_a = Node(id="A", type="Function", properties={"name": "alpha"})
    node_b = Node(id="B", type="Function", properties={"name": "beta"})
    node_c = Node(id="C", type="Function", properties={"name": "gamma"})
    edge_imports = Edge(id="E1", src="A", dst="B", type="IMPORTS")
    edge_calls = Edge(id="E2", src="A", dst="C", type="CALLS")

    budget = SubgraphBudget(max_edges=1)
    nodes, edges, _scores = budget_subgraph(
        [node_a, node_b, node_c],
        [edge_imports, edge_calls],
        seed_scores={"A": 1.0},
        budget=budget,
    )

    assert {n.id for n in nodes} == {"A", "B", "C"}
    assert len(edges) == 1
    assert edges[0].type == "CALLS"


def test_budget_falls_back_to_order_without_scores():
    node_a = Node(id="A", type="DocBlock", properties={"name": "alpha"})
    node_b = Node(id="B", type="DocBlock", properties={"name": "beta"})
    node_c = Node(id="C", type="DocBlock", properties={"name": "gamma"})

    budget = SubgraphBudget(max_nodes=2)
    nodes, edges, _scores = budget_subgraph(
        [node_a, node_b, node_c],
        [],
        seed_scores=None,
        budget=budget,
    )

    assert [n.id for n in nodes] == ["A", "B"]
    assert edges == []
