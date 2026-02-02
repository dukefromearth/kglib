from kglib.core.models import Edge, Node
from kglib.core.schema import EdgeTypeSpec, NodeTypeSpec, Schema
from kglib.core.validation import validate_schema


def test_schema_validation_passes():
    schema = Schema(
        node_types={"Service": NodeTypeSpec(name="Service", required_properties=["name"])},
        edge_types={
            "DEPENDS_ON": EdgeTypeSpec(
                name="DEPENDS_ON", allowed_src=["Service"], allowed_dst=["Service"]
            )
        },
    )

    nodes = [
        Node(id="S1", type="Service", properties={"name": "Payments"}),
        Node(id="S2", type="Service", properties={"name": "Auth"}),
    ]
    edges = [Edge(id="E1", src="S1", dst="S2", type="DEPENDS_ON")]

    validate_schema(nodes, edges, schema)


def test_schema_validation_fails_on_missing_property():
    schema = Schema(
        node_types={"Service": NodeTypeSpec(name="Service", required_properties=["name"])},
    )
    nodes = [Node(id="S1", type="Service", properties={})]
    edges = []

    try:
        validate_schema(nodes, edges, schema)
        assert False, "Expected validation to fail"
    except Exception as exc:
        assert "missing required property" in str(exc)
