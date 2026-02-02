from pathlib import Path

import json

from kglib.mcp import build_context, MCPServerConfig


def test_build_context_loads_graph(tmp_path: Path):
    graph_path = tmp_path / "graph.json"
    graph_path.write_text(
        json.dumps(
            {
                "nodes": [
                    {
                        "id": "Node:1",
                        "type": "Entity",
                        "properties": {"name": "alpha"},
                        "provenance": None,
                    }
                ],
                "edges": [],
            }
        ),
        encoding="utf-8",
    )
    config = MCPServerConfig(
        repo_root=tmp_path,
        graph_json=graph_path,
        build_graph=False,
    )
    ctx = build_context(config)
    stats = ctx.repo_graph.stats()
    assert stats["nodes"] == 1
    assert stats["edges"] == 0
