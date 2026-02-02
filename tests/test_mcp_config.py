from pathlib import Path

import json
import pytest

from kglib.mcp.config import MCPConfigError, build_mcp_config, config_to_dict


def test_build_mcp_config_from_json(tmp_path: Path):
    graph_path = tmp_path / "graph.json"
    graph_path.write_text("{}", encoding="utf-8")
    cfg_path = tmp_path / "mcp.json"
    cfg_path.write_text(
        json.dumps(
            {
                "repo_root": str(tmp_path),
                "graph_json": str(graph_path),
                "build_graph": False,
                "transport": "http",
                "host": "0.0.0.0",
                "port": 8080,
                "resource_max_entries": 123,
                "resource_allow_extensions": ["py", ".md"],
                "resource_allow_paths": ["src/**"],
                "resource_deny_paths": ["**/secrets/**"],
            }
        ),
        encoding="utf-8",
    )
    config = build_mcp_config(cfg_path, {})
    assert config.repo_root == tmp_path
    assert config.graph_json == graph_path
    assert config.resource_allow_extensions == (".md", ".py")
    assert config.resource_allow_paths == ("src/**",)
    assert config.resource_deny_paths == ("**/secrets/**",)
    assert config.resource_max_entries == 123
    assert config.transport == "http"
    assert config.host == "0.0.0.0"
    assert config.port == 8080


def test_build_mcp_config_overrides(tmp_path: Path):
    graph_path = tmp_path / "graph.json"
    graph_path.write_text("{}", encoding="utf-8")
    cfg_path = tmp_path / "mcp.json"
    cfg_path.write_text(
        json.dumps({"repo_root": str(tmp_path), "graph_json": str(graph_path)}),
        encoding="utf-8",
    )
    overrides = {
        "build_graph": True,
        "retrieval_depth": 2,
        "resource_allow_extensions": ("py",),
    }
    config = build_mcp_config(cfg_path, overrides)
    assert config.build_graph is True
    assert config.retrieval_depth == 2
    assert config.resource_allow_extensions == (".py",)


def test_build_mcp_config_requires_repo_root():
    with pytest.raises(MCPConfigError):
        build_mcp_config(None, {})


def test_build_mcp_config_requires_graph_when_not_building(tmp_path: Path):
    cfg_path = tmp_path / "mcp.json"
    cfg_path.write_text(json.dumps({"repo_root": str(tmp_path)}), encoding="utf-8")
    with pytest.raises(MCPConfigError):
        build_mcp_config(cfg_path, {})


def test_build_mcp_config_rejects_missing_graph_path(tmp_path: Path):
    cfg_path = tmp_path / "mcp.json"
    cfg_path.write_text(json.dumps({"repo_root": str(tmp_path), "graph_json": "missing.json"}), encoding="utf-8")
    with pytest.raises(MCPConfigError):
        build_mcp_config(cfg_path, {})


def test_build_mcp_config_allows_missing_graph_when_building(tmp_path: Path):
    cfg_path = tmp_path / "mcp.json"
    cfg_path.write_text(
        json.dumps({"repo_root": str(tmp_path), "graph_json": "missing.json", "build_graph": True}),
        encoding="utf-8",
    )
    config = build_mcp_config(cfg_path, {})
    assert config.build_graph is True


def test_build_mcp_config_invalid_transport(tmp_path: Path):
    graph_path = tmp_path / "graph.json"
    graph_path.write_text("{}", encoding="utf-8")
    cfg_path = tmp_path / "mcp.json"
    cfg_path.write_text(
        json.dumps({"repo_root": str(tmp_path), "graph_json": str(graph_path), "transport": "ftp"}),
        encoding="utf-8",
    )
    with pytest.raises(MCPConfigError):
        build_mcp_config(cfg_path, {})


def test_build_mcp_config_requires_allow_paths_for_http(tmp_path: Path):
    graph_path = tmp_path / "graph.json"
    graph_path.write_text("{}", encoding="utf-8")
    cfg_path = tmp_path / "mcp.json"
    cfg_path.write_text(
        json.dumps(
            {
                "repo_root": str(tmp_path),
                "graph_json": str(graph_path),
                "transport": "http",
                "host": "127.0.0.1",
                "port": 8000,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(MCPConfigError):
        build_mcp_config(cfg_path, {})


def test_config_to_dict_roundtrip(tmp_path: Path):
    graph_path = tmp_path / "graph.json"
    graph_path.write_text("{}", encoding="utf-8")
    cfg_path = tmp_path / "mcp.json"
    cfg_path.write_text(
        json.dumps({"repo_root": str(tmp_path), "graph_json": str(graph_path)}),
        encoding="utf-8",
    )
    config = build_mcp_config(cfg_path, {"build_graph": True})
    payload = config_to_dict(config)
    assert payload["repo_root"] == str(tmp_path)
    assert payload["build_graph"] is True
