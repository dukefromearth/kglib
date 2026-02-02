from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from kglib.mcp.server import MCPServerConfig


class MCPConfigError(ValueError):
    pass


def build_mcp_config(config_path: Path | None, overrides: dict[str, Any]) -> MCPServerConfig:
    data = _load_config(config_path)
    merged = dict(data)
    for key, value in overrides.items():
        if value is not None:
            merged[key] = value

    repo_root = merged.get("repo_root")
    if repo_root is None:
        raise MCPConfigError("repo_root is required")

    transport = (_coerce_str(merged.get("transport")) or "stdio").lower()
    path = merged.get("path")
    if path is None:
        if transport == "sse":
            path = "/sse/"
        elif transport == "http":
            path = "/mcp/"
        else:
            path = "/mcp/"

    config = MCPServerConfig(
        repo_root=Path(repo_root),
        graph_json=_coerce_path(merged.get("graph_json")),
        build_graph=bool(merged.get("build_graph", False)),
        strict_graph_load=bool(merged.get("strict_graph_load", False)),
        drop_dangling_edges=bool(merged.get("drop_dangling_edges", True)),
        retrieval_depth=_coerce_int(merged.get("retrieval_depth"), 1),
        policy_config=_coerce_path(merged.get("policy_config")),
        policy_redact=bool(merged.get("policy_redact", True)),
        transport=transport,
        host=_coerce_str(merged.get("host")) or "127.0.0.1",
        port=_coerce_int(merged.get("port"), 8000),
        path=str(path),
        stateless_http=bool(merged.get("stateless_http", False)),
        log_level=_coerce_str(merged.get("log_level")),
        resource_max_lines=_coerce_int(merged.get("resource_max_lines"), 200),
        resource_max_bytes=_coerce_int(merged.get("resource_max_bytes"), 20000),
        resource_max_entries=_coerce_int(merged.get("resource_max_entries"), 500),
        resource_allow_extensions=_normalize_exts(_coerce_tuple(merged.get("resource_allow_extensions"))),
        resource_allow_paths=_coerce_tuple(merged.get("resource_allow_paths")),
        resource_deny_paths=_coerce_tuple(merged.get("resource_deny_paths")),
        audit_log_path=_coerce_path(merged.get("audit_log_path")),
    )
    _validate_config(config)
    return config


def config_to_dict(config: MCPServerConfig) -> dict[str, Any]:
    return {
        "repo_root": str(config.repo_root),
        "graph_json": _path_or_none(config.graph_json),
        "build_graph": config.build_graph,
        "strict_graph_load": config.strict_graph_load,
        "drop_dangling_edges": config.drop_dangling_edges,
        "retrieval_depth": config.retrieval_depth,
        "policy_config": _path_or_none(config.policy_config),
        "policy_redact": config.policy_redact,
        "transport": config.transport,
        "host": config.host,
        "port": config.port,
        "path": config.path,
        "stateless_http": config.stateless_http,
        "log_level": config.log_level,
        "resource_max_lines": config.resource_max_lines,
        "resource_max_bytes": config.resource_max_bytes,
        "resource_max_entries": config.resource_max_entries,
        "resource_allow_extensions": config.resource_allow_extensions,
        "resource_allow_paths": config.resource_allow_paths,
        "resource_deny_paths": config.resource_deny_paths,
        "audit_log_path": _path_or_none(config.audit_log_path),
    }


def _load_config(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    payload = json.loads(Path(path).read_text())
    if not isinstance(payload, dict):
        raise MCPConfigError("MCP config must be a JSON object")
    return payload


def _coerce_path(value: Any) -> Path | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    return Path(text)


def _coerce_tuple(value: Any) -> tuple[str, ...] | None:
    if value is None:
        return None
    if isinstance(value, (list, tuple, set)):
        items = [str(item).strip() for item in value if str(item).strip()]
        return tuple(items)
    if isinstance(value, str):
        items = [item.strip() for item in value.split(",") if item.strip()]
        return tuple(items)
    text = str(value).strip()
    return (text,) if text else None


def _normalize_exts(values: tuple[str, ...] | None) -> tuple[str, ...] | None:
    if values is None:
        return None
    normalized: list[str] = []
    for value in values:
        if not value:
            continue
        ext = value if value.startswith(".") else f".{value}"
        normalized.append(ext)
    return tuple(sorted(set(normalized)))


def _coerce_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _coerce_int(value: Any, default: int) -> int:
    if value is None:
        return default
    return int(value)


def _path_or_none(value: Path | None) -> str | None:
    if value is None:
        return None
    return str(value)


def _validate_config(config: MCPServerConfig) -> None:
    repo_root = Path(config.repo_root)
    if not repo_root.exists() or not repo_root.is_dir():
        raise MCPConfigError(f"repo_root is not a valid directory: {repo_root}")
    if config.graph_json is None and not config.build_graph:
        raise MCPConfigError("graph_json is required when build_graph is False")
    if config.graph_json is not None and not config.build_graph:
        graph_path = Path(config.graph_json)
        if not graph_path.exists() or not graph_path.is_file():
            raise MCPConfigError(f"graph_json path not found: {graph_path}")
    if config.policy_config is not None:
        policy_path = Path(config.policy_config)
        if not policy_path.exists() or not policy_path.is_file():
            raise MCPConfigError(f"policy_config path not found: {policy_path}")
    if config.resource_max_lines <= 0:
        raise MCPConfigError("resource_max_lines must be > 0")
    if config.resource_max_bytes <= 0:
        raise MCPConfigError("resource_max_bytes must be > 0")
    if config.resource_max_entries <= 0:
        raise MCPConfigError("resource_max_entries must be > 0")
    if config.retrieval_depth < 0:
        raise MCPConfigError("retrieval_depth must be >= 0")
    if config.transport not in {"stdio", "http", "sse"}:
        raise MCPConfigError(f"Unsupported transport: {config.transport}")
    if config.transport in {"http", "sse"}:
        if not config.host:
            raise MCPConfigError("host is required for HTTP/SSE transport")
        if config.port <= 0 or config.port > 65535:
            raise MCPConfigError("port must be between 1 and 65535")
        if not config.path.startswith("/"):
            raise MCPConfigError("path must start with '/' for HTTP/SSE transport")
        if not config.resource_allow_paths:
            raise MCPConfigError("resource_allow_paths is required for HTTP/SSE transport")
    if config.transport == "stdio" and config.stateless_http:
        raise MCPConfigError("stateless_http only applies to HTTP transport")
