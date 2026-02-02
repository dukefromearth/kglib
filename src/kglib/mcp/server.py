from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from kglib.audit import AuditLogger, NullAuditLogger
from kglib.ingest.repo_ingest import RepoIngestConfig, RepoIngestor
from kglib.policy import PropertyPolicyConfig, PropertyPolicyEngine
from kglib.policy.enforce import PolicyEnforcedRetriever, filter_graph_items
from kglib.repo import RepoGraph
from kglib.resources import RepoResourceConfig, read_repo_resource, read_repo_snapshot
from kglib.mcp.schemas import tool_schemas
from kglib.retrieval.lexical import BM25Index, BM25Retriever
from kglib.retrieval.simple_retriever import SimpleGraphRetriever
from kglib.store.memory_store import InMemoryGraphStore

@dataclass(frozen=True)
class MCPServerConfig:
    repo_root: Path
    graph_json: Path | None = None
    build_graph: bool = False
    strict_graph_load: bool = False
    drop_dangling_edges: bool = True
    retrieval_depth: int = 1
    policy_config: Path | None = None
    policy_redact: bool = True
    transport: str = "stdio"
    host: str = "127.0.0.1"
    port: int = 8000
    path: str = "/mcp/"
    stateless_http: bool = False
    log_level: str | None = None
    resource_max_lines: int = 200
    resource_max_bytes: int = 20_000
    resource_max_entries: int = 500
    resource_allow_extensions: tuple[str, ...] | None = None
    resource_allow_paths: tuple[str, ...] | None = None
    resource_deny_paths: tuple[str, ...] | None = None
    audit_log_path: Path | None = None

@dataclass
class MCPContext:
    repo_graph: RepoGraph
    store: InMemoryGraphStore
    retrievers: dict[str, object]
    policy_engine: PropertyPolicyEngine | None = None
    policy_redact: bool = True

def build_server(config: MCPServerConfig):
    try:
        from fastmcp import FastMCP  # type: ignore
    except Exception as exc:  # pragma: no cover - optional dependency
        raise ImportError("fastmcp is required. Install with: pip install 'kglib[mcp]' ") from exc

    audit = _build_audit_logger(config)
    ctx = build_context(config, audit_logger=audit)
    resource_cfg = RepoResourceConfig(
        max_lines=config.resource_max_lines,
        max_bytes=config.resource_max_bytes,
        max_entries=config.resource_max_entries,
        allow_extensions=config.resource_allow_extensions,
        allow_paths=config.resource_allow_paths,
        deny_paths=config.resource_deny_paths,
    )

    mcp = FastMCP("kglib")

    if hasattr(mcp, "custom_route"):
        @mcp.custom_route("/health", methods=["GET"])  # type: ignore[misc]
        def health_check():  # pragma: no cover - FastMCP integration
            return "OK"

    @mcp.tool
    def search_symbols(query: str, k: int = 10, types: Optional[list[str]] = None) -> dict:
        """Search repo symbols by name or content."""
        hits = ctx.repo_graph.search_symbols(query, k=k, types=types)
        hits = _filter_nodes_with_policy(hits, ctx, audit, action="search_symbols", details={"query": query, "k": k})
        payload = {"query": query, "hits": [_node_payload(node) for node in hits]}
        audit.log("search_symbols", "ok", {"query": query, "k": k, "hits": len(hits)})
        return payload

    @mcp.tool
    def get_definition(symbol: str, k: int = 10, types: Optional[list[str]] = None) -> dict:
        """Return a symbol definition and its defining modules."""
        node = ctx.repo_graph.resolve_symbol(symbol, types=types)
        if node is None:
            audit.log("get_definition", "miss", {"symbol": symbol})
            return {"found": False, "symbol": None, "defined_in": []}
        node = _filter_node_with_policy(node, ctx, audit, action="get_definition", details={"symbol": symbol})
        if node is None:
            audit.log("get_definition", "deny", {"symbol": symbol})
            return {"found": False, "symbol": None, "defined_in": []}
        modules = ctx.repo_graph.get_defining_modules(node, k=k)
        modules = _filter_nodes_with_policy(
            modules,
            ctx,
            audit,
            action="get_definition",
            details={"symbol": symbol, "kind": "defined_in"},
        )
        audit.log("get_definition", "ok", {"symbol": symbol, "definitions": len(modules)})
        return {
            "found": True,
            "symbol": _node_payload(node),
            "defined_in": [_node_payload(n) for n in modules],
        }

    @mcp.tool
    def get_callers(symbol: str, k: int = 10, types: Optional[list[str]] = None) -> dict:
        """Return callers for a symbol."""
        return _related_tool("get_callers", symbol, k, types, ctx, audit, kind="callers")

    @mcp.tool
    def get_tests(symbol: str, k: int = 10, types: Optional[list[str]] = None) -> dict:
        """Return tests covering a symbol."""
        return _related_tool("get_tests", symbol, k, types, ctx, audit, kind="tests")

    @mcp.tool
    def get_examples(symbol: str, k: int = 10, types: Optional[list[str]] = None) -> dict:
        """Return examples covering a symbol."""
        return _related_tool("get_examples", symbol, k, types, ctx, audit, kind="examples")

    @mcp.tool
    def get_docs(symbol: str, k: int = 10, types: Optional[list[str]] = None) -> dict:
        """Return doc blocks mentioning a symbol."""
        return _related_tool("get_docs", symbol, k, types, ctx, audit, kind="docs")

    @mcp.tool
    def retrieve_subgraph(query: str, k: int = 10, strategy: Optional[str] = None) -> dict:
        """Retrieve a subgraph for a query."""
        strategy_key = (strategy or "graph").lower()
        retriever = ctx.retrievers.get(strategy_key) or ctx.retrievers["graph"]
        result = retriever.retrieve(query, k=k)  # type: ignore[attr-defined]
        payload = {
            "nodes": [node.model_dump() for node in result.nodes],
            "edges": [edge.model_dump() for edge in result.edges],
            "metadata": result.metadata,
        }
        audit.log(
            "retrieve_subgraph",
            "ok",
            {
                "query": query,
                "k": k,
                "strategy": strategy_key,
                "nodes": len(result.nodes),
                "edges": len(result.edges),
            },
        )
        return payload

    @mcp.tool
    def graph_stats() -> dict:
        """Return graph statistics (node/edge counts and type breakdowns)."""
        stats = ctx.repo_graph.stats()
        audit.log("graph_stats", "ok", stats)
        return stats

    @mcp.tool
    def graph_summary(top_n: int = 5) -> dict:
        """Return a short graph summary with top-N type breakdowns."""
        summary = ctx.repo_graph.summary(top_n=top_n)
        audit.log("graph_summary", "ok", {"top_n": top_n})
        return summary

    @mcp.resource("repo://graph/stats")
    def repo_graph_stats() -> dict:
        """Expose graph stats as a resource."""
        stats = ctx.repo_graph.stats()
        audit.log("repo_graph_stats", "ok", stats)
        return stats

    @mcp.resource("repo://graph/summary{?top}")
    def repo_graph_summary(top: int | None = None) -> dict:
        """Expose graph summary as a resource."""
        summary = ctx.repo_graph.summary(top_n=top or 5)
        audit.log("repo_graph_summary", "ok", {"top": top or 5})
        return summary

    @mcp.resource("repo://mcp/schemas")
    def mcp_schemas() -> dict:
        """Expose MCP tool schemas."""
        payload = tool_schemas()
        audit.log("mcp_schemas", "ok", {"tools": list(payload.get("tools", {}).keys())})
        return payload

    @mcp.resource("repo://snapshot{?prefix,pattern,limit,hash}")
    def repo_snapshot(
        prefix: str | None = None,
        pattern: str | None = None,
        limit: int | None = None,
        hash: bool | None = None,
    ) -> dict:
        """Expose a repo snapshot with optional filters."""
        params: list[str] = []
        if prefix:
            params.append(f"prefix={prefix}")
        if pattern:
            params.append(f"pattern={pattern}")
        if limit is not None:
            params.append(f"limit={limit}")
        if hash:
            params.append("hash=true")
        uri = "repo://snapshot"
        if params:
            uri = uri + "?" + "&".join(params)
        snapshot = read_repo_snapshot(uri, repo_root=config.repo_root, config=resource_cfg)
        audit.log(
            "repo_snapshot",
            "ok",
            {
                "prefix": prefix,
                "pattern": pattern,
                "limit": limit,
                "hash": bool(hash),
                "entries": len(snapshot.entries),
                "total_entries": snapshot.total_entries,
                "truncated": snapshot.truncated,
            },
        )
        return snapshot.to_dict()

    @mcp.resource("repo://{path*}{?start,end,span}")
    def repo_resource(path: str, start: int | None = None, end: int | None = None, span: str | None = None) -> dict:
        """Fetch a file slice from the repo (path-safe, bounded)."""
        query = []
        if span:
            query.append(f"span={span}")
        if start is not None:
            query.append(f"start={start}")
        if end is not None:
            query.append(f"end={end}")
        uri = f"repo:///{path.lstrip('/')}"
        if query:
            uri = uri + "?" + "&".join(query)
        resource_obj = read_repo_resource(uri, repo_root=config.repo_root, config=resource_cfg)
        audit.log("repo_resource", "ok", {"uri": uri})
        return resource_obj.to_dict()

    @mcp.prompt
    def answer_format(query: str) -> str:
        return (
            "You are a repo QA assistant. Answer the question with citations from retrieved files.\n"
            "Question: "
            + query
            + "\n\nFormat:\n"
            "- Direct answer (1-3 bullets).\n"
            "- Evidence: cite file paths and line spans like path:line-start-line-end.\n"
            "- If evidence is insufficient, say so and list what is missing."
        )

    @mcp.prompt
    def refusal_policy() -> str:
        return (
            "Refuse to answer when evidence is missing or access is denied by policy. "
            "Never guess; ask for more context or a broader retrieval."
        )

    return mcp

def build_context(config: MCPServerConfig, audit_logger: AuditLogger | None = None) -> MCPContext:
    store = InMemoryGraphStore()
    graph_data = None
    if config.graph_json and config.graph_json.exists():
        data = __import__("json").loads(config.graph_json.read_text())
        graph_data = data.get("graph") if isinstance(data, dict) and "graph" in data else data
        store.load(
            graph_data,
            strict=config.strict_graph_load,
            drop_dangling_edges=config.drop_dangling_edges,
        )
    elif config.build_graph:
        ingestor = RepoIngestor(config.repo_root, graph_store=store, config=RepoIngestConfig())
        ingestor.ingest()
    else:
        raise ValueError("graph_json missing and build_graph is False")

    repo_graph = RepoGraph.from_store(store)
    graph_retriever = SimpleGraphRetriever(store, depth=config.retrieval_depth)
    lexical_index = BM25Index(store.iter_nodes())
    lexical_retriever = BM25Retriever(store, lexical_index, depth=config.retrieval_depth)

    retrievers: dict[str, object] = {
        "graph": graph_retriever,
        "lexical": lexical_retriever,
    }

    policy_engine = _load_policy_engine(config.policy_config)
    if policy_engine is not None:
        retrievers = {
            key: PolicyEnforcedRetriever(
                retriever,
                policy_engine,
                redact=config.policy_redact,
                audit_logger=audit_logger,
            )
            for key, retriever in retrievers.items()
        }

    return MCPContext(
        repo_graph=repo_graph,
        store=store,
        retrievers=retrievers,
        policy_engine=policy_engine,
        policy_redact=config.policy_redact,
    )

def _load_policy_engine(policy_config: Path | None):
    if policy_config is None:
        return None
    try:
        payload = __import__("json").loads(policy_config.read_text())
    except Exception as exc:
        raise ValueError(f"Failed to load policy config: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("Policy config must be a JSON object")
    config = PropertyPolicyConfig(
        deny_node_types=_coerce_str_tuple(payload.get("deny_node_types")),
        deny_edge_types=_coerce_str_tuple(payload.get("deny_edge_types")),
        classification_key=str(payload.get("classification_key") or "classification"),
        deny_classifications=_coerce_str_tuple(payload.get("deny_classifications")),
        redact_node_properties=_coerce_str_tuple(payload.get("redact_node_properties")),
        redact_edge_properties=_coerce_str_tuple(payload.get("redact_edge_properties")),
        redact_value=payload.get("redact_value"),
    )
    return PropertyPolicyEngine(config)

def _coerce_str_tuple(value) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return tuple(item.strip() for item in value.split(",") if item.strip())
    if isinstance(value, (list, tuple, set)):
        items = []
        for item in value:
            if item is None:
                continue
            text = str(item).strip()
            if text:
                items.append(text)
        return tuple(items)
    text = str(value).strip()
    return (text,) if text else ()

def _build_audit_logger(config: MCPServerConfig) -> AuditLogger:
    if config.audit_log_path is None:
        return NullAuditLogger()
    return AuditLogger(config.audit_log_path)

def _related_tool(
    action: str,
    symbol: str,
    k: int,
    types: Optional[list[str]],
    ctx: MCPContext,
    audit: AuditLogger,
    kind: str,
) -> dict:
    node = ctx.repo_graph.resolve_symbol(symbol, types=types)
    if node is None:
        audit.log(action, "miss", {"symbol": symbol})
        return {"found": False, "symbol": None, "items": []}
    node = _filter_node_with_policy(node, ctx, audit, action=action, details={"symbol": symbol})
    if node is None:
        audit.log(action, "deny", {"symbol": symbol})
        return {"found": False, "symbol": None, "items": []}
    if kind == "callers":
        items = ctx.repo_graph.get_callers(node, k=k)
    elif kind == "tests":
        items = ctx.repo_graph.get_tests(node, k=k)
    elif kind == "examples":
        items = ctx.repo_graph.get_examples(node, k=k)
    elif kind == "docs":
        items = ctx.repo_graph.get_docs(node, k=k)
    else:
        items = []
    items = _filter_nodes_with_policy(items, ctx, audit, action=action, details={"symbol": symbol, "kind": kind})
    audit.log(action, "ok", {"symbol": symbol, "items": len(items)})
    return {"found": True, "symbol": _node_payload(node), "items": [_node_payload(n) for n in items]}


def _filter_nodes_with_policy(
    nodes: list,
    ctx: MCPContext,
    audit: AuditLogger,
    action: str,
    details: dict,
):
    if ctx.policy_engine is None:
        return nodes
    kept, _edges, stats = filter_graph_items(nodes, [], ctx.policy_engine, redact=ctx.policy_redact)
    if stats.get("nodes_dropped", 0) > 0:
        payload = {"action": action, **details, **stats}
        audit.log("policy_filter", "deny", payload)
    return kept


def _filter_node_with_policy(
    node,
    ctx: MCPContext,
    audit: AuditLogger,
    action: str,
    details: dict,
):
    if ctx.policy_engine is None:
        return node
    kept, _edges, stats = filter_graph_items([node], [], ctx.policy_engine, redact=ctx.policy_redact)
    if stats.get("nodes_dropped", 0) > 0:
        payload = {"action": action, **details, **stats}
        audit.log("policy_filter", "deny", payload)
        return None
    return kept[0]

def _node_payload(node) -> dict[str, Any]:
    path = None
    span = None
    if node.provenance:
        if node.provenance.source_id:
            path = node.provenance.source_id
        if node.provenance.source_chunk:
            span = node.provenance.source_chunk
    if not path:
        path_val = node.properties.get("path")
        path = str(path_val) if path_val else None
    if not span:
        start = node.properties.get("lineno")
        end = node.properties.get("end_lineno")
        if start is not None:
            span = f"{start}-{end or start}"
    return {
        "id": node.id,
        "type": node.type,
        "name": node.properties.get("name"),
        "qualname": node.properties.get("qualname"),
        "path": path,
        "span": span,
        "signature": node.properties.get("signature"),
    }
