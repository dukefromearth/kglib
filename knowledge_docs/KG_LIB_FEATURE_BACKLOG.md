# KG Lib Feature Backlog (Living)

Last updated: 2026-01-31

Legend: planned | in-progress | shipped | deferred

## Active (next up)
- GraphStore adapters for Neptune (optional extras) - planned

## Done (recent)
- Streamable HTTP hosting flags for mcp-serve (transport/host/port/path/stateless) - shipped (2026-01-30)
- Graph summary helper + CLI + MCP tool/resource - shipped (2026-01-30)
- MCP dry-run mode (load graph + stats) - shipped (2026-01-30)
- MCP config validation (path checks) + CLI flag --validate-config - shipped (2026-01-30)
- MCP config env var + dump-config support - shipped (2026-01-30)
- Repo resource alias for graph stats (repo://graph/stats) - shipped (2026-01-30)
- MCP CLI launcher with JSON config support - shipped (2026-01-30)
- Graph stats helper + CLI + MCP tool - shipped (2026-01-30)
- MCP server scaffold (FastMCP tools/resources/prompts + audit logging) - shipped (2026-01-30)
- MCP tool schemas for `search_symbols`, `get_definition`, `get_callers`, `get_tests`, `retrieve_subgraph` - shipped (2026-01-30)
- Resource URIs for repo snapshots + file slices (path allowlist + provenance) - shipped (2026-01-30)
- Audit logging for tool calls + policy violations (append-only log) - shipped (2026-01-30)
- CI quality gates for GraphRAG metrics (faithfulness, context precision/recall) - shipped (2026-01-30)
- Hybrid retriever caching policy (embeddings + subgraph cache) - shipped (2026-01-30)
- Policy linting for redaction coverage (PII/PHI tags) - shipped (2026-01-30)
- GraphStore adapter for Memgraph (optional extra) - shipped (2026-01-30)
- Repo ingest: cross-file call graph resolution (beyond same-file AST) - shipped (2026-01-30)
- Repo resource URI resolver + CLI (`kg resource`) - shipped (2026-01-30)
- Safe file slice utility + CLI (`kg slice`) - shipped (2026-01-30)
- CLI symbol inspection command (`kg symbols`) - shipped (2026-01-30)
- DocBlock -> symbol DOCUMENTS links during repo ingest - shipped (2026-01-30)
- RepoGraph symbol query helper + tool wrappers (search/definition/callers/tests/examples) - shipped (2026-01-30)

## MCP Hosting Spec (Streamable HTTP)
- Transport: FastMCP HTTP (Streamable HTTP) for hosted deployments; STDIO for local/dev. - shipped
- Endpoint: default `/mcp/` path; allow override via config `path` for custom routing. - shipped
- Run mode: `mcp.run(transport="http", host="0.0.0.0", port=8000, path="/mcp/")`. - shipped
- Health check: add `@mcp.custom_route("/health", methods=["GET"])` returning `OK`. - shipped
- Scaling: enable `stateless_http` when load balanced; stateful HTTP only for single instance. - shipped (flag supported)
- Security: require `resource_allow_paths` for HTTP/SSE; deny-by-default if unset. - shipped
- Policy: apply policy/redaction to tool outputs and resource reads (not just retrievers). - in-progress (resource reads still lack redaction)
- Exposure control: use FastMCP include/exclude tags to gate tools/resources/prompts per environment. - planned
- Observability: audit log tool/resource access; prefer async/batched logging for HTTP throughput. - in-progress (async/batched logging pending)
