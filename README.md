# kglib

Local-first knowledge graph library for agentic systems.

This repository provides a modular KG stack focused on local, free tooling. It includes:
- core data models and interfaces
- graph store adapters
- ingestion pipeline
- hybrid retrieval utilities
- agent tool wrappers

See `KG_LIB_IMPLEMENTATION_PLAN.md` for the build plan.

Local services (optional):
```
docker compose up -d
```

OpenTelemetry (optional):
```
python -m pip install -e ".[observability]"
python - <<'PY'
from kglib.observability import configure_tracing, configure_metrics, OTelTracer, OTelMetricsRecorder
from kglib.ingest.parsers.model_parser import ModelParser, ModelParserConfig

configure_tracing(service_name="kglib")
configure_metrics(service_name="kglib")

tracer = OTelTracer("kglib.ingest")
metrics = OTelMetricsRecorder("kglib.ingest")
parser = ModelParser(client=..., config=ModelParserConfig(allow_llm=True, metrics=metrics, tracer=tracer))
PY
```

MCP server (FastMCP, optional):
```
python -m pip install -e ".[mcp]"
python - <<'PY'
from pathlib import Path
from kglib.mcp import MCPServerConfig, build_server

config = MCPServerConfig(
    repo_root=Path("."),
    graph_json=Path("repo_graph.json"),
    build_graph=False,
    audit_log_path=Path("logs/mcp_audit.jsonl"),
    resource_allow_paths=("src/**", "README.md", "KG_*.md"),
)
mcp = build_server(config)
mcp.run()
PY
```
Or via CLI:
```
kg mcp-serve --config mcp.json
```
Streamable HTTP (hosted/server mode):
```
kg mcp-serve --config mcp.json --transport http --host 0.0.0.0 --port 8000 --path /mcp/
```
Stateless HTTP (multi-instance load balancing):
```
kg mcp-serve --config mcp.json --transport http --stateless-http
```
Environment config:
```
export KGLIB_MCP_CONFIG=mcp.json
kg mcp-serve
```
Dump resolved config:
```
kg mcp-serve --config mcp.json --dump-config
```
Validate config only:
```
kg mcp-serve --config mcp.json --validate-config
```
Dry run (load graph + print stats):
```
kg mcp-serve --config mcp.json --dry-run
```

CLI:
- List parsers: `kg parsers`
- Ingest: `kg ingest --source <path> [--parser auto|markdown|text|unstructured|model] [--parser-config ./parser.json] [--include-chunks] [--include-ext .md,.txt] [--exclude-ext .pdf] [--max-file-bytes 200000] [--embed-fields name,text,...] [--use-lmstudio ...] [--no-synthesize-entities] [--store memory|neo4j|memgraph --neo4j-uri bolt://localhost:7687]`
- Repo ingest (AST + docs): `kg ingest-repo --repo <path> [--doc-parser markdown|text|model] [--doc-parser-config ./parser.json] [--doc-ext .md,.txt] [--include-doc-chunks] [--export repo_graph.json]`
  - Languages: Python + TypeScript/TSX by default (`--no-include-typescript` to disable, `--typescript-ext` to override)
  - Optional policy filters on write: add `--policy-config policy.json --policy-on-violation skip`
  - Doc linking: `--no-link-docs` to disable, `--doc-link-max 8` to cap links per DocBlock
- Query (Neo4j): `kg query --cypher "<cypher>" --neo4j-uri ...`
- Retrieve (memory export): `kg retrieve --query "<text>" --graph-json export.json`
  - Lexical BM25: add `--lexical`
  - Ensemble (BM25 + graph): add `--ensemble`
  - Routing (heuristic strategy selection): add `--routing`
  - Hybrid (vector + BM25): add `--hybrid` (requires embeddings)
  - Rerank results: add `--rerank` (requires embeddings)
  - Strict graph load: add `--strict-graph-load`
  - Drop dangling edges on load: add `--drop-dangling-edges`
  - Cache embeddings: add `--emb-cache cache_emb.npz --save-emb-cache`
  - Embed specific fields: add `--embed-fields name,doc,text`
  - Show full metadata (scores, ranks): add `--verbose`
  - Pretty-print JSON: add `--pretty`
  - Control subgraph size: add `--max-nodes 40 --max-edges 80 --edge-priority DEFINES,CALLS,TESTED_BY`
  - Policy filters/redaction: add `--deny-classifications secret` or `--policy-config policy.json`
- Symbols (search/definition/usage): `kg symbols --graph-json export.json --action search --query "<text>"`
  - Actions: search, definition, callers, tests, examples, docs, usage
- Graph stats: `kg graph-stats --graph-json export.json`
- Graph summary: `kg graph-summary --graph-json export.json --top-n 5`
- Materialize per-component subgraphs + reverse deps: `kg materialize-repo-graph-subgraphs --graph-json repo_graph.json [--scopes src/kglib/orchestration,...] [--watch]`
- File slices (safe path + span): `kg slice --repo <path> --path src/kglib/core/models.py --span 1-120`
- Repo resource URI fetch: `kg resource --uri "repo:///src/kglib/core/models.py#L1-L120"`
- Graph stats resource: `kg resource --uri "repo://graph/stats"`
- Graph summary resource: `kg resource --uri "repo://graph/summary?top=5"`
- Repo snapshot resource: `kg resource --uri "repo://snapshot?prefix=src&limit=50"`
- MCP tool schemas resource: `kg resource --uri "repo://mcp/schemas"`
- Memgraph adapter: `MemgraphGraphStore` (Bolt/Neo4j driver)
  - Ingest (docs/code): `kg ingest --source <path> --store memgraph --neo4j-uri bolt://localhost:7687`
  - Repo ingest: `kg ingest-repo --store memgraph --neo4j-uri bolt://localhost:7687`
  - Query: `kg query --store memgraph --neo4j-uri bolt://localhost:7687 --cypher "MATCH (n) RETURN n LIMIT 3"`

Policy config example (JSON):
```
{
  "deny_node_types": ["Secret"],
  "deny_edge_types": ["SENSITIVE_REL"],
  "classification_key": "classification",
  "deny_classifications": ["secret", "restricted"],
  "redact_node_properties": ["pii", "secrets"],
  "redact_edge_properties": ["notes"],
  "redact_value": "[REDACTED]"
}
```
See `examples/policy_config.json` for a ready-to-use template.
- Eval (Ragas + LM Studio): `kg eval --dataset dataset.json`
- Graph lint: `kg lint-graph --graph-json export.json [--schema-json schema.json --strict --fail-on-warnings]`
- Policy lint: `kg lint-policy --graph-json export.json --policy-config policy.json --strict`
- Sample schema: `src/kglib/examples/data/schema/basic_schema.json`
- Sample graph: `src/kglib/examples/data/graph/sample_graph.json`
- Quality gate: `kg quality --pytest --with-ruff --with-mypy --graph-json export.json`
- Quality gate (policy lint): `kg quality --graph-json export.json --policy-config policy.json --policy-strict`
- CI runs the default `kg quality --pytest` job on pushes and PRs.

Quick example (no extra dependencies):
```
python -m kglib.examples.minimal_pipeline
```

Dev setup (lint/tests):
```
python -m pip install -e ".[dev]"
pytest -q
```

Real-world example (incident + service dependency graph):
```
python -m kglib.examples.real_world_incident
```

Local LLM integration (Ollama or LM Studio):
- LLM relation extraction: `kglib.ingest.extractors.LLMRelationExtractor`
- Embeddings: `OllamaEmbedder` or `OpenAICompatEmbedder`
Example (Ollama running locally):
```
python -m kglib.examples.llm_relation_ollama
```
LLM-backed chunking example (OpenAI-compatible server required):
```
python -m kglib.examples.llm_chunking
```
Code-aware chunking config template:
`src/kglib/examples/data/parser/code_chunker_config.json`
Note: LLM-backed parsing requires explicit opt-in (`allow_llm=true`) and redaction is enabled by default.
To send data to non-local endpoints, set `data_boundary=external` or `allow_external=true` in the parser config.
CLI example (external endpoint):
```
kg ingest --source ./docs --parser model --allow-llm-parser \
  --llm-allow-external --llm-data-boundary external \
  --parser-config ./parser.json
```

LLM redaction customization (ModelParser):
```
{
  "allow_llm": true,
  "redact": true,
  "redaction": {
    "replacement_template": "[REDACTED:{name}]",
    "rules": [
      {"name": "email", "pattern": "\\\\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\\\.[A-Za-z]{2,}\\\\b"},
      {"name": "internal_id", "pattern": "\\\\bEMP-[0-9]{6}\\\\b", "replacement": "[REDACTED:employee_id]"}
    ]
  }
}
```
Schema: `schemas/redaction_config.schema.json`.

LM Studio hybrid retrieval example:
```
python -m kglib.examples.lmstudio_hybrid_retrieval
```
Incident example with LM Studio (relations + hybrid retrieval):
```
python -m kglib.examples.real_world_incident_lmstudio
```

Space missions example (topical, Artemis/Gateway/Starship; LM Studio optional for semantic search):
```
python -m kglib.examples.space_missions
```

Space missions eval (LM Studio / OpenAI-compatible required):
```
python -m kglib.examples.space_eval
```

Meta repo Q&A (ingest this repo; LM Studio optional, caches supported):
```
# default (sentence-transformers), build graph and run query
python -m kglib.examples.meta_repo_qna "Where is the ingest pipeline implemented?"

# reuse saved graph and embedding cache (if present)
python -m kglib.examples.meta_repo_qna "Where is the ingest pipeline implemented?" --graph-json cache_graph.json --emb-cache cache_emb.npz

# build and save artifacts for reuse
python -m kglib.examples.meta_repo_qna "Where is the ingest pipeline implemented?" --export-graph cache_graph.json --emb-cache cache_emb.npz --save-emb-cache

# choose retrieval strategy (hybrid, lexical, graph, ensemble, routing)
python -m kglib.examples.meta_repo_qna "Where is the ingest pipeline implemented?" --strategy routing
```

High-quality multi-language repo ingest + hybrid search (Memgraph optional):
```
python -m kglib.examples.high_quality_repo_search --repo /path/to/repo --embedder sentence-transformers --query "transaction boundaries"
python -m kglib.examples.high_quality_repo_search --repo /path/to/repo --store memgraph --use-lmstudio-relations --embedder lmstudio --query "where is the auth filter?"
```
