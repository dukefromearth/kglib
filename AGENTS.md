# AGENTS.md

This file provides repo-specific guidance for automated coding agents.

You should make the best decisions for the user and the codebase. Be forward thinking. Implement as much as you'd like that you're interested in and would be good for the library. All features should be useful to the user.

## Quick context
- kglib is a local-first knowledge graph library for agentic systems (Python 3.12+).
- Source code: `src/kglib/`; tests: `tests/`; examples: `src/kglib/examples/`.
- Architecture/reference docs: `KG_SPEC.md`, `KG_LIB_IMPLEMENTATION_PLAN.md`, `KG_LIB_TOOLING_2026.md`.

## Setup
- Install dev deps: `python -m pip install -e ".[dev]"`.
- Optional extras: `.[neo4j,memgraph,vector-faiss,vector-qdrant,parsing,spacy,entity-resolution,embeddings,rerank,local-llm,orchestration,observability,eval,mcp]`.

## Common commands
- Tests: `pytest -q`.
- Lint: `ruff check .`.
- Type check: `mypy src`.
- CI-style gate: `kg quality --pytest` (add `--with-ruff --with-mypy` as needed).

## Implementation notes
- CLI entry point is `kg` in `src/kglib/cli/main.py` (Typer).
- Core data models live in `src/kglib/core/models.py` (Pydantic).
- Ingestion: `src/kglib/ingest/`; retrieval: `src/kglib/retrieval/`; graph stores: `src/kglib/store/`.
- Vector adapters: `src/kglib/vector/`; policy enforcement: `src/kglib/policy/`; MCP server: `src/kglib/mcp/`.

## Testing expectations
- Add/adjust pytest coverage in `tests/` for new behavior.
- Keep unit tests fast; examples under `src/kglib/examples/` are for manual runs.
