from __future__ import annotations

from pathlib import Path
import json
from typing import Optional

import typer

from kglib.ingest.linker.simple_linker import SimpleFuzzyLinker
from kglib.ingest.file_filter import iter_ingest_files, parse_extension_list
from kglib.ingest.pipeline import IngestPipeline
from kglib.store.memory_store import InMemoryGraphStore
from kglib.eval.ragas_eval import evaluate_rag

app = typer.Typer(add_completion=False)


@app.command()
def parsers() -> None:
    """List available document parsers."""
    from kglib.ingest.parsers.registry import list_parsers

    rows = list_parsers()
    if not rows:
        typer.echo("No parsers registered")
        return
    for reg in rows:
        ext = ", ".join(reg.extensions) if reg.extensions else "-"
        mimes = ", ".join(reg.mime_types) if reg.mime_types else "-"
        typer.echo(f"{reg.name}\text={ext}\tmime={mimes}\tpriority={reg.priority}")


@app.command(
    epilog=(
        "Examples:\n"
        "  kg ingest --source ./docs --parser model --allow-llm-parser "
        "--llm-allow-external --llm-data-boundary external "
        "--parser-config ./parser.json\n"
        "  kg ingest --source ./docs --telemetry-brief --schema-mismatch-budget 0\n"
    )
)
def ingest(
    source: Path = typer.Option(..., exists=True, help="Path to document or directory"),
    store: str = typer.Option("memory", help="Store backend: memory, neo4j, or memgraph"),
    neo4j_uri: Optional[str] = typer.Option(None, help="Neo4j URI (bolt://localhost:7687)"),
    neo4j_user: Optional[str] = typer.Option(None, help="Neo4j user"),
    neo4j_password: Optional[str] = typer.Option(None, help="Neo4j password"),
    export: Optional[Path] = typer.Option(None, help="Export JSON when using memory store"),
    use_lmstudio: bool = typer.Option(False, help="Use LM Studio (OpenAI-compatible) for LLM relations"),
    synthesize_entities: bool = typer.Option(
        True,
        help="Synthesize entity nodes from relations when no entities were extracted",
    ),
    lmstudio_base: str = typer.Option("http://localhost:1234/v1", help="LM Studio OpenAI-compatible base URL"),
    lmstudio_chat_model: str = typer.Option("mistralai/ministral-3-14b-reasoning", help="LM Studio chat model"),
    lmstudio_embed_model: Optional[str] = typer.Option(None, help="LM Studio embedding model for vector index"),
    vector_index_path: Optional[Path] = typer.Option(None, help="Path to write FAISS index (requires embed model)"),
    vector_meta_path: Optional[Path] = typer.Option(None, help="Path to write FAISS metadata JSON"),
    parser: str = typer.Option(
        "auto",
        help="Parser to use (auto, markdown, text, unstructured, model)",
    ),
    parser_config: Optional[str] = typer.Option(
        None,
        help="Parser config as JSON string or path to JSON file",
    ),
    allow_llm_parser: bool = typer.Option(
        False,
        help="Allow LLM-backed parsing (required when using parser=model)",
    ),
    llm_redact: Optional[bool] = typer.Option(
        None,
        "--llm-redact/--no-llm-redact",
        help="Redact common PII/secrets before LLM calls",
    ),
    llm_data_boundary: Optional[str] = typer.Option(
        None,
        help="LLM data boundary: local or external",
    ),
    llm_allow_external: Optional[bool] = typer.Option(
        None,
        "--llm-allow-external/--no-llm-allow-external",
        help="Allow non-local LLM endpoints",
    ),
    llm_schema_hash: Optional[str] = typer.Option(
        None,
        help="Expected schema hash for LLM relation extraction",
    ),
    include_chunks: bool = typer.Option(
        False,
        help="Include raw document chunks as nodes for exact recall",
    ),
    include_ext: Optional[str] = typer.Option(
        None,
        help="Comma-separated list of file extensions to include (e.g. .md,.txt)",
    ),
    exclude_ext: Optional[str] = typer.Option(
        None,
        help="Comma-separated list of file extensions to exclude",
    ),
    include_hidden: bool = typer.Option(
        False,
        help="Include hidden files when ingesting directories",
    ),
    max_file_bytes: Optional[int] = typer.Option(
        None,
        help="Skip files larger than this size in bytes",
    ),
    embed_fields: Optional[str] = typer.Option(
        None,
        help="Comma-separated node fields to embed (default includes text/doc/snippet)",
    ),
    policy_config: Optional[Path] = typer.Option(
        None, help="Path to JSON policy config for filtering/redaction"
    ),
    deny_node_types: Optional[str] = typer.Option(None, help="Comma-separated node types to deny"),
    deny_edge_types: Optional[str] = typer.Option(None, help="Comma-separated edge types to deny"),
    deny_classifications: Optional[str] = typer.Option(None, help="Comma-separated classifications to deny"),
    classification_key: str = typer.Option("classification", help="Property key for classification tags"),
    redact_node_props: Optional[str] = typer.Option(None, help="Comma-separated node properties to redact"),
    redact_edge_props: Optional[str] = typer.Option(None, help="Comma-separated edge properties to redact"),
    redact_value: Optional[str] = typer.Option(
        None, help="Replacement value for redacted properties (default: remove)"
    ),
    policy_on_violation: str = typer.Option(
        "raise", help="Policy handling for denied writes: raise or skip"
    ),
    telemetry_log: Optional[Path] = typer.Option(None, help="Path to JSONL ingest telemetry log"),
    telemetry_summary: bool = typer.Option(False, help="Print telemetry summary after ingest"),
    schema_mismatch_budget: Optional[int] = typer.Option(None, help="Max allowed schema hash mismatches"),
    schema_missing_budget: Optional[int] = typer.Option(None, help="Max allowed missing schema hashes"),
    schema_unknown_budget: Optional[int] = typer.Option(None, help="Max allowed unknown schema names"),
    telemetry_brief: bool = typer.Option(False, help="Print brief schema drift summary after ingest"),
    telemetry_health: bool = typer.Option(False, help="Print schema health line after ingest"),
    telemetry_config: Optional[Path] = typer.Option(
        None,
        help="Path to JSON telemetry config (or set KGLIB_TELEMETRY_CONFIG)",
    ),
) -> None:
    try:
        from kglib.ingest.extractors.spacy_ner import SpacyNERExtractor
        from kglib.ingest.extractors.llm_extractor import LLMRelationExtractor
        from kglib.ingest.extractors.combined import CombinedExtractor
        from kglib.ingest.parsers.registry import create_parser, resolve_parser_name
    except Exception as exc:
        typer.echo(str(exc))
        raise typer.Exit(1)

    store = store.lower()
    if store in {"neo4j", "memgraph"}:
        if not neo4j_uri:
            typer.echo("Bolt URI required for neo4j/memgraph")
            raise typer.Exit(1)
        if store == "neo4j":
            if not (neo4j_user and neo4j_password):
                typer.echo("Neo4j credentials required")
                raise typer.Exit(1)
            from kglib.store.neo4j_store import Neo4jGraphStore

            base_store = Neo4jGraphStore(neo4j_uri, neo4j_user, neo4j_password)
        else:
            from kglib.store.memgraph_store import MemgraphGraphStore

            base_store = MemgraphGraphStore(neo4j_uri, neo4j_user or "", neo4j_password or "")
    else:
        base_store = InMemoryGraphStore()

    try:
        policy_engine = _build_policy_engine(
            policy_config=policy_config,
            deny_node_types=deny_node_types,
            deny_edge_types=deny_edge_types,
            deny_classifications=deny_classifications,
            classification_key=classification_key,
            redact_node_props=redact_node_props,
            redact_edge_props=redact_edge_props,
            redact_value=redact_value,
        )
    except ValueError as exc:
        typer.echo(str(exc))
        raise typer.Exit(1) from exc

    if policy_engine is not None:
        from kglib.policy import PolicyEnforcedGraphStore

        try:
            graph_store = PolicyEnforcedGraphStore(
                base_store, policy_engine, on_violation=policy_on_violation, redact=False
            )
        except ValueError as exc:
            typer.echo(str(exc))
            raise typer.Exit(1) from exc
    else:
        graph_store = base_store

    llm_policy = None
    if llm_data_boundary is not None or llm_allow_external is not None:
        from kglib.llm.policy import resolve_endpoint_policy

        llm_policy = resolve_endpoint_policy(
            None,
            data_boundary=llm_data_boundary,
            allow_external=llm_allow_external,
        )

    if telemetry_config is None:
        telemetry_config = _telemetry_env()
    if telemetry_config is not None:
        cfg = _load_telemetry_config(telemetry_config)
        telemetry_log, telemetry_summary, telemetry_brief, telemetry_health, schema_mismatch_budget, schema_missing_budget, schema_unknown_budget = _merge_telemetry_config(
            cfg,
            telemetry_log,
            telemetry_summary,
            telemetry_brief,
            telemetry_health,
            schema_mismatch_budget,
            schema_missing_budget,
            schema_unknown_budget,
        )

    telemetry = None
    if telemetry_log is not None or telemetry_summary or telemetry_brief or telemetry_health or any(
        val is not None for val in (schema_mismatch_budget, schema_missing_budget, schema_unknown_budget)
    ):
        from kglib.observability import IngestTelemetry, StructuredEventLogger

        logger = StructuredEventLogger(telemetry_log) if telemetry_log else None
        telemetry = IngestTelemetry(logger=logger)

    # Build extractor pipeline
    if use_lmstudio:
        extractor_kwargs = {}
        if llm_redact is not None:
            extractor_kwargs["redact"] = llm_redact
        if llm_policy is not None:
            extractor_kwargs["endpoint_policy"] = llm_policy
        if llm_schema_hash is not None:
            extractor_kwargs["structured_schema_hash"] = llm_schema_hash
        llm_extractor = LLMRelationExtractor(
            provider="openai-compat",
            model=lmstudio_chat_model,
            base_url=lmstudio_base,
            **extractor_kwargs,
        )
        try:
            extractor = CombinedExtractor([SpacyNERExtractor(), llm_extractor])
        except Exception:
            extractor = CombinedExtractor([llm_extractor])
    else:
        try:
            extractor = SpacyNERExtractor()
        except Exception:
            from kglib.ingest.extractors.base import Extractor
            from kglib.core.models import ExtractionResult

            class _NoopExtractor(Extractor):
                def extract(self, chunks):
                    return ExtractionResult(entities=[], relations=[])

            extractor = _NoopExtractor()

    linker = SimpleFuzzyLinker()
    parser_choice = (parser or "auto").strip().lower()
    parser_cache: dict[str, object] = {}
    parser_cfg: dict | None = None
    if parser_config:
        try:
            cfg_path = Path(parser_config)
            if cfg_path.exists():
                parser_cfg = json.loads(cfg_path.read_text())
            else:
                parser_cfg = json.loads(parser_config)
        except Exception as exc:
            typer.echo(f"Invalid parser config: {exc}")
            raise typer.Exit(1)
    if (
        allow_llm_parser
        or llm_redact is not None
        or llm_data_boundary is not None
        or llm_allow_external is not None
        or llm_schema_hash is not None
    ):
        parser_cfg = dict(parser_cfg or {})
        if allow_llm_parser:
            parser_cfg.setdefault("allow_llm", True)
        if llm_redact is not None:
            parser_cfg.setdefault("redact", llm_redact)
        if llm_data_boundary is not None:
            parser_cfg.setdefault("data_boundary", llm_data_boundary)
        if llm_allow_external is not None:
            parser_cfg.setdefault("allow_external", llm_allow_external)
        if llm_schema_hash is not None:
            parser_cfg.setdefault("structured_schema_hash", llm_schema_hash)
    if parser_choice == "model":
        allow_llm = False
        if allow_llm_parser:
            allow_llm = True
        if isinstance(parser_cfg, dict) and parser_cfg.get("allow_llm") is True:
            allow_llm = True
        if not allow_llm:
            typer.echo("Model parser requires --allow-llm-parser or allow_llm in parser_config")
            raise typer.Exit(1)

    def _get_parser(path: Path):
        try:
            parser_name = resolve_parser_name(parser_choice, path)
            if parser_name not in parser_cache:
                parser_cache[parser_name] = create_parser(parser_name, config=parser_cfg)
            return parser_cache[parser_name]
        except Exception as exc:  # pragma: no cover - error path
            typer.echo(f"Parser error: {exc}")
            raise typer.Exit(1)

    all_nodes = []
    include_exts = parse_extension_list(include_ext)
    exclude_exts = parse_extension_list(exclude_ext)

    for file in iter_ingest_files(
        source,
        include_exts=include_exts,
        exclude_exts=exclude_exts,
        include_hidden=include_hidden,
        max_file_bytes=max_file_bytes,
    ):
        parser_impl = _get_parser(file)
        pipeline = IngestPipeline(
            parser_impl,
            extractor,
            linker,
            graph_store,
            synthesize_entities=synthesize_entities,
            include_chunk_nodes=include_chunks,
            telemetry=telemetry,
        )
        nodes, _ = pipeline.ingest_path(file)
        all_nodes.extend(nodes)

    # Optional vector indexing with LM Studio embeddings
    if lmstudio_embed_model:
        if vector_index_path is None or vector_meta_path is None:
            typer.echo("vector_index_path and vector_meta_path are required when using lmstudio_embed_model")
            raise typer.Exit(1)
        from kglib.vector import FaissVectorStore, NodeVectorIndexer, OpenAICompatEmbedder

        embedder_kwargs = {}
        if llm_policy is not None:
            embedder_kwargs["endpoint_policy"] = llm_policy
        embedder = OpenAICompatEmbedder(
            model=lmstudio_embed_model,
            base_url=lmstudio_base,
            **embedder_kwargs,
        )
        vector_size = len(embedder.embed(["probe"])[0])
        vstore = FaissVectorStore(vector_size=vector_size)
        indexer = NodeVectorIndexer(vstore, embedder)
        fields = None
        if embed_fields:
            fields = [field.strip() for field in embed_fields.split(",") if field.strip()]
        indexer.index_nodes(all_nodes, text_fields=fields)
        vstore.save(vector_index_path, vector_meta_path)
        typer.echo(f"Saved vector index to {vector_index_path} and metadata to {vector_meta_path}")

    if store == "memory" and export is not None:
        data = base_store.dump()
        export.write_text(__import__("json").dumps(data, indent=2))
        typer.echo(f"Exported memory graph to {export}")

    if telemetry is not None and (telemetry_summary or telemetry_brief or telemetry_health):
        snapshot = telemetry.snapshot()
        if telemetry_summary:
            typer.echo(snapshot)
        if telemetry_brief:
            from kglib.observability.ingest import summarize_telemetry

            typer.echo(summarize_telemetry(snapshot))
        if telemetry_health:
            from kglib.observability.ingest import summarize_telemetry, format_schema_health

            typer.echo(format_schema_health(summarize_telemetry(snapshot)))
    if telemetry is not None:
        _enforce_schema_budgets(
            telemetry.snapshot(),
            schema_mismatch_budget,
            schema_missing_budget,
            schema_unknown_budget,
        )

    typer.echo("Ingestion complete")


@app.command()
def ingest_repo(
    repo: Path = typer.Option(..., exists=True, help="Path to repository root"),
    store: str = typer.Option("memory", help="Store backend: memory, neo4j, or memgraph"),
    neo4j_uri: Optional[str] = typer.Option(None, help="Neo4j URI (bolt://localhost:7687)"),
    neo4j_user: Optional[str] = typer.Option(None, help="Neo4j user"),
    neo4j_password: Optional[str] = typer.Option(None, help="Neo4j password"),
    export: Optional[Path] = typer.Option(None, help="Export JSON when using memory store"),
    include_python: bool = typer.Option(True, help="Include Python AST symbols"),
    include_typescript: bool = typer.Option(True, help="Include TypeScript/TSX AST symbols"),
    include_markdown: bool = typer.Option(True, help="Include Markdown DocBlocks"),
    doc_parser: str = typer.Option(
        "markdown",
        help="Parser for documentation files (markdown, text, model, unstructured)",
    ),
    doc_parser_config: Optional[str] = typer.Option(
        None,
        help="Doc parser config as JSON string or path to JSON file",
    ),
    doc_allow_llm: bool = typer.Option(
        False,
        help="Allow LLM-backed doc parsing (required when doc-parser=model)",
    ),
    doc_llm_redact: Optional[bool] = typer.Option(
        None,
        "--doc-llm-redact/--no-doc-llm-redact",
        help="Redact common PII/secrets before doc LLM parsing",
    ),
    doc_llm_data_boundary: Optional[str] = typer.Option(
        None,
        help="Doc LLM data boundary: local or external",
    ),
    doc_llm_allow_external: Optional[bool] = typer.Option(
        None,
        "--doc-llm-allow-external/--no-doc-llm-allow-external",
        help="Allow non-local doc LLM endpoints",
    ),
    doc_parser_schema_hash: Optional[str] = typer.Option(
        None,
        help="Expected schema hash for doc LLM parser",
    ),
    doc_ext: Optional[str] = typer.Option(
        None,
        help="Comma-separated documentation file extensions (e.g. .md,.txt)",
    ),
    typescript_ext: Optional[str] = typer.Option(
        None,
        help="Comma-separated TypeScript extensions (e.g. .ts,.tsx,.d.ts,.mts,.cts)",
    ),
    include_doc_chunks: bool = typer.Option(
        False,
        help="Include DocumentChunk nodes for doc files during repo ingest",
    ),
    include_hidden: bool = typer.Option(False, help="Include hidden files and directories"),
    exclude_dirs: Optional[str] = typer.Option(
        None, help="Comma-separated directories to exclude (overrides defaults)"
    ),
    max_file_bytes: Optional[int] = typer.Option(None, help="Skip files larger than this size (bytes)"),
    link_docs: bool = typer.Option(
        True, "--link-docs/--no-link-docs", help="Link Markdown DocBlocks to code symbols"
    ),
    doc_link_max_per_block: int = typer.Option(8, help="Max doc links per DocBlock"),
    resolve_cross_file_calls: bool = typer.Option(
        True,
        "--resolve-cross-file-calls/--no-resolve-cross-file-calls",
        help="Resolve call edges across files using imports",
    ),
    policy_config: Optional[Path] = typer.Option(
        None, help="Path to JSON policy config for filtering/redaction"
    ),
    deny_node_types: Optional[str] = typer.Option(None, help="Comma-separated node types to deny"),
    deny_edge_types: Optional[str] = typer.Option(None, help="Comma-separated edge types to deny"),
    deny_classifications: Optional[str] = typer.Option(None, help="Comma-separated classifications to deny"),
    classification_key: str = typer.Option("classification", help="Property key for classification tags"),
    redact_node_props: Optional[str] = typer.Option(None, help="Comma-separated node properties to redact"),
    redact_edge_props: Optional[str] = typer.Option(None, help="Comma-separated edge properties to redact"),
    redact_value: Optional[str] = typer.Option(
        None, help="Replacement value for redacted properties (default: remove)"
    ),
    policy_on_violation: str = typer.Option(
        "raise", help="Policy handling for denied writes: raise or skip"
    ),
    telemetry_log: Optional[Path] = typer.Option(None, help="Path to JSONL ingest telemetry log"),
    telemetry_summary: bool = typer.Option(False, help="Print telemetry summary after ingest"),
    schema_mismatch_budget: Optional[int] = typer.Option(None, help="Max allowed schema hash mismatches"),
    schema_missing_budget: Optional[int] = typer.Option(None, help="Max allowed missing schema hashes"),
    schema_unknown_budget: Optional[int] = typer.Option(None, help="Max allowed unknown schema names"),
    telemetry_brief: bool = typer.Option(False, help="Print brief schema drift summary after ingest"),
    telemetry_health: bool = typer.Option(False, help="Print schema health line after ingest"),
    telemetry_config: Optional[Path] = typer.Option(
        None,
        help="Path to JSON telemetry config (or set KGLIB_TELEMETRY_CONFIG)",
    ),
) -> None:
    from kglib.ingest.repo_ingest import RepoIngestConfig, RepoIngestor

    def _load_json_config(raw: str | None) -> dict | None:
        if not raw:
            return None
        try:
            cfg_path = Path(raw)
            if cfg_path.exists():
                return json.loads(cfg_path.read_text())
            return json.loads(raw)
        except Exception as exc:
            typer.echo(f"Invalid JSON config: {exc}")
            raise typer.Exit(1)

    store = store.lower()
    if store in {"neo4j", "memgraph"}:
        if not neo4j_uri:
            typer.echo("Bolt URI required for neo4j/memgraph")
            raise typer.Exit(1)
        if store == "neo4j":
            if not (neo4j_user and neo4j_password):
                typer.echo("Neo4j credentials required")
                raise typer.Exit(1)
            from kglib.store.neo4j_store import Neo4jGraphStore

            base_store = Neo4jGraphStore(neo4j_uri, neo4j_user, neo4j_password)
        else:
            from kglib.store.memgraph_store import MemgraphGraphStore

            base_store = MemgraphGraphStore(neo4j_uri, neo4j_user or "", neo4j_password or "")
    else:
        base_store = InMemoryGraphStore()

    try:
        policy_engine = _build_policy_engine(
            policy_config=policy_config,
            deny_node_types=deny_node_types,
            deny_edge_types=deny_edge_types,
            deny_classifications=deny_classifications,
            classification_key=classification_key,
            redact_node_props=redact_node_props,
            redact_edge_props=redact_edge_props,
            redact_value=redact_value,
        )
    except ValueError as exc:
        typer.echo(str(exc))
        raise typer.Exit(1) from exc

    if policy_engine is not None:
        from kglib.policy import PolicyEnforcedGraphStore

        try:
            graph_store = PolicyEnforcedGraphStore(
                base_store, policy_engine, on_violation=policy_on_violation, redact=False
            )
        except ValueError as exc:
            typer.echo(str(exc))
            raise typer.Exit(1) from exc
    else:
        graph_store = base_store

    default_config = RepoIngestConfig()
    doc_parser_cfg = _load_json_config(doc_parser_config)
    if (
        doc_allow_llm
        or doc_llm_redact is not None
        or doc_llm_data_boundary is not None
        or doc_llm_allow_external is not None
        or doc_parser_schema_hash is not None
    ):
        doc_parser_cfg = dict(doc_parser_cfg or {})
        if doc_allow_llm:
            doc_parser_cfg.setdefault("allow_llm", True)
        if doc_llm_redact is not None:
            doc_parser_cfg.setdefault("redact", doc_llm_redact)
        if doc_llm_data_boundary is not None:
            doc_parser_cfg.setdefault("data_boundary", doc_llm_data_boundary)
        if doc_llm_allow_external is not None:
            doc_parser_cfg.setdefault("allow_external", doc_llm_allow_external)
        if doc_parser_schema_hash is not None:
            doc_parser_cfg.setdefault("structured_schema_hash", doc_parser_schema_hash)
    if (doc_parser or "").strip().lower() == "model":
        allow_llm = False
        if doc_allow_llm:
            allow_llm = True
        if isinstance(doc_parser_cfg, dict) and doc_parser_cfg.get("allow_llm") is True:
            allow_llm = True
        if not allow_llm:
            typer.echo("Doc parser 'model' requires --doc-allow-llm or allow_llm in doc parser config")
            raise typer.Exit(1)
    config = RepoIngestConfig(
        include_python=include_python,
        include_typescript=include_typescript,
        include_markdown=include_markdown,
        exclude_dirs=_parse_fields(exclude_dirs) if exclude_dirs else default_config.exclude_dirs,
        include_hidden=include_hidden,
        max_file_bytes=max_file_bytes,
        link_docs=link_docs,
        doc_link_max_per_block=doc_link_max_per_block,
        resolve_cross_file_calls=resolve_cross_file_calls,
        doc_parser=doc_parser,
        doc_parser_config=doc_parser_cfg,
        doc_extensions=parse_extension_list(doc_ext) or default_config.doc_extensions,
        typescript_extensions=parse_extension_list(typescript_ext) or default_config.typescript_extensions,
        include_doc_chunks=include_doc_chunks,
    )
    if telemetry_config is None:
        telemetry_config = _telemetry_env()
    if telemetry_config is not None:
        cfg = _load_telemetry_config(telemetry_config)
        telemetry_log, telemetry_summary, telemetry_brief, telemetry_health, schema_mismatch_budget, schema_missing_budget, schema_unknown_budget = _merge_telemetry_config(
            cfg,
            telemetry_log,
            telemetry_summary,
            telemetry_brief,
            telemetry_health,
            schema_mismatch_budget,
            schema_missing_budget,
            schema_unknown_budget,
        )

    telemetry = None
    if telemetry_log is not None or telemetry_summary or telemetry_brief or telemetry_health or any(
        val is not None for val in (schema_mismatch_budget, schema_missing_budget, schema_unknown_budget)
    ):
        from kglib.observability import IngestTelemetry, StructuredEventLogger

        logger = StructuredEventLogger(telemetry_log) if telemetry_log else None
        telemetry = IngestTelemetry(logger=logger)

    if telemetry is not None:
        ingestor = RepoIngestor(repo, graph_store=graph_store, config=config, telemetry=telemetry)
    else:
        ingestor = RepoIngestor(repo, graph_store=graph_store, config=config)
    stats = ingestor.ingest()

    if store == "memory" and export is not None:
        data = base_store.dump()
        payload = {"repo_sha": _git_sha(repo), "graph": data}
        export.write_text(__import__("json").dumps(payload, indent=2))
        typer.echo(f"Exported repo graph to {export}")

    typer.echo(
        "Repo ingestion complete "
        f"({stats.python_files} py files, {stats.typescript_files} ts files, "
        f"{stats.markdown_files} md files, "
        f"{stats.nodes} nodes, {stats.edges} edges)"
    )
    if telemetry is not None and (telemetry_summary or telemetry_brief or telemetry_health):
        snapshot = telemetry.snapshot()
        if telemetry_summary:
            typer.echo(snapshot)
        if telemetry_brief:
            from kglib.observability.ingest import summarize_telemetry

            typer.echo(summarize_telemetry(snapshot))
        if telemetry_health:
            from kglib.observability.ingest import summarize_telemetry, format_schema_health

            typer.echo(format_schema_health(summarize_telemetry(snapshot)))
    if telemetry is not None:
        _enforce_schema_budgets(
            telemetry.snapshot(),
            schema_mismatch_budget,
            schema_missing_budget,
            schema_unknown_budget,
        )


@app.command()
def query(
    cypher: str = typer.Option(..., help="Cypher query"),
    store: str = typer.Option("neo4j", help="Store backend: neo4j or memgraph"),
    neo4j_uri: Optional[str] = typer.Option(None, help="Neo4j URI (bolt://localhost:7687)"),
    neo4j_user: Optional[str] = typer.Option(None, help="Neo4j user"),
    neo4j_password: Optional[str] = typer.Option(None, help="Neo4j password"),
) -> None:
    store = store.lower()
    if not neo4j_uri:
        typer.echo("Bolt URI required for neo4j/memgraph")
        raise typer.Exit(1)
    if store == "neo4j":
        if not (neo4j_user and neo4j_password):
            typer.echo("Neo4j credentials required")
            raise typer.Exit(1)
        from kglib.store.neo4j_store import Neo4jGraphStore

        graph_store = Neo4jGraphStore(neo4j_uri, neo4j_user, neo4j_password)
    elif store == "memgraph":
        from kglib.store.memgraph_store import MemgraphGraphStore

        graph_store = MemgraphGraphStore(neo4j_uri, neo4j_user or "", neo4j_password or "")
    else:
        typer.echo("Unsupported store: use neo4j or memgraph")
        raise typer.Exit(1)

    records = graph_store.query(cypher)
    for record in records:
        typer.echo(record)


@app.command()
def retrieve(
    query: str = typer.Option(..., help="Query text"),
    graph_json: Optional[Path] = typer.Option(None, help="Path to memory graph JSON export"),
    k: int = typer.Option(5, help="Number of results"),
    lexical: bool = typer.Option(False, help="Use BM25 lexical retrieval over node properties"),
    ensemble: bool = typer.Option(False, help="Use ensemble retrieval (BM25 + graph)"),
    routing: bool = typer.Option(False, help="Route queries between lexical/graph/hybrid retrieval"),
    hybrid: bool = typer.Option(False, help="Use hybrid vector + lexical retrieval"),
    depth: int = typer.Option(1, help="Graph expansion depth"),
    rerank: bool = typer.Option(False, help="Rerank results using embeddings"),
    embedder: str = typer.Option(
        "sentence-transformers",
        help="Embedding provider: sentence-transformers, lmstudio, ollama",
    ),
    embed_model: Optional[str] = typer.Option(None, help="Embedding model name"),
    base_url: str = typer.Option("http://localhost:1234/v1", help="Embedding base URL"),
    embed_data_boundary: Optional[str] = typer.Option(
        None,
        help="Embedding data boundary: local or external",
    ),
    embed_allow_external: Optional[bool] = typer.Option(
        None,
        "--embed-allow-external/--no-embed-allow-external",
        help="Allow non-local embedding endpoints",
    ),
    vector_weight: float = typer.Option(0.7, help="Hybrid vector weight"),
    lexical_weight: float = typer.Option(0.3, help="Hybrid lexical weight"),
    emb_cache: Optional[Path] = typer.Option(None, help="Path to embedding cache file (npz)"),
    save_emb_cache: bool = typer.Option(False, help="Save embeddings to cache after building"),
    embed_fields: Optional[str] = typer.Option(
        None,
        help="Comma-separated list of node properties to embed (default: name,title,description,doc,text,snippet,qualname,path,signature)",
    ),
    max_nodes: Optional[int] = typer.Option(None, help="Max nodes in returned subgraph"),
    max_edges: Optional[int] = typer.Option(None, help="Max edges in returned subgraph"),
    edge_priority: Optional[str] = typer.Option(
        None,
        help="Comma-separated edge types to prioritize (default: DEFINES,CALLS,TESTED_BY,EXAMPLE_OF,DOCUMENTS,IMPORTS)",
    ),
    verbose: bool = typer.Option(False, help="Include full metadata (scores, ranks, rerank) in output"),
    pretty: bool = typer.Option(False, help="Pretty-print JSON output"),
    edge_policy: str = typer.Option("both_in", help="Edge filter policy: both_in, either_in, none"),
    strict_graph_load: bool = typer.Option(False, help="Fail if graph JSON contains invalid or dangling records"),
    drop_dangling_edges: bool = typer.Option(
        False, help="Drop edges that reference missing nodes when loading graph JSON"
    ),
    policy_config: Optional[Path] = typer.Option(
        None, help="Path to JSON policy config for filtering/redaction"
    ),
    deny_node_types: Optional[str] = typer.Option(None, help="Comma-separated node types to deny"),
    deny_edge_types: Optional[str] = typer.Option(None, help="Comma-separated edge types to deny"),
    deny_classifications: Optional[str] = typer.Option(None, help="Comma-separated classifications to deny"),
    classification_key: str = typer.Option("classification", help="Property key for classification tags"),
    redact_node_props: Optional[str] = typer.Option(None, help="Comma-separated node properties to redact"),
    redact_edge_props: Optional[str] = typer.Option(None, help="Comma-separated edge properties to redact"),
    redact_value: Optional[str] = typer.Option(
        None, help="Replacement value for redacted properties (default: remove)"
    ),
    policy_redact: bool = typer.Option(True, help="Apply redaction to allowed nodes/edges"),
) -> None:
    if graph_json is None or not graph_json.exists():
        typer.echo("graph_json is required for memory retrieval")
        raise typer.Exit(1)
    if sum(bool(flag) for flag in (lexical, ensemble, routing, hybrid)) > 1:
        typer.echo("Choose only one of --lexical, --ensemble, --routing, or --hybrid")
        raise typer.Exit(1)
    from kglib.retrieval.simple_retriever import SimpleGraphRetriever

    store = InMemoryGraphStore()
    data = __import__("json").loads(graph_json.read_text())
    repo_sha = None
    graph_data = data
    if isinstance(data, dict) and "graph" in data:
        graph_data = data.get("graph") or {}
        repo_sha = data.get("repo_sha")
    try:
        load_stats = store.load(
            graph_data,
            strict=strict_graph_load,
            drop_dangling_edges=drop_dangling_edges,
        )
    except ValueError as exc:
        typer.echo(str(exc))
        raise typer.Exit(1) from exc
    simple = SimpleGraphRetriever(store, depth=depth)
    retriever = simple
    nodes = None
    node_by_id = None
    bm25_index = None
    bm25 = None
    hybrid_retriever = None
    embedder_obj = None
    embed_policy = None
    if embed_data_boundary is not None or embed_allow_external is not None:
        from kglib.llm.policy import resolve_endpoint_policy

        embed_policy = resolve_endpoint_policy(
            None,
            data_boundary=embed_data_boundary,
            allow_external=embed_allow_external,
        )

    if lexical or ensemble or routing or hybrid:
        from kglib.retrieval.lexical import BM25Index, BM25Retriever

        nodes = store.iter_nodes()
        node_by_id = {node.id: node for node in nodes}
        bm25_index = BM25Index(nodes)
        bm25 = BM25Retriever(store, bm25_index, depth=depth)

    if hybrid or rerank or routing or ensemble:
        try:
            embedder_obj = _build_embedder(
                embedder,
                embed_model,
                base_url,
                endpoint_policy=embed_policy,
            )
        except Exception as exc:
            if hybrid or rerank:
                typer.echo(str(exc))
                raise typer.Exit(1)
            typer.echo(f"Embedding unavailable ({exc}); continuing without embeddings.")
            embedder_obj = None

    if embedder_obj is not None and (hybrid or routing or ensemble):
        from kglib.retrieval.hybrid_retriever import HybridRetriever
        from kglib.vector import InMemoryVectorStore
        from kglib.vector.cache import EmbeddingCache

        if nodes is None:
            nodes = store.iter_nodes()
            node_by_id = {node.id: node for node in nodes}

        cache_vectors = None
        graph_hash = None
        cache = None
        fields = _parse_fields(embed_fields)
        fields_hash = _hash_fields(fields) if fields else None
        cache_meta_dict = None
        if emb_cache is not None:
            cache = EmbeddingCache(emb_cache)
            graph_hash = _hash_file(graph_json)
            loaded = cache.load()
            if loaded:
                ids, vecs, meta = loaded
                if meta.repo_sha and repo_sha and meta.repo_sha != repo_sha:
                    loaded = None
                if meta.source_hash and graph_hash and meta.source_hash != graph_hash:
                    loaded = None
                if loaded and meta.fields_hash and fields_hash and meta.fields_hash != fields_hash:
                    loaded = None
                if loaded and vecs.shape[0] != len(ids):
                    loaded = None
                if loaded and node_by_id is not None and set(ids) != set(node_by_id.keys()):
                    loaded = None
            if loaded:
                cache_vectors = (ids, vecs)
                cache_meta_dict = meta.__dict__

        vstore = InMemoryVectorStore(metric="cosine", normalize=True)
        if cache_vectors is not None and node_by_id is not None:
            ids, vecs = cache_vectors
            for node_id, vector in zip(ids, vecs):
                node = node_by_id.get(node_id)
                payload = {"node_id": node_id}
                if node is not None:
                    payload["type"] = node.type
                    if node.provenance and node.provenance.source_id:
                        payload["source_id"] = node.provenance.source_id
                vstore.upsert(node_id, vector.tolist(), payload)
        else:
            ids = [node.id for node in nodes]
            vectors = embedder_obj.embed([_node_text(node, fields) for node in nodes])
            for node, vector in zip(nodes, vectors):
                payload = {"node_id": node.id, "type": node.type}
                if node.provenance and node.provenance.source_id:
                    payload["source_id"] = node.provenance.source_id
                vstore.upsert(node.id, vector, payload)
            if emb_cache is not None and save_emb_cache:
                try:
                    import numpy as np
                except Exception:
                    typer.echo("numpy is required to save embedding cache; skipping.")
                else:
                    embedder_name, model_name = _embedder_meta(embedder_obj)
                    cache = cache or EmbeddingCache(emb_cache)
                    graph_hash = graph_hash or _hash_file(graph_json)
                    cache.save(
                        ids,
                        np.array(vectors, dtype=np.float32),
                        embedder=embedder_name,
                        model=model_name,
                        repo_sha=repo_sha,
                        source_hash=graph_hash,
                        fields_hash=fields_hash,
                    )
                    cache_meta_dict = cache.load()[2].__dict__ if cache.load() else None

        hybrid_retriever = HybridRetriever(
            store,
            vstore,
            embedder_obj,
            lexical_index=bm25_index,
            vector_weight=vector_weight,
            lexical_weight=lexical_weight,
            depth=depth,
        )

    if routing:
        from kglib.retrieval.ensemble import EnsembleRetriever
        from kglib.retrieval.routing import RoutingRetriever, SimpleQueryClassifier

        sources = [("lexical", bm25), ("graph", simple)]
        if hybrid_retriever is not None:
            sources.append(("hybrid", hybrid_retriever))
        ensemble_retriever = EnsembleRetriever(
            sources,
            per_retriever_k=max(k, 10),
            edge_policy=edge_policy,
        )
        routes = {"lexical": bm25, "graph": simple, "hybrid": hybrid_retriever or ensemble_retriever}
        retriever = RoutingRetriever(
            routes=routes,
            classifier=SimpleQueryClassifier(),
            default_strategy="hybrid",
            fallback=ensemble_retriever,
        )
    elif ensemble:
        from kglib.retrieval.ensemble import EnsembleRetriever

        sources = [("lexical", bm25), ("graph", simple)]
        if hybrid_retriever is not None:
            sources.append(("hybrid", hybrid_retriever))
        retriever = EnsembleRetriever(
            sources,
            per_retriever_k=max(k, 10),
            edge_policy=edge_policy,
        )
    elif hybrid:
        if hybrid_retriever is None:
            typer.echo("Hybrid retrieval requires embeddings; install an embedder and try again.")
            raise typer.Exit(1)
        retriever = hybrid_retriever
    elif lexical:
        retriever = bm25

    if rerank:
        if embedder_obj is None:
            typer.echo("Rerank requires embeddings; install an embedder and try again.")
            raise typer.Exit(1)
        from kglib.retrieval.rerank import RerankingRetriever

        retriever = RerankingRetriever(
            retriever,
            embedder_obj,
            max_candidates=max(k * 4, 40),
            edge_policy=edge_policy,
        )

    if max_nodes or max_edges or edge_priority:
        from kglib.retrieval.subgraph import BudgetedRetriever, SubgraphBudget, DEFAULT_EDGE_PRIORITY

        priority = _parse_fields(edge_priority)
        budget = SubgraphBudget(
            max_nodes=max_nodes,
            max_edges=max_edges,
            edge_priority=priority or DEFAULT_EDGE_PRIORITY,
        )
        retriever = BudgetedRetriever(retriever, budget)

    try:
        policy_engine = _build_policy_engine(
            policy_config=policy_config,
            deny_node_types=deny_node_types,
            deny_edge_types=deny_edge_types,
            deny_classifications=deny_classifications,
            classification_key=classification_key,
            redact_node_props=redact_node_props,
            redact_edge_props=redact_edge_props,
            redact_value=redact_value,
        )
    except ValueError as exc:
        typer.echo(str(exc))
        raise typer.Exit(1) from exc
    if policy_engine is not None:
        from kglib.policy import PolicyEnforcedRetriever

        retriever = PolicyEnforcedRetriever(retriever, policy_engine, redact=policy_redact)
    result = retriever.retrieve(query, k=k)
    metadata = result.metadata
    if metadata and not verbose:
        metadata = _prune_metadata(metadata)
    payload = {
        "nodes": [n.model_dump() for n in result.nodes],
        "edges": [e.model_dump() for e in result.edges],
        "metadata": metadata,
    }
    if load_stats:
        payload["graph_load"] = load_stats
    if cache_meta_dict is not None:
        payload["embedding_cache"] = cache_meta_dict
    if pretty:
        import json

        typer.echo(json.dumps(payload, indent=2))
    else:
        typer.echo(payload)


@app.command()
def symbols(
    graph_json: Path = typer.Option(..., exists=True, help="Path to memory graph JSON export"),
    action: str = typer.Option(
        "search",
        help="Action: search, definition, callers, tests, examples, docs, usage",
    ),
    query: Optional[str] = typer.Option(None, help="Search query (for action=search)"),
    symbol: Optional[str] = typer.Option(None, help="Symbol name or id (for non-search actions)"),
    k: int = typer.Option(10, help="Number of results"),
    types: Optional[str] = typer.Option(None, help="Comma-separated node types to include"),
    strict_graph_load: bool = typer.Option(False, help="Fail if graph JSON contains invalid or dangling records"),
    drop_dangling_edges: bool = typer.Option(
        False, help="Drop edges that reference missing nodes when loading graph JSON"
    ),
    show_load: bool = typer.Option(False, help="Include graph load stats in output"),
    pretty: bool = typer.Option(False, help="Pretty-print JSON output"),
) -> None:
    import json

    allowed_actions = {
        "search",
        "definition",
        "callers",
        "tests",
        "examples",
        "docs",
        "usage",
    }
    action = action.strip().lower()
    if action not in allowed_actions:
        typer.echo(f"Unknown action: {action}")
        raise typer.Exit(1)

    data = json.loads(graph_json.read_text())
    graph_data = data.get("graph") if isinstance(data, dict) and "graph" in data else data
    from kglib.repo import RepoGraph

    try:
        repo_graph, load_stats = RepoGraph.from_graph_json(
            graph_data,
            strict=strict_graph_load,
            drop_dangling_edges=drop_dangling_edges,
        )
    except ValueError as exc:
        typer.echo(str(exc))
        raise typer.Exit(1) from exc

    types_filter = list(_parse_fields(types)) if types else None

    def node_payload(node) -> dict:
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

    payload: dict = {"action": action}

    if action == "search":
        if not query:
            typer.echo("query is required for action=search")
            raise typer.Exit(1)
        hits = repo_graph.search_symbols(query, k=k, types=types_filter)
        payload.update({"query": query, "hits": [node_payload(node) for node in hits]})
    else:
        if not symbol:
            typer.echo("symbol is required for non-search actions")
            raise typer.Exit(1)
        node = repo_graph.resolve_symbol(symbol, types=types_filter)
        if node is None:
            payload.update({"found": False, "symbol": None})
        else:
            payload.update({"found": True, "symbol": node_payload(node)})
            if action == "definition":
                modules = repo_graph.get_defining_modules(node, k=k)
                payload["defined_in"] = [node_payload(n) for n in modules]
            elif action == "callers":
                callers = repo_graph.get_callers(node, k=k)
                payload["items"] = [node_payload(n) for n in callers]
            elif action == "tests":
                tests = repo_graph.get_tests(node, k=k)
                payload["items"] = [node_payload(n) for n in tests]
            elif action == "examples":
                examples = repo_graph.get_examples(node, k=k)
                payload["items"] = [node_payload(n) for n in examples]
            elif action == "docs":
                docs = repo_graph.get_docs(node, k=k)
                payload["items"] = [node_payload(n) for n in docs]
            elif action == "usage":
                callers = repo_graph.get_callers(node, k=k)
                tests = repo_graph.get_tests(node, k=k)
                examples = repo_graph.get_examples(node, k=k)
                docs = repo_graph.get_docs(node, k=k)
                payload["callers"] = [node_payload(n) for n in callers]
                payload["tests"] = [node_payload(n) for n in tests]
                payload["examples"] = [node_payload(n) for n in examples]
                payload["docs"] = [node_payload(n) for n in docs]

    if show_load:
        payload["graph_load"] = load_stats

    if pretty:
        typer.echo(json.dumps(payload, indent=2))
    else:
        typer.echo(payload)


@app.command()
def slice(
    repo: Path = typer.Option(Path.cwd(), exists=True, help="Repository root"),
    path: str = typer.Option(..., help="Relative file path within repo"),
    span: Optional[str] = typer.Option(None, help="Line span (e.g., 10-20)"),
    start_line: Optional[int] = typer.Option(None, help="Start line (1-based)"),
    end_line: Optional[int] = typer.Option(None, help="End line (1-based)"),
    max_lines: int = typer.Option(200, help="Maximum lines to return"),
    max_bytes: int = typer.Option(20000, help="Maximum bytes to return"),
    allow_ext: Optional[str] = typer.Option(None, help="Comma-separated allowed file extensions"),
    pretty: bool = typer.Option(False, help="Pretty-print JSON output"),
) -> None:
    import json

    if span and (start_line or end_line):
        typer.echo("Use either --span or --start-line/--end-line (not both)")
        raise typer.Exit(1)

    from kglib.resources import FileSliceRequest, parse_line_span, read_file_slice

    if span:
        start_line, end_line = parse_line_span(span)

    allow_exts = _normalize_exts(_parse_fields(allow_ext)) if allow_ext else None

    req = FileSliceRequest(
        repo_root=repo,
        rel_path=path,
        start_line=start_line,
        end_line=end_line,
        max_lines=max_lines,
        max_bytes=max_bytes,
        allow_extensions=allow_exts,
    )
    try:
        result = read_file_slice(req)
    except Exception as exc:
        typer.echo(str(exc))
        raise typer.Exit(1) from exc

    payload = result.to_dict()
    if pretty:
        typer.echo(json.dumps(payload, indent=2))
    else:
        typer.echo(payload)


@app.command()
def resource(
    uri: str = typer.Option(..., help="Resource URI (e.g., repo:///src/kglib/core/models.py#L1-L120)"),
    repo: Path = typer.Option(Path.cwd(), exists=True, help="Repository root"),
    max_lines: int = typer.Option(200, help="Maximum lines to return"),
    max_bytes: int = typer.Option(20000, help="Maximum bytes to return"),
    max_entries: int = typer.Option(500, help="Maximum snapshot entries to return"),
    allow_ext: Optional[str] = typer.Option(None, help="Comma-separated allowed file extensions"),
    allow_paths: Optional[str] = typer.Option(None, help="Comma-separated allowed path patterns"),
    deny_paths: Optional[str] = typer.Option(None, help="Comma-separated denied path patterns"),
    pretty: bool = typer.Option(False, help="Pretty-print JSON output"),
) -> None:
    import json

    from kglib.resources import (
        RepoResourceConfig,
        parse_snapshot_uri,
        read_repo_resource,
        read_repo_snapshot,
    )

    config = RepoResourceConfig(
        max_lines=max_lines,
        max_bytes=max_bytes,
        max_entries=max_entries,
        allow_extensions=_normalize_exts(_parse_fields(allow_ext)) if allow_ext else None,
        allow_paths=_parse_fields(allow_paths) if allow_paths else None,
        deny_paths=_parse_fields(deny_paths) if deny_paths else None,
    )
    try:
        try:
            parse_snapshot_uri(uri)
            resource_obj = read_repo_snapshot(uri, repo_root=repo, config=config)
        except ValueError:
            resource_obj = read_repo_resource(uri, repo_root=repo, config=config)
    except Exception as exc:
        typer.echo(str(exc))
        raise typer.Exit(1) from exc

    payload = resource_obj.to_dict()
    if pretty:
        typer.echo(json.dumps(payload, indent=2))
    else:
        typer.echo(payload)


@app.command("mcp-schemas")
def mcp_schemas(pretty: bool = typer.Option(False, help="Pretty-print JSON output")) -> None:
    import json

    from kglib.mcp.schemas import tool_schemas

    payload = tool_schemas()
    if pretty:
        typer.echo(json.dumps(payload, indent=2))
    else:
        typer.echo(payload)


@app.command("llm-schemas")
def llm_schemas(pretty: bool = typer.Option(False, help="Pretty-print JSON output")) -> None:
    """Print JSON schemas for structured LLM outputs."""
    import json

    from kglib.ingest.extractors import llm_extractor as _llm_extractor  # noqa: F401
    from kglib.ingest.parsers import model_parser as _model_parser  # noqa: F401
    from kglib.llm.structured import registered_specs

    payload = {
        "schema_version": 1,
        "schemas": {
            name: {"schema": spec.json_schema(), "hash": spec.schema_hash()}
            for name, spec in registered_specs().items()
        },
    }
    if pretty:
        typer.echo(json.dumps(payload, indent=2))
    else:
        typer.echo(payload)


@app.command("llm-pin")
def llm_pin(
    config: Path = typer.Option(..., help="Path to JSON config file"),
    spec: str = typer.Option("chunking_v1", help="Structured output spec name"),
    key: str = typer.Option("structured_schema_hash", help="Config key to update"),
    dry_run: bool = typer.Option(False, help="Print updated config without writing"),
    pretty: bool = typer.Option(True, help="Pretty-print JSON output"),
) -> None:
    """Update a JSON config file with the current schema hash for a spec."""
    import json

    from kglib.ingest.extractors import llm_extractor as _llm_extractor  # noqa: F401
    from kglib.ingest.parsers import model_parser as _model_parser  # noqa: F401
    from kglib.llm.structured import registered_specs

    specs = registered_specs()
    if spec not in specs:
        typer.echo(f"Unknown spec: {spec}")
        raise typer.Exit(1)
    if config.exists():
        try:
            payload = json.loads(config.read_text())
        except Exception as exc:
            typer.echo(f"Invalid JSON in {config}: {exc}")
            raise typer.Exit(1)
    else:
        payload = {}
    payload[key] = specs[spec].schema_hash()

    if dry_run:
        typer.echo(json.dumps(payload, indent=2 if pretty else None))
        return
    config.write_text(json.dumps(payload, indent=2 if pretty else None))
    typer.echo(f"Updated {config} with {key} for {spec}")


@app.command("llm-probe")
def llm_probe(
    provider: str = typer.Option("openai-compat", help="LLM provider (openai-compat, ollama)"),
    model: str = typer.Option("mistralai/ministral-3-14b-reasoning", help="Model identifier"),
    base_url: str = typer.Option("http://localhost:1234/v1", help="Base URL for provider"),
    api_key: str = typer.Option("local", help="API key for OpenAI-compatible providers"),
    pretty: bool = typer.Option(False, help="Pretty-print JSON output"),
) -> None:
    """Probe a provider for JSON schema structured output support."""
    import json
    from pydantic import BaseModel, Field

    from kglib.llm.clients import OllamaClient, OpenAICompatClient
    from kglib.llm.structured import StructuredOutputSpec, StructuredRunner, StructuredRunnerConfig

    class _ProbeOutput(BaseModel):
        ok: bool = Field(..., description="Probe status")
        message: str = Field(..., min_length=1)

    spec = StructuredOutputSpec(_ProbeOutput, name="llm_probe_v1")
    system = spec.system_prompt("Return a probe response.")
    user = "Confirm structured JSON schema support."

    if provider == "ollama":
        client = OllamaClient(model=model, base_url=base_url)
    elif provider == "openai-compat":
        client = OpenAICompatClient(model=model, base_url=base_url, api_key=api_key)
    else:
        typer.echo(f"Unsupported provider: {provider}")
        raise typer.Exit(1)

    runner = StructuredRunner(config=StructuredRunnerConfig(max_attempts=2))
    payload: dict[str, object] = {
        "provider": provider,
        "model": model,
        "base_url": base_url,
        "schema_hash": spec.schema_hash(),
    }
    try:
        output = runner.run(spec=spec, client=client, system=system, user=user)
        payload["ok"] = True
        payload["response"] = output.model_dump()
    except Exception as exc:
        payload["ok"] = False
        payload["error"] = type(exc).__name__
        payload["message"] = str(exc)

    if pretty:
        typer.echo(json.dumps(payload, indent=2))
    else:
        typer.echo(payload)


@app.command("graph-stats")
def graph_stats(
    graph_json: Path = typer.Option(..., exists=True, help="Path to memory graph JSON export"),
    strict_graph_load: bool = typer.Option(False, help="Fail if graph JSON contains invalid or dangling records"),
    drop_dangling_edges: bool = typer.Option(
        False, help="Drop edges that reference missing nodes when loading graph JSON"
    ),
    show_load: bool = typer.Option(False, help="Include graph load stats in output"),
    pretty: bool = typer.Option(False, help="Pretty-print JSON output"),
) -> None:
    import json

    data = json.loads(graph_json.read_text())
    graph_data = data.get("graph") if isinstance(data, dict) and "graph" in data else data
    from kglib.repo import RepoGraph

    try:
        repo_graph, load_stats = RepoGraph.from_graph_json(
            graph_data,
            strict=strict_graph_load,
            drop_dangling_edges=drop_dangling_edges,
        )
    except ValueError as exc:
        typer.echo(str(exc))
        raise typer.Exit(1) from exc

    payload = repo_graph.stats()
    if show_load:
        payload["graph_load"] = load_stats
    if pretty:
        typer.echo(json.dumps(payload, indent=2))
    else:
        typer.echo(payload)


@app.command("graph-summary")
def graph_summary(
    graph_json: Path = typer.Option(..., exists=True, help="Path to memory graph JSON export"),
    top_n: int = typer.Option(5, help="Top-N node/edge types to include"),
    strict_graph_load: bool = typer.Option(False, help="Fail if graph JSON contains invalid or dangling records"),
    drop_dangling_edges: bool = typer.Option(
        False, help="Drop edges that reference missing nodes when loading graph JSON"
    ),
    show_load: bool = typer.Option(False, help="Include graph load stats in output"),
    pretty: bool = typer.Option(False, help="Pretty-print JSON output"),
) -> None:
    import json

    data = json.loads(graph_json.read_text())
    graph_data = data.get("graph") if isinstance(data, dict) and "graph" in data else data
    from kglib.repo import RepoGraph

    try:
        repo_graph, load_stats = RepoGraph.from_graph_json(
            graph_data,
            strict=strict_graph_load,
            drop_dangling_edges=drop_dangling_edges,
        )
    except ValueError as exc:
        typer.echo(str(exc))
        raise typer.Exit(1) from exc

    payload = repo_graph.summary(top_n=top_n)
    if show_load:
        payload["graph_load"] = load_stats
    if pretty:
        typer.echo(json.dumps(payload, indent=2))
    else:
        typer.echo(payload)


@app.command("materialize-repo-graph-outline")
def materialize_repo_graph_outline(
    graph_json: Path = typer.Option(..., exists=True, help="Path to repo graph JSON export"),
    repo_root: Path = typer.Option(Path.cwd(), exists=True, help="Repository root (write outline here)"),
    output_filename: str = typer.Option(
        "repo_graph_outline.json", help="Filename for the outline JSON output"
    ),
    max_bytes: int = typer.Option(120_000, help="Max output size in bytes (budget)"),
    max_groups: int = typer.Option(40, help="Max number of groups to include"),
    max_files_per_group: int = typer.Option(20, help="Max files per group"),
    max_symbols_per_file: int = typer.Option(20, help="Max symbols per file"),
    max_group_imports: int = typer.Option(12, help="Max import group links per group"),
    max_group_calls: int = typer.Option(12, help="Max call group links per group"),
    max_entry_points: int = typer.Option(12, help="Max entry points to include"),
    pretty: bool = typer.Option(False, help="Pretty-print JSON output"),
) -> None:
    from kglib.repo.outline import OutlineConfig, materialize_repo_outline

    cfg = OutlineConfig(
        output_filename=output_filename,
        max_bytes=max_bytes,
        max_groups=max_groups,
        max_files_per_group=max_files_per_group,
        max_symbols_per_file=max_symbols_per_file,
        max_group_imports=max_group_imports,
        max_group_calls=max_group_calls,
        max_entry_points=max_entry_points,
        pretty=pretty,
    )
    out_path = materialize_repo_outline(
        graph_json_path=graph_json,
        repo_root=repo_root,
        config=cfg,
    )
    typer.echo(f"Wrote repo graph outline to {out_path}")


@app.command("materialize-repo-graph-minimap")
def materialize_repo_graph_minimap(
    repo_root: Path = typer.Option(Path.cwd(), exists=True, help="Repository root (write minimap here)"),
    graph_json: Optional[Path] = typer.Option(
        None,
        help=(
            "Optional path to repo graph JSON export. "
            "If omitted, kglib will ingest the repo in-memory to build the minimap."
        ),
    ),
    output_filename: str = typer.Option(
        "repo_graph_minimap.json",
        help="Filename for the minimap JSON output",
    ),
    max_bytes: int = typer.Option(200_000, help="Max output size in bytes (budget)"),
    pretty: bool = typer.Option(False, help="Pretty-print JSON output"),
    include_python: bool = typer.Option(True, help="Include Python files during in-memory ingest"),
    include_typescript: bool = typer.Option(True, help="Include TypeScript files during in-memory ingest"),
    typescript_ext: Optional[str] = typer.Option(
        None,
        help="Comma-separated TypeScript extensions (e.g. .ts,.tsx,.d.ts,.mts,.cts)",
    ),
    include_hidden: bool = typer.Option(False, help="Include hidden files and directories during ingest"),
    exclude_dirs: Optional[str] = typer.Option(
        None, help="Comma-separated directories to exclude (overrides defaults)"
    ),
    max_file_bytes: Optional[int] = typer.Option(None, help="Skip files larger than this size (bytes)"),
    resolve_cross_file_calls: bool = typer.Option(
        True,
        "--resolve-cross-file-calls/--no-resolve-cross-file-calls",
        help="Resolve call edges across files using imports",
    ),
) -> None:
    from kglib.ingest.repo_ingest import RepoIngestConfig
    from kglib.repo.minimap import MinimapConfig, materialize_repo_minimap

    if graph_json is not None and not graph_json.exists():
        typer.echo(f"Graph JSON does not exist: {graph_json}")
        raise typer.Exit(1)

    default_ingest = RepoIngestConfig()
    ingest_cfg = RepoIngestConfig(
        include_python=include_python,
        include_typescript=include_typescript,
        include_markdown=False,
        link_docs=False,
        include_doc_chunks=False,
        include_hidden=include_hidden,
        exclude_dirs=_parse_fields(exclude_dirs) if exclude_dirs else default_ingest.exclude_dirs,
        max_file_bytes=max_file_bytes,
        resolve_cross_file_calls=resolve_cross_file_calls,
        typescript_extensions=parse_extension_list(typescript_ext) or default_ingest.typescript_extensions,
    )
    cfg = MinimapConfig(output_filename=output_filename, max_bytes=max_bytes, pretty=pretty)
    out_path = materialize_repo_minimap(
        repo_root=repo_root,
        graph_json_path=graph_json,
        config=cfg,
        ingest_config=ingest_cfg,
    )
    typer.echo(f"Wrote repo graph minimap to {out_path}")


@app.command("materialize-repo-graph-subgraphs")
def materialize_repo_graph_subgraphs(
    graph_json: Path = typer.Option(..., exists=True, help="Path to repo graph JSON export"),
    repo_root: Path = typer.Option(Path.cwd(), exists=True, help="Repository root (write scope files here)"),
    scopes: Optional[str] = typer.Option(
        None,
        help=(
            "Comma-separated scope roots (directories) to write into. "
            "Default: auto-discover python packages (__init__.py) and JS/TS packages (package.json)."
        ),
    ),
    output_filename: str = typer.Option(
        "repo_graph_subgraph_and_reverse_deps.json",
        help="Filename to write in each scope root directory",
    ),
    top_n: int = typer.Option(25, help="Top-N reverse/forward dep entries to keep per scope"),
    pretty: bool = typer.Option(True, help="Pretty-print JSON output"),
    watch: bool = typer.Option(
        False,
        "--watch/--no-watch",
        help="Watch repo_graph.json for updates and refresh only changed scope files",
    ),
    poll_interval_s: float = typer.Option(0.5, help="Polling interval for --watch"),
) -> None:
    from kglib.repo.subgraph_files import MaterializeConfig, materialize_subgraph_files

    scopes_list = list(_parse_fields(scopes)) if scopes else None
    cfg = MaterializeConfig(output_filename=output_filename, top_n=top_n, pretty=pretty)
    try:
        paths = materialize_subgraph_files(
            repo_root=repo_root,
            graph_json_path=graph_json,
            scopes=scopes_list,
            config=cfg,
            watch=watch,
            poll_interval_s=poll_interval_s,
        )
    except ValueError as exc:
        typer.echo(str(exc))
        raise typer.Exit(1) from exc
    if not watch:
        typer.echo(f"Wrote {len(paths)} subgraph files ({output_filename})")


@app.command("mcp-serve")
def mcp_serve(
    config: Optional[Path] = typer.Option(None, help="Path to MCP server JSON config"),
    repo_root: Optional[Path] = typer.Option(None, help="Repository root"),
    graph_json: Optional[Path] = typer.Option(None, help="Path to graph JSON export"),
    build_graph: Optional[bool] = typer.Option(
        None, "--build-graph/--no-build-graph", help="Build graph from repo if no graph JSON"
    ),
    strict_graph_load: Optional[bool] = typer.Option(
        None, "--strict-graph-load/--no-strict-graph-load", help="Fail on invalid/dangling graph records"
    ),
    drop_dangling_edges: Optional[bool] = typer.Option(
        None, "--drop-dangling-edges/--keep-dangling-edges", help="Drop dangling edges on load"
    ),
    retrieval_depth: Optional[int] = typer.Option(None, help="Graph expansion depth for retrievers"),
    policy_config: Optional[Path] = typer.Option(None, help="Path to JSON policy config"),
    policy_redact: Optional[bool] = typer.Option(
        None, "--policy-redact/--no-policy-redact", help="Redact properties on policy-allowed items"
    ),
    transport: Optional[str] = typer.Option(None, help="Transport: stdio, http, sse"),
    host: Optional[str] = typer.Option(None, help="HTTP/SSE host to bind"),
    port: Optional[int] = typer.Option(None, help="HTTP/SSE port to bind"),
    path: Optional[str] = typer.Option(None, help="HTTP/SSE path (default: /mcp/)"),
    stateless_http: Optional[bool] = typer.Option(
        None, "--stateless-http/--stateful-http", help="Enable stateless HTTP sessions"
    ),
    log_level: Optional[str] = typer.Option(None, help="FastMCP log level override"),
    resource_max_lines: Optional[int] = typer.Option(None, help="Max lines per resource slice"),
    resource_max_bytes: Optional[int] = typer.Option(None, help="Max bytes per resource slice"),
    resource_max_entries: Optional[int] = typer.Option(None, help="Max entries per repo snapshot"),
    allow_ext: Optional[str] = typer.Option(None, help="Comma-separated allowed file extensions"),
    allow_paths: Optional[str] = typer.Option(None, help="Comma-separated allowed path patterns"),
    deny_paths: Optional[str] = typer.Option(None, help="Comma-separated denied path patterns"),
    audit_log_path: Optional[Path] = typer.Option(None, help="Path to JSONL audit log"),
    dump_config: bool = typer.Option(False, help="Print resolved config and exit"),
    validate_config: bool = typer.Option(False, help="Validate config and exit"),
    dry_run: bool = typer.Option(False, help="Load graph and print stats without starting server"),
) -> None:
    import json
    import os

    from kglib.mcp import (
        MCPConfigError,
        build_context,
        build_mcp_config,
        build_server,
        config_to_dict,
    )

    overrides = {
        "repo_root": str(repo_root) if repo_root is not None else None,
        "graph_json": str(graph_json) if graph_json is not None else None,
        "build_graph": build_graph,
        "strict_graph_load": strict_graph_load,
        "drop_dangling_edges": drop_dangling_edges,
        "retrieval_depth": retrieval_depth,
        "policy_config": str(policy_config) if policy_config is not None else None,
        "policy_redact": policy_redact,
        "transport": transport,
        "host": host,
        "port": port,
        "path": path,
        "stateless_http": stateless_http,
        "log_level": log_level,
        "resource_max_lines": resource_max_lines,
        "resource_max_bytes": resource_max_bytes,
        "resource_max_entries": resource_max_entries,
        "resource_allow_extensions": _parse_fields(allow_ext) if allow_ext else None,
        "resource_allow_paths": _parse_fields(allow_paths) if allow_paths else None,
        "resource_deny_paths": _parse_fields(deny_paths) if deny_paths else None,
        "audit_log_path": str(audit_log_path) if audit_log_path is not None else None,
    }
    config_path = config
    if config_path is None:
        env_path = os.getenv("KGLIB_MCP_CONFIG")
        if env_path:
            config_path = Path(env_path)
    try:
        config_obj = build_mcp_config(config_path, overrides)
    except MCPConfigError as exc:
        typer.echo(str(exc))
        raise typer.Exit(1) from exc
    if dump_config:
        typer.echo(json.dumps(config_to_dict(config_obj), indent=2))
        return
    if validate_config:
        typer.echo("MCP config ok")
        return
    if dry_run:
        ctx = build_context(config_obj)
        stats = ctx.repo_graph.stats()
        typer.echo(json.dumps(stats, indent=2))
        return

    try:
        mcp = build_server(config_obj)
    except ImportError as exc:
        typer.echo(str(exc))
        raise typer.Exit(1) from exc
    run_kwargs: dict[str, object] = {}
    if config_obj.transport:
        run_kwargs["transport"] = config_obj.transport
    if config_obj.log_level:
        run_kwargs["log_level"] = config_obj.log_level
    if config_obj.transport in {"http", "sse"}:
        run_kwargs["host"] = config_obj.host
        run_kwargs["port"] = config_obj.port
        run_kwargs["path"] = config_obj.path
        if config_obj.stateless_http and config_obj.transport == "http":
            run_kwargs["stateless_http"] = True
    mcp.run(**run_kwargs)


def _build_embedder(
    provider: str,
    model: Optional[str],
    base_url: str,
    endpoint_policy: object | None = None,
):
    if provider == "sentence-transformers":
        from kglib.vector import SentenceTransformersEmbedder

        return SentenceTransformersEmbedder(model_name=model or "all-MiniLM-L6-v2")
    if provider == "lmstudio":
        from kglib.vector import OpenAICompatEmbedder

        return OpenAICompatEmbedder(
            model=model or "text-embedding-nomic-embed-text-v1.5",
            base_url=base_url,
            endpoint_policy=endpoint_policy,
        )
    if provider == "ollama":
        from kglib.vector import OllamaEmbedder

        url = base_url
        if url == "http://localhost:1234/v1":
            url = "http://localhost:11434"
        if url.endswith("/v1"):
            url = url[:-3]
        return OllamaEmbedder(
            model=model or "nomic-embed-text",
            base_url=url,
            endpoint_policy=endpoint_policy,
        )
    raise ValueError(f"Unknown embedder provider: {provider}")


def _embedder_meta(embedder) -> tuple[str, str]:
    name = embedder.__class__.__name__
    model = getattr(embedder, "_model", None)
    if isinstance(model, str):
        return name, model
    client = getattr(embedder, "_client", None)
    client_model = getattr(client, "model", None) if client else None
    if isinstance(client_model, str):
        return name, client_model
    return name, name


def _node_text(node, fields=None) -> str:
    fields = fields or (
        "name",
        "title",
        "description",
        "doc",
        "text",
        "snippet",
        "qualname",
        "path",
        "signature",
    )
    parts = []
    for field in fields:
        value = node.properties.get(field)
        if value is None:
            continue
        if isinstance(value, (str, int, float)):
            parts.append(str(value))
        elif isinstance(value, (list, tuple)):
            parts.append(" ".join(str(item) for item in value if item is not None))
    if not parts:
        return node.id
    return " ".join(parts)


def _parse_fields(value: Optional[str]) -> tuple[str, ...]:
    if not value:
        return ()
    parts = [item.strip() for item in value.split(",")]
    return tuple(item for item in parts if item)


def _enforce_schema_budgets(
    snapshot: dict,
    mismatch_budget: int | None,
    missing_budget: int | None,
    unknown_budget: int | None,
) -> None:
    overall = snapshot.get("overall", {}) if isinstance(snapshot, dict) else {}
    mismatch = int(overall.get("llm_schema_mismatch") or 0)
    missing = int(overall.get("llm_schema_missing") or 0)
    unknown = int(overall.get("llm_schema_unknown") or 0)
    failed = False
    if mismatch_budget is not None and mismatch > mismatch_budget:
        typer.echo(f"Schema mismatch budget exceeded: {mismatch} > {mismatch_budget}")
        failed = True
    if missing_budget is not None and missing > missing_budget:
        typer.echo(f"Missing schema hash budget exceeded: {missing} > {missing_budget}")
        failed = True
    if unknown_budget is not None and unknown > unknown_budget:
        typer.echo(f"Unknown schema budget exceeded: {unknown} > {unknown_budget}")
        failed = True
    if failed:
        raise typer.Exit(1)


def _load_telemetry_config(path: Path) -> dict:
    import json

    try:
        payload = json.loads(path.read_text())
    except Exception as exc:
        typer.echo(f"Invalid telemetry config: {exc}")
        raise typer.Exit(1) from exc
    if not isinstance(payload, dict):
        typer.echo("Telemetry config must be a JSON object")
        raise typer.Exit(1)
    return payload


def _telemetry_env() -> Path | None:
    import os

    raw = os.getenv("KGLIB_TELEMETRY_CONFIG")
    if raw:
        return Path(raw)
    return None


def _merge_telemetry_config(
    cfg: dict,
    telemetry_log: Optional[Path],
    telemetry_summary: bool,
    telemetry_brief: bool,
    telemetry_health: bool,
    mismatch_budget: Optional[int],
    missing_budget: Optional[int],
    unknown_budget: Optional[int],
) -> tuple[
    Optional[Path],
    bool,
    bool,
    bool,
    Optional[int],
    Optional[int],
    Optional[int],
]:
    if telemetry_log is None:
        raw_log = cfg.get("telemetry_log")
        if raw_log:
            telemetry_log = Path(str(raw_log))
    if not telemetry_summary and cfg.get("telemetry_summary") is True:
        telemetry_summary = True
    if not telemetry_brief and cfg.get("telemetry_brief") is True:
        telemetry_brief = True
    if not telemetry_health and cfg.get("telemetry_health") is True:
        telemetry_health = True
    if mismatch_budget is None and cfg.get("schema_mismatch_budget") is not None:
        mismatch_budget = int(cfg.get("schema_mismatch_budget"))
    if missing_budget is None and cfg.get("schema_missing_budget") is not None:
        missing_budget = int(cfg.get("schema_missing_budget"))
    if unknown_budget is None and cfg.get("schema_unknown_budget") is not None:
        unknown_budget = int(cfg.get("schema_unknown_budget"))
    return (
        telemetry_log,
        telemetry_summary,
        telemetry_brief,
        telemetry_health,
        mismatch_budget,
        missing_budget,
        unknown_budget,
    )


def _extract_llm_schema_counts(result) -> tuple[int, int, int]:
    details = getattr(result, "details", None)
    if isinstance(details, dict) and details:
        mismatch = len(details.get("llm_schema_hash_mismatch_ids", []))
        missing = len(details.get("missing_llm_schema_hash_ids", []))
        unknown = len(details.get("unknown_llm_schema_ids", []))
        return mismatch, missing, unknown
    mismatch = 0
    missing = 0
    unknown = 0
    for issue in getattr(result, "issues", []) or []:
        if issue.code == "llm_schema_hash_mismatch":
            mismatch += int(issue.details.get("count", 0)) if issue.details else 0
        elif issue.code == "missing_llm_schema_hash":
            missing += int(issue.details.get("count", 0)) if issue.details else 0
        elif issue.code == "unknown_llm_schema":
            unknown += int(issue.details.get("count", 0)) if issue.details else 0
    return mismatch, missing, unknown


def _normalize_exts(values: tuple[str, ...]) -> tuple[str, ...]:
    normalized: list[str] = []
    for value in values:
        if not value:
            continue
        ext = value if value.startswith(".") else f".{value}"
        normalized.append(ext)
    return tuple(sorted(set(normalized)))


def _hash_file(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def _hash_fields(fields: tuple[str, ...]) -> str:
    import hashlib

    payload = ",".join(fields).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _git_sha(path: Path) -> str | None:
    try:
        import subprocess

        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=path,
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()
    except Exception:
        return None


def _coerce_str_tuple(value) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return _parse_fields(value)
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


def _build_policy_engine(
    policy_config: Optional[Path],
    deny_node_types: Optional[str],
    deny_edge_types: Optional[str],
    deny_classifications: Optional[str],
    classification_key: str,
    redact_node_props: Optional[str],
    redact_edge_props: Optional[str],
    redact_value: Optional[str],
):
    from kglib.policy import PropertyPolicyConfig, PropertyPolicyEngine

    if policy_config is not None:
        try:
            payload = __import__("json").loads(policy_config.read_text())
        except Exception as exc:
            raise ValueError(f"Failed to load policy config: {exc}") from exc
        if not isinstance(payload, dict):
            raise ValueError("Policy config must be a JSON object")
        config = PropertyPolicyConfig(
            deny_node_types=_coerce_str_tuple(payload.get("deny_node_types")),
            deny_edge_types=_coerce_str_tuple(payload.get("deny_edge_types")),
            classification_key=str(payload.get("classification_key") or classification_key),
            deny_classifications=_coerce_str_tuple(payload.get("deny_classifications")),
            redact_node_properties=_coerce_str_tuple(payload.get("redact_node_properties")),
            redact_edge_properties=_coerce_str_tuple(payload.get("redact_edge_properties")),
            redact_value=payload.get("redact_value"),
        )
        return PropertyPolicyEngine(config)

    deny_nodes = _parse_fields(deny_node_types) if deny_node_types else ()
    deny_edges = _parse_fields(deny_edge_types) if deny_edge_types else ()
    deny_classes = _parse_fields(deny_classifications) if deny_classifications else ()
    redact_nodes = _parse_fields(redact_node_props) if redact_node_props else ()
    redact_edges = _parse_fields(redact_edge_props) if redact_edge_props else ()
    has_policy = any([deny_nodes, deny_edges, deny_classes, redact_nodes, redact_edges])
    if not has_policy:
        return None
    config = PropertyPolicyConfig(
        deny_node_types=deny_nodes,
        deny_edge_types=deny_edges,
        classification_key=classification_key,
        deny_classifications=deny_classes,
        redact_node_properties=redact_nodes,
        redact_edge_properties=redact_edges,
        redact_value=redact_value,
    )
    return PropertyPolicyEngine(config)


def _prune_metadata(metadata: dict) -> dict:
    filtered = {}
    for key, value in metadata.items():
        if key in {"scores", "vector_scores", "lexical_scores", "ranks", "rerank_scores"}:
            continue
        filtered[key] = value
    return filtered


def _mean_metric(values: list) -> float | None:
    nums = [value for value in values if isinstance(value, (int, float))]
    if not nums:
        return None
    return sum(nums) / len(nums)


def _summarize_ragas(result: dict) -> dict[str, float | None]:
    return {
        "faithfulness": _mean_metric(result.get("faithfulness", [])),
        "context_precision": _mean_metric(result.get("context_precision", [])),
        "context_recall": _mean_metric(result.get("context_recall", [])),
    }


@app.command()
def eval(
    dataset: Path = typer.Option(..., exists=True, help="Path to JSON list with fields question, answer, contexts, ground_truth"),
    llm_model: str = typer.Option("mistralai/ministral-3-14b-reasoning", help="LM Studio chat model"),
    base_url: str = typer.Option("http://localhost:1234/v1", help="LM Studio OpenAI-compatible base URL"),
) -> None:
    import json

    data = json.loads(dataset.read_text())
    result = evaluate_rag(data, llm_model=llm_model, base_url=base_url)
    typer.echo(result)


@app.command("lint-graph")
def lint_graph_cmd(
    graph_json: Path = typer.Option(..., exists=True, help="Path to memory graph JSON export"),
    schema_json: Optional[Path] = typer.Option(None, help="Optional JSON schema file to validate graph"),
    strict: bool = typer.Option(False, help="Exit non-zero if lint fails"),
    fail_on_warnings: bool = typer.Option(False, help="Exit non-zero if warnings are present"),
    require_node_provenance: bool = typer.Option(False, help="Fail if nodes are missing provenance"),
    require_edge_provenance: bool = typer.Option(False, help="Fail if edges are missing provenance"),
    warn_on_empty_properties: bool = typer.Option(False, help="Warn if nodes/edges have empty properties"),
    check_llm_schemas: bool = typer.Option(False, help="Warn on LLM schema hash mismatches"),
    strict_llm_schemas: bool = typer.Option(False, help="Fail if LLM schema hashes mismatch"),
    strict_missing_llm_schemas: bool = typer.Option(False, help="Fail if LLM schema hashes are missing"),
    llm_schema_details: bool = typer.Option(False, help="Include detailed LLM schema mismatch lists"),
    pretty: bool = typer.Option(False, help="Pretty-print JSON output"),
) -> None:
    import json

    data = json.loads(graph_json.read_text())
    graph_data = data.get("graph") if isinstance(data, dict) and "graph" in data else data
    store = InMemoryGraphStore()
    load_stats = store.load(graph_data, drop_dangling_edges=False)
    schema = None
    if schema_json is not None:
        try:
            from kglib.core.schema import Schema

            schema_payload = json.loads(schema_json.read_text())
            schema = Schema.model_validate(schema_payload)
        except Exception as exc:
            typer.echo(f"Failed to load schema: {exc}")
            raise typer.Exit(1) from exc
    from kglib.graph.lint import lint_graph

    result = lint_graph(
        store.iter_nodes(),
        store.iter_edges(),
        schema=schema,
        require_node_provenance=require_node_provenance,
        require_edge_provenance=require_edge_provenance,
        warn_on_empty_properties=warn_on_empty_properties,
        validate_llm_schema_hashes=check_llm_schemas,
        fail_on_llm_schema_mismatch=strict_llm_schemas,
        fail_on_missing_llm_schema_hash=strict_missing_llm_schemas,
        include_llm_schema_details=llm_schema_details,
    )
    payload = result.to_dict()
    payload["graph_load"] = load_stats
    if pretty:
        typer.echo(json.dumps(payload, indent=2))
    else:
        typer.echo(payload)
    load_failed = any(
        load_stats.get(key, 0) > 0 for key in ("nodes_skipped", "edges_skipped", "edges_dangling")
    )
    if strict and (result.status == "fail" or load_failed):
        raise typer.Exit(1)
    if fail_on_warnings and (result.status in {"warn", "fail"} or load_failed):
        raise typer.Exit(1)


@app.command("lint-policy")
def lint_policy_cmd(
    graph_json: Path = typer.Option(..., exists=True, help="Path to memory graph JSON export"),
    policy_config: Path = typer.Option(..., exists=True, help="Path to JSON policy config"),
    sensitive_tags: str = typer.Option("pii,phi", help="Comma-separated sensitive classification tags"),
    strict: bool = typer.Option(False, help="Exit non-zero if unprotected items are found"),
    pretty: bool = typer.Option(False, help="Pretty-print JSON output"),
) -> None:
    import json

    data = json.loads(graph_json.read_text())
    graph_data = data.get("graph") if isinstance(data, dict) and "graph" in data else data
    store = InMemoryGraphStore()
    store.load(graph_data, drop_dangling_edges=False)

    try:
        payload = json.loads(policy_config.read_text())
    except Exception as exc:
        typer.echo(f"Failed to load policy config: {exc}")
        raise typer.Exit(1) from exc
    if not isinstance(payload, dict):
        typer.echo("Policy config must be a JSON object")
        raise typer.Exit(1)

    from kglib.policy import PropertyPolicyConfig, lint_policy

    config = PropertyPolicyConfig(
        deny_node_types=_coerce_str_tuple(payload.get("deny_node_types")),
        deny_edge_types=_coerce_str_tuple(payload.get("deny_edge_types")),
        classification_key=str(payload.get("classification_key") or "classification"),
        deny_classifications=_coerce_str_tuple(payload.get("deny_classifications")),
        redact_node_properties=_coerce_str_tuple(payload.get("redact_node_properties")),
        redact_edge_properties=_coerce_str_tuple(payload.get("redact_edge_properties")),
        redact_value=payload.get("redact_value"),
    )

    tags = _parse_fields(sensitive_tags) if sensitive_tags else ()
    result = lint_policy(store.iter_nodes(), store.iter_edges(), config, sensitive_tags=tags)
    payload = result.to_dict()
    if pretty:
        typer.echo(json.dumps(payload, indent=2))
    else:
        typer.echo(payload)
    if strict and result.status != "ok":
        raise typer.Exit(1)


@app.command("schema-check")
def schema_check_cmd(
    graph_json: Path = typer.Option(..., exists=True, help="Path to memory graph JSON export"),
    strict: bool = typer.Option(False, help="Exit non-zero if schema issues found"),
    include_ids: bool = typer.Option(True, help="Include node/edge ids in output"),
    pretty: bool = typer.Option(False, help="Pretty-print JSON output"),
) -> None:
    import json

    data = json.loads(graph_json.read_text())
    graph_data = data.get("graph") if isinstance(data, dict) and "graph" in data else data
    store = InMemoryGraphStore()
    store.load(graph_data, drop_dangling_edges=False)

    from kglib.graph.lint import lint_graph

    result = lint_graph(
        store.iter_nodes(),
        store.iter_edges(),
        validate_llm_schema_hashes=True,
        include_llm_schema_details=include_ids,
    )
    payload = result.to_dict()
    if pretty:
        typer.echo(json.dumps(payload, indent=2))
    else:
        typer.echo(payload)
    if strict and result.status != "ok":
        raise typer.Exit(1)


@app.command("telemetry-summary")
def telemetry_summary_cmd(
    telemetry_log: Optional[Path] = typer.Option(None, help="Path to JSONL ingest telemetry log"),
    telemetry_logs: Optional[str] = typer.Option(
        None, help="Comma-separated JSONL telemetry logs"
    ),
    telemetry_glob: Optional[str] = typer.Option(
        None, help="Glob pattern for JSONL telemetry logs"
    ),
    pretty: bool = typer.Option(False, help="Pretty-print JSON output"),
    compact: bool = typer.Option(False, help="Print only summary counts"),
    badge: bool = typer.Option(False, help="Print compact schema health badge"),
) -> None:
    import json
    import glob

    from kglib.observability import ParseMetrics, format_schema_health, summarize_telemetry

    paths: list[Path] = []
    if telemetry_log is not None:
        paths.append(telemetry_log)
    if telemetry_logs:
        for raw in telemetry_logs.split(","):
            raw = raw.strip()
            if raw:
                paths.append(Path(raw))
    if telemetry_glob:
        for match in glob.glob(telemetry_glob):
            paths.append(Path(match))
    if not paths:
        typer.echo("Provide --telemetry-log, --telemetry-logs, or --telemetry-glob")
        raise typer.Exit(1)

    overall = ParseMetrics()
    by_parser: dict[str, ParseMetrics] = {}
    for path in paths:
        if not path.exists():
            typer.echo(f"Missing telemetry log: {path}")
            continue
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    payload = json.loads(line)
                except Exception:
                    continue
                details = payload.get("details") if isinstance(payload, dict) else None
                if not isinstance(details, dict):
                    continue
                parser = details.get("parser")
                status = details.get("status", "ok")
                duration_ms = float(details.get("duration_ms", 0.0))
                chunk_count = int(details.get("chunk_count", 0))
                truncated = bool(details.get("truncated", False))
                mismatch = int(details.get("llm_schema_mismatch", 0) or 0)
                missing = int(details.get("llm_schema_missing", 0) or 0)
                unknown = int(details.get("llm_schema_unknown", 0) or 0)
                overall.record(
                    status=status,
                    duration_ms=duration_ms,
                    chunk_count=chunk_count,
                    truncated=truncated,
                    llm_schema_mismatch=mismatch,
                    llm_schema_missing=missing,
                    llm_schema_unknown=unknown,
                )
                if parser:
                    by_parser.setdefault(parser, ParseMetrics()).record(
                        status=status,
                        duration_ms=duration_ms,
                        chunk_count=chunk_count,
                        truncated=truncated,
                        llm_schema_mismatch=mismatch,
                        llm_schema_missing=missing,
                        llm_schema_unknown=unknown,
                    )
    snapshot = {"overall": overall.snapshot(), "by_parser": {k: v.snapshot() for k, v in by_parser.items()}}
    summary = summarize_telemetry(snapshot)
    payload = {"summary": summary, "snapshot": snapshot}
    if pretty:
        typer.echo(json.dumps(payload, indent=2))
    else:
        if badge:
            typer.echo(format_schema_health(summary))
        else:
            typer.echo(summary if compact else payload)


@app.command()
def quality(
    graph_json: Optional[Path] = typer.Option(None, help="Optional graph JSON to lint"),
    schema_json: Optional[Path] = typer.Option(None, help="Optional JSON schema for graph lint"),
    strict: bool = typer.Option(False, help="Fail if graph lint fails"),
    fail_on_warnings: bool = typer.Option(False, help="Fail if graph lint warnings are present"),
    check_llm_schemas: bool = typer.Option(False, help="Warn on LLM schema hash mismatches"),
    strict_llm_schemas: bool = typer.Option(False, help="Fail if LLM schema hashes mismatch"),
    strict_missing_llm_schemas: bool = typer.Option(False, help="Fail if LLM schema hashes are missing"),
    llm_schema_details: bool = typer.Option(False, help="Include detailed LLM schema mismatch lists"),
    llm_schema_mismatch_budget: Optional[int] = typer.Option(
        None, help="Max allowed LLM schema hash mismatches"
    ),
    llm_schema_missing_budget: Optional[int] = typer.Option(
        None, help="Max allowed missing LLM schema hashes"
    ),
    llm_schema_unknown_budget: Optional[int] = typer.Option(
        None, help="Max allowed unknown LLM schema names"
    ),
    telemetry_config: Optional[Path] = typer.Option(
        None,
        help="Path to JSON telemetry config (or set KGLIB_TELEMETRY_CONFIG)",
    ),
    with_ruff: bool = typer.Option(False, help="Run ruff check ."),
    with_mypy: bool = typer.Option(False, help="Run mypy src"),
    pytest: bool = typer.Option(True, "--pytest/--no-pytest", help="Run pytest"),
    ragas_dataset: Optional[Path] = typer.Option(
        None,
        exists=True,
        help="Optional JSON list with fields question, answer, contexts, ground_truth",
    ),
    ragas_min_faithfulness: Optional[float] = typer.Option(None, help="Minimum average faithfulness"),
    ragas_min_context_precision: Optional[float] = typer.Option(None, help="Minimum average context precision"),
    ragas_min_context_recall: Optional[float] = typer.Option(None, help="Minimum average context recall"),
    ragas_llm_model: str = typer.Option("mistralai/ministral-3-14b-reasoning", help="LM Studio chat model"),
    ragas_embedding_model: str = typer.Option(
        "text-embedding-nomic-embed-text-v1.5", help="Embedding model"
    ),
    ragas_base_url: str = typer.Option("http://localhost:1234/v1", help="OpenAI-compatible base URL"),
    ragas_api_key: str = typer.Option("local", help="API key"),
    policy_config: Optional[Path] = typer.Option(None, exists=True, help="Optional JSON policy config"),
    policy_sensitive_tags: str = typer.Option("pii,phi", help="Comma-separated sensitive classification tags"),
    policy_strict: bool = typer.Option(False, help="Fail if policy lint reports unprotected items"),
) -> None:
    import json
    import shutil
    import subprocess

    failures: list[str] = []

    def run_cmd(cmd: list[str], label: str) -> None:
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            failures.append(label)
            output = (result.stdout or "") + (result.stderr or "")
            if output.strip():
                typer.echo(output.strip())

    if pytest:
        if shutil.which("pytest") is None:
            failures.append("pytest")
            typer.echo("pytest is not installed")
        else:
            run_cmd(["pytest", "-q"], "pytest")

    if with_ruff:
        if shutil.which("ruff") is None:
            failures.append("ruff")
            typer.echo("ruff is not installed")
        else:
            run_cmd(["ruff", "check", "."], "ruff")

    if with_mypy:
        if shutil.which("mypy") is None:
            failures.append("mypy")
            typer.echo("mypy is not installed")
        else:
            run_cmd(["mypy", "src"], "mypy")

    if ragas_dataset is not None:
        try:
            from kglib.eval import evaluate_rag
        except ImportError as exc:
            failures.append("ragas")
            typer.echo(str(exc))
        else:
            try:
                ragas_payload = json.loads(ragas_dataset.read_text())
            except Exception as exc:
                failures.append("ragas")
                typer.echo(f"Failed to load RAG dataset: {exc}")
            else:
                try:
                    result = evaluate_rag(
                        ragas_payload,
                        llm_model=ragas_llm_model,
                        embedding_model=ragas_embedding_model,
                        base_url=ragas_base_url,
                        api_key=ragas_api_key,
                    )
                except Exception as exc:
                    failures.append("ragas")
                    typer.echo(f"RAG evaluation failed: {exc}")
                else:
                    metrics = _summarize_ragas(result)
                    typer.echo({"ragas": metrics})
                    if ragas_min_faithfulness is not None:
                        value = metrics.get("faithfulness")
                        if value is None or value < ragas_min_faithfulness:
                            failures.append("ragas-faithfulness")
                    if ragas_min_context_precision is not None:
                        value = metrics.get("context_precision")
                        if value is None or value < ragas_min_context_precision:
                            failures.append("ragas-context-precision")
                    if ragas_min_context_recall is not None:
                        value = metrics.get("context_recall")
                        if value is None or value < ragas_min_context_recall:
                            failures.append("ragas-context-recall")

    if graph_json is not None:
        if telemetry_config is None:
            telemetry_config = _telemetry_env()
        if telemetry_config is not None:
            cfg = _load_telemetry_config(telemetry_config)
            (
                _,
                _,
                _,
                _,
                llm_schema_mismatch_budget,
                llm_schema_missing_budget,
                llm_schema_unknown_budget,
            ) = _merge_telemetry_config(
                cfg,
                telemetry_log=None,
                telemetry_summary=False,
                telemetry_brief=False,
                telemetry_health=False,
                mismatch_budget=llm_schema_mismatch_budget,
                missing_budget=llm_schema_missing_budget,
                unknown_budget=llm_schema_unknown_budget,
            )

        data = json.loads(graph_json.read_text())
        graph_data = data.get("graph") if isinstance(data, dict) and "graph" in data else data
        store = InMemoryGraphStore()
        load_stats = store.load(graph_data, drop_dangling_edges=False)
        schema = None
        if schema_json is not None:
            try:
                from kglib.core.schema import Schema

                schema_payload = json.loads(schema_json.read_text())
                schema = Schema.model_validate(schema_payload)
            except Exception as exc:
                typer.echo(f"Failed to load schema: {exc}")
                failures.append("schema")
                schema = None
        from kglib.graph.lint import lint_graph

        result = lint_graph(
            store.iter_nodes(),
            store.iter_edges(),
            schema=schema,
            validate_llm_schema_hashes=check_llm_schemas,
            fail_on_llm_schema_mismatch=strict_llm_schemas,
            fail_on_missing_llm_schema_hash=strict_missing_llm_schemas,
            include_llm_schema_details=llm_schema_details,
        )
        payload = result.to_dict()
        payload["graph_load"] = load_stats
        typer.echo(payload)
        if check_llm_schemas and any(
            val is not None
            for val in (
                llm_schema_mismatch_budget,
                llm_schema_missing_budget,
                llm_schema_unknown_budget,
            )
        ):
            mismatch, missing, unknown = _extract_llm_schema_counts(result)
            if llm_schema_mismatch_budget is not None and mismatch > llm_schema_mismatch_budget:
                failures.append("llm-schema-mismatch-budget")
            if llm_schema_missing_budget is not None and missing > llm_schema_missing_budget:
                failures.append("llm-schema-missing-budget")
            if llm_schema_unknown_budget is not None and unknown > llm_schema_unknown_budget:
                failures.append("llm-schema-unknown-budget")
        load_failed = any(
            load_stats.get(key, 0) > 0 for key in ("nodes_skipped", "edges_skipped", "edges_dangling")
        )
        if strict and result.status == "fail":
            failures.append("lint-graph")
        if strict and load_failed:
            failures.append("lint-graph-load")
        if fail_on_warnings and (result.status in {"warn", "fail"} or load_failed):
            failures.append("lint-graph")

        if policy_config is not None:
            try:
                payload = json.loads(policy_config.read_text())
            except Exception as exc:
                failures.append("policy-lint")
                typer.echo(f"Failed to load policy config: {exc}")
            else:
                if not isinstance(payload, dict):
                    failures.append("policy-lint")
                    typer.echo("Policy config must be a JSON object")
                else:
                    from kglib.policy import PropertyPolicyConfig, lint_policy

                    config = PropertyPolicyConfig(
                        deny_node_types=_coerce_str_tuple(payload.get("deny_node_types")),
                        deny_edge_types=_coerce_str_tuple(payload.get("deny_edge_types")),
                        classification_key=str(payload.get("classification_key") or "classification"),
                        deny_classifications=_coerce_str_tuple(payload.get("deny_classifications")),
                        redact_node_properties=_coerce_str_tuple(payload.get("redact_node_properties")),
                        redact_edge_properties=_coerce_str_tuple(payload.get("redact_edge_properties")),
                        redact_value=payload.get("redact_value"),
                    )
                    tags = _parse_fields(policy_sensitive_tags) if policy_sensitive_tags else ()
                    lint_result = lint_policy(store.iter_nodes(), store.iter_edges(), config, sensitive_tags=tags)
                    typer.echo({"policy_lint": lint_result.to_dict()})
                    if policy_strict and lint_result.status != "ok":
                        failures.append("policy-lint")
    elif policy_config is not None:
        failures.append("policy-lint")
        typer.echo("policy-config requires --graph-json")

    if failures:
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
