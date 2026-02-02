from __future__ import annotations

import argparse
import json
from pathlib import Path

from kglib.core.models import ExtractionResult, Node
from kglib.ingest.file_filter import iter_ingest_files, normalize_extensions, parse_extension_list
from kglib.ingest.linker.simple_linker import SimpleFuzzyLinker
from kglib.ingest.parsers.registry import create_parser, resolve_parser_name
from kglib.ingest.pipeline import IngestPipeline
from kglib.retrieval.lexical import BM25Index, BM25Retriever
from kglib.retrieval.hybrid_retriever import HybridRetriever
from kglib.retrieval.rerank import RerankingRetriever
from kglib.store.memgraph_store import MemgraphGraphStore
from kglib.store.memory_store import InMemoryGraphStore
from kglib.vector import (
    InMemoryVectorStore,
    NodeVectorIndexer,
    OllamaEmbedder,
    OpenAICompatEmbedder,
    SentenceTransformersEmbedder,
)


DEFAULT_EXTS = normalize_extensions(
    [
        ".java",
        ".kt",
        ".kts",
        ".scala",
        ".groovy",
        ".gradle",
        ".py",
        ".js",
        ".ts",
        ".tsx",
        ".go",
        ".rs",
        ".sql",
        ".xml",
        ".properties",
        ".yaml",
        ".yml",
        ".json",
        ".toml",
        ".md",
        ".adoc",
        ".rst",
        ".txt",
        ".proto",
        ".graphql",
        ".gql",
    ]
)


class _NoopExtractor:
    def extract(self, chunks):  # type: ignore[no-untyped-def]
        return ExtractionResult(entities=[], relations=[])


def _load_parser_config(path_str: str | None) -> dict | None:
    if not path_str:
        return None
    path = Path(path_str)
    if path.exists():
        return json.loads(path.read_text())
    return json.loads(path_str)


def _build_extractor(
    use_lmstudio: bool,
    base_url: str,
    chat_model: str,
    schema_hash: str | None,
):
    if use_lmstudio:
        from kglib.ingest.extractors.combined import CombinedExtractor
        from kglib.ingest.extractors.llm_extractor import LLMRelationExtractor

        llm_extractor = LLMRelationExtractor(
            provider="openai-compat",
            model=chat_model,
            base_url=base_url,
            structured_schema_hash=schema_hash,
        )
        try:
            from kglib.ingest.extractors.spacy_ner import SpacyNERExtractor

            return CombinedExtractor([SpacyNERExtractor(), llm_extractor])
        except Exception:
            return CombinedExtractor([llm_extractor])
    try:
        from kglib.ingest.extractors.spacy_ner import SpacyNERExtractor

        return SpacyNERExtractor()
    except Exception:
        return _NoopExtractor()


def _build_embedder(choice: str, model: str | None, base_url: str, ollama_base: str):
    if choice == "none":
        return None
    if choice == "sentence-transformers":
        return SentenceTransformersEmbedder(model_name=model or "all-MiniLM-L6-v2")
    if choice == "lmstudio":
        return OpenAICompatEmbedder(
            model=model or "text-embedding-nomic-embed-text-v1.5",
            base_url=base_url,
        )
    if choice == "ollama":
        return OllamaEmbedder(model=model or "nomic-embed-text", base_url=ollama_base)
    raise ValueError(f"Unknown embedder: {choice}")


def _select_index_nodes(nodes: list[Node]) -> list[Node]:
    chunks = [node for node in nodes if node.type == "DocumentChunk"]
    return chunks if chunks else nodes


def _parse_fields(value: str | None) -> list[str] | None:
    if not value:
        return None
    return [part.strip() for part in value.split(",") if part.strip()]


def _format_node(node: Node) -> str:
    name = node.properties.get("name") or node.properties.get("title") or node.id
    source = None
    if node.provenance and node.provenance.source_id:
        source = node.provenance.source_id
    line_start = node.properties.get("line_start")
    line_end = node.properties.get("line_end")
    span = None
    if line_start and line_end:
        span = f"{line_start}-{line_end}"
    parts = [f"{node.type}::{name}"]
    if source:
        parts.append(str(source))
    if span:
        parts.append(f"lines {span}")
    return " | ".join(parts)


def _is_memgraph_unavailable(exc: BaseException) -> bool:
    current: BaseException | None = exc
    while current is not None:
        if current.__class__.__name__ == "ServiceUnavailable":
            return True
        module = current.__class__.__module__
        if module and module.startswith("neo4j"):
            if current.__class__.__name__ in {"ServiceUnavailable", "ServiceUnavailableError"}:
                return True
        current = current.__cause__ or current.__context__
    return False


def main() -> None:
    parser = argparse.ArgumentParser(
        description="High-quality multi-language repo ingest + hybrid search (Memgraph)."
    )
    parser.add_argument("--repo", type=Path, default=Path("."), help="Repository root")
    parser.add_argument("--store", choices=["memgraph", "memory"], default="memory")
    parser.add_argument("--neo4j-uri", dest="bolt_uri", default="bolt://localhost:7687")
    parser.add_argument("--neo4j-user", default="")
    parser.add_argument("--neo4j-password", default="")
    parser.add_argument("--parser", default="text", help="Parser: text, markdown, unstructured, model, auto")
    parser.add_argument("--parser-config", default=None, help="Path to parser config JSON or JSON string")
    parser.add_argument("--allow-llm-parser", action="store_true")
    parser.add_argument("--include-ext", default=None, help="Comma-separated extensions to include")
    parser.add_argument("--exclude-ext", default=None, help="Comma-separated extensions to exclude")
    parser.add_argument("--max-file-bytes", type=int, default=200_000)
    parser.add_argument("--include-hidden", action="store_true")
    parser.add_argument("--max-files", type=int, default=None)
    parser.add_argument("--use-lmstudio-relations", action="store_true")
    parser.add_argument("--lmstudio-base", default="http://localhost:1234/v1")
    parser.add_argument("--lmstudio-chat-model", default="mistralai/ministral-3-14b-reasoning")
    parser.add_argument("--llm-schema-hash", default=None, help="Schema hash for LLM relations")
    parser.add_argument("--parser-schema-hash", default=None, help="Schema hash for LLM parser")
    parser.add_argument("--embedder", choices=["sentence-transformers", "lmstudio", "ollama", "none"], default="sentence-transformers")
    parser.add_argument("--embed-model", default=None)
    parser.add_argument("--ollama-base", default="http://localhost:11434")
    parser.add_argument("--embed-fields", default=None, help="Comma-separated node properties for embeddings")
    parser.add_argument("--vector-weight", type=float, default=0.7)
    parser.add_argument("--lexical-weight", type=float, default=0.3)
    parser.add_argument("--depth", type=int, default=1)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--no-rerank", action="store_true")
    parser.add_argument("--query", default=None, help="Query to run after ingest")
    parser.add_argument("query_pos", nargs="?", help="Optional query (positional)")
    args = parser.parse_args()

    repo_root = args.repo.resolve()
    if args.store == "memgraph":
        try:
            store = MemgraphGraphStore(args.bolt_uri, args.neo4j_user, args.neo4j_password)
        except Exception as exc:  # pragma: no cover - optional dependency
            raise SystemExit(f"Memgraph store unavailable: {exc}") from exc
    else:
        store = InMemoryGraphStore()

    parser_choice = (args.parser or "auto").strip().lower()
    parser_cfg = _load_parser_config(args.parser_config)
    if args.allow_llm_parser or args.parser_schema_hash:
        parser_cfg = dict(parser_cfg or {})
        parser_cfg.setdefault("allow_llm", True)
        if args.parser_schema_hash:
            parser_cfg.setdefault("structured_schema_hash", args.parser_schema_hash)
    if parser_choice == "model":
        allow_llm = False
        if args.allow_llm_parser:
            allow_llm = True
        if isinstance(parser_cfg, dict) and parser_cfg.get("allow_llm") is True:
            allow_llm = True
        if not allow_llm:
            raise SystemExit("Model parser requires --allow-llm-parser or allow_llm in parser config")

    extractor = _build_extractor(
        args.use_lmstudio_relations,
        args.lmstudio_base,
        args.lmstudio_chat_model,
        args.llm_schema_hash,
    )
    linker = SimpleFuzzyLinker()

    include_exts = parse_extension_list(args.include_ext) or DEFAULT_EXTS
    exclude_exts = parse_extension_list(args.exclude_ext)
    parser_cache: dict[str, object] = {}

    def _get_parser(path: Path):
        parser_name = resolve_parser_name(parser_choice, path)
        if parser_name not in parser_cache:
            parser_cache[parser_name] = create_parser(parser_name, config=parser_cfg)
        return parser_cache[parser_name]

    node_by_id: dict[str, Node] = {}
    edges_total = 0
    files = list(
        iter_ingest_files(
            repo_root,
            include_exts=include_exts,
            exclude_exts=exclude_exts,
            include_hidden=args.include_hidden,
            max_file_bytes=args.max_file_bytes,
        )
    )
    if args.max_files:
        files = files[: args.max_files]

    for path in files:
        parser_impl = _get_parser(path)
        pipeline = IngestPipeline(
            parser_impl,
            extractor,
            linker,
            store,
            include_chunk_nodes=True,
        )
        try:
            nodes, edges = pipeline.ingest_path(path)
        except Exception as exc:
            if args.store == "memgraph" and _is_memgraph_unavailable(exc):
                raise SystemExit(
                    "Memgraph connection failed. Start Memgraph or rerun with --store memory."
                ) from exc
            raise
        for node in nodes:
            node_by_id.setdefault(node.id, node)
        edges_total += len(edges)

    nodes = list(node_by_id.values())
    print(f"Ingested {len(files)} files -> {len(nodes)} nodes, {edges_total} edges")

    query = args.query or args.query_pos
    if not query:
        return

    index_nodes = _select_index_nodes(nodes)
    if not index_nodes:
        print("No nodes available for retrieval.")
        return

    bm25_index = BM25Index(index_nodes)
    embedder = None
    if args.embedder != "none":
        try:
            embedder = _build_embedder(
                args.embedder,
                args.embed_model,
                args.lmstudio_base,
                args.ollama_base,
            )
        except Exception as exc:  # pragma: no cover - optional deps
            print(f"Embeddings unavailable ({exc}); falling back to BM25 only.")
            embedder = None
    retriever = None
    if embedder is not None:
        vstore = InMemoryVectorStore(metric="cosine", normalize=True)
        fields = _parse_fields(args.embed_fields)
        NodeVectorIndexer(vstore, embedder).index_nodes(index_nodes, text_fields=fields)
        retriever = HybridRetriever(
            store,
            vstore,
            embedder,
            lexical_index=bm25_index,
            vector_weight=args.vector_weight,
            lexical_weight=args.lexical_weight,
            depth=args.depth,
        )
        if not args.no_rerank:
            retriever = RerankingRetriever(retriever, embedder)
    else:
        retriever = BM25Retriever(store, bm25_index, depth=args.depth)

    result = retriever.retrieve(query, k=args.k)
    print(f"Query: {query}")
    for node in result.nodes[: args.k]:
        print(f"- {_format_node(node)}")


if __name__ == "__main__":
    main()
