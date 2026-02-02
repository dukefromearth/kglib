from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from typing import List

import numpy as np

from kglib.core.models import Node
from kglib.ingest.repo_ingest import RepoIngestor
from kglib.retrieval.ensemble import EnsembleRetriever
from kglib.retrieval.answer import (
    answer_payload_schema,
    build_answer_payload,
    build_answer_scaffold,
    render_answer_scaffold,
)
from kglib.retrieval.evidence import (
    build_evidence_bundle,
    build_evidence_paragraphs,
    build_evidence_paragraphs_for_intent,
    render_evidence_bundle,
    render_evidence_paragraphs,
)
from kglib.retrieval.gating import EvidenceGate, normalize_section_name
from kglib.retrieval.intent import infer_depth, infer_intent, infer_required_sections
from kglib.retrieval.lint import lint_answer_payload
from kglib.retrieval.hybrid_retriever import HybridRetriever
from kglib.retrieval.lexical import BM25Index, BM25Retriever
from kglib.retrieval.rerank import RerankingRetriever
from kglib.retrieval.routing import RoutingRetriever, SimpleQueryClassifier
from kglib.retrieval.simple_retriever import SimpleGraphRetriever
from kglib.retrieval.subgraph import BudgetedRetriever, SubgraphBudget
from kglib.store.memory_store import InMemoryGraphStore
from kglib.vector import Embedder, InMemoryVectorStore, OpenAICompatEmbedder, SentenceTransformersEmbedder
from kglib.vector.cache import EmbeddingCache
from kglib.examples.meta_repo_qna_helpers import git_sha



def embed_nodes(nodes: List[Node], embedder: Embedder) -> tuple[list[str], np.ndarray]:
    texts = []
    ids = []
    for node in nodes:
        name = node.properties.get("name") or node.id
        doc = node.properties.get("doc") or node.properties.get("text") or ""
        text = f"{name}\n{doc}"
        texts.append(text)
        ids.append(node.id)
    vectors = np.array(embedder.embed(texts), dtype=np.float32)
    return ids, vectors


def build_vector_store(
    nodes: List[Node], ids: list[str], vecs: np.ndarray
) -> InMemoryVectorStore:
    store = InMemoryVectorStore(metric="cosine", normalize=True)
    node_by_id = {node.id: node for node in nodes}
    for node_id, vector in zip(ids, vecs):
        node = node_by_id.get(node_id)
        payload = {"node_id": node_id}
        if node is not None:
            payload["type"] = node.type
            if node.provenance and node.provenance.source_id:
                payload["source_id"] = node.provenance.source_id
        store.upsert(node_id, vector.tolist(), payload)
    return store


def attach_scores(nodes: List[Node], scores: dict[str, float]) -> list[dict]:
    return [node.model_dump(mode="json") | {"score": scores.get(node.id)} for node in nodes]


def main() -> None:
    parser = argparse.ArgumentParser(description="Meta QnA over this repository using kglib")
    parser.add_argument("query", type=str, help="Question to ask about the repo")
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2], help="Repo root")
    parser.add_argument("--use-lmstudio", action="store_true", help="Use LM Studio embeddings if available")
    parser.add_argument("--base-url", type=str, default="http://localhost:1234/v1", help="OpenAI-compatible base URL")
    parser.add_argument("--k", type=int, default=10, help="Top-k results")
    parser.add_argument("--depth", type=int, default=1, help="Graph expansion depth for subgraph")
    parser.add_argument(
        "--auto-depth",
        action="store_true",
        help="Adjust depth based on query intent (uses --depth as minimum)",
    )
    parser.add_argument(
        "--strategy",
        type=str,
        default="hybrid",
        choices=["hybrid", "lexical", "graph", "ensemble", "routing"],
        help="Retrieval strategy",
    )
    parser.add_argument("--vector-weight", type=float, default=0.7, help="Hybrid vector weight")
    parser.add_argument("--lexical-weight", type=float, default=0.3, help="Hybrid lexical weight")
    parser.add_argument("--graph-json", type=Path, help="Optional path to load an existing graph dump (memory store JSON)")
    parser.add_argument("--export-graph", type=Path, help="Optional path to export the built graph JSON")
    parser.add_argument("--strict-graph-load", action="store_true", help="Fail on invalid or dangling graph records")
    parser.add_argument("--drop-dangling-edges", action="store_true", help="Drop edges referencing missing nodes on load")
    parser.add_argument("--show-graph-load", action="store_true", help="Print graph load stats when loading JSON")
    parser.add_argument("--emb-cache", type=Path, help="Path to embedding cache file (npz)")
    parser.add_argument("--save-emb-cache", action="store_true", help="Save embeddings to cache after building")
    parser.add_argument("--no-rerank", action="store_true", help="Disable cosine reranker")
    parser.add_argument("--min-score", type=float, default=0.15, help="Minimum similarity score to keep evidence")
    parser.add_argument("--strict", action="store_true", help="Fail if evidence below threshold (non-zero exit)")
    parser.add_argument("--max-evidence", type=int, default=8, help="Maximum evidence items to display")
    parser.add_argument("--max-per-section", type=int, default=3, help="Maximum evidence items per section")
    parser.add_argument("--min-evidence-items", type=int, default=1, help="Minimum evidence items to answer")
    parser.add_argument("--min-evidence-score", type=float, help="Minimum score required for evidence")
    parser.add_argument(
        "--require-sections",
        type=str,
        default="",
        help="Comma-separated evidence sections to require (e.g., Definitions,Docs)",
    )
    parser.add_argument(
        "--no-auto-require-sections",
        action="store_true",
        help="Disable intent-based required evidence sections",
    )
    parser.add_argument(
        "--allow-missing-provenance",
        action="store_true",
        help="Allow evidence without path/span provenance",
    )
    parser.add_argument(
        "--no-sectioned-evidence",
        action="store_true",
        help="Disable sectioned evidence summary output",
    )
    parser.add_argument(
        "--no-answer-scaffold",
        action="store_true",
        help="Disable structured answer scaffold output",
    )
    parser.add_argument(
        "--no-answer-payload",
        action="store_true",
        help="Disable machine-readable answer payload in JSON output",
    )
    parser.add_argument(
        "--print-answer-schema",
        action="store_true",
        help="Print the answer payload JSON schema and exit",
    )
    parser.add_argument(
        "--lint-answer",
        action="store_true",
        help="Run answer payload lint checks and include results in output",
    )
    parser.add_argument(
        "--lint-require-locations",
        action="store_true",
        help="Treat missing locations in direct answers as lint errors",
    )
    parser.add_argument(
        "--lint-strict",
        action="store_true",
        help="Exit non-zero if answer lint fails",
    )
    parser.add_argument(
        "--auto-slim-scaffold",
        action="store_true",
        help="Hide empty scaffold sections unless required by intent",
    )
    parser.add_argument(
        "--no-evidence-paragraphs",
        action="store_true",
        help="Disable edge-aware evidence paragraph output",
    )
    parser.add_argument(
        "--no-intent-paragraphs",
        action="store_true",
        help="Disable intent-aware evidence paragraph sizing",
    )
    parser.add_argument("--max-nodes", type=int, help="Limit subgraph nodes after expansion")
    parser.add_argument("--max-edges", type=int, help="Limit subgraph edges after expansion")
    parser.add_argument(
        "--edge-priority",
        type=str,
        default="",
        help="Comma-separated edge types to prioritize when trimming the subgraph",
    )
    parser.add_argument("--save-answer-json", type=Path, help="Path to write the structured answer JSON")
    args = parser.parse_args()

    if args.print_answer_schema:
        print(json.dumps(answer_payload_schema(), indent=2, ensure_ascii=False))
        return

    repo_root = args.repo
    repo_sha = git_sha(repo_root)
    intent = infer_intent(args.query)
    effective_depth = args.depth
    if args.auto_depth:
        effective_depth = infer_depth(args.query, base=args.depth)
    store = InMemoryGraphStore()
    load_stats = None
    if args.graph_json and args.graph_json.exists():
        data = json.loads(args.graph_json.read_text())
        if isinstance(data, dict) and "graph" in data:
            graph_data = data["graph"]
            import_repo_sha = data.get("repo_sha")
            if repo_sha and import_repo_sha and repo_sha != import_repo_sha:
                print(f"Warning: repo SHA mismatch (cache {import_repo_sha} vs repo {repo_sha}); using import anyway.")
            try:
                load_stats = store.load(
                    graph_data,
                    strict=args.strict_graph_load,
                    drop_dangling_edges=args.drop_dangling_edges,
                )
            except ValueError as exc:
                print(str(exc))
                raise SystemExit(1) from exc
        else:
            try:
                load_stats = store.load(
                    data,
                    strict=args.strict_graph_load,
                    drop_dangling_edges=args.drop_dangling_edges,
                )
            except ValueError as exc:
                print(str(exc))
                raise SystemExit(1) from exc
        if args.show_graph_load:
            print(f"Graph load stats: {load_stats}")
    else:
        ingestor = RepoIngestor(repo_root, graph_store=store)
        ingestor.ingest()
        if args.export_graph:
            args.export_graph.write_text(json.dumps({"repo_sha": repo_sha, "graph": store.dump()}, indent=2))

    # Default embedder: sentence-transformers; override with LM Studio if requested and available
    embedder: Embedder = SentenceTransformersEmbedder()
    if args.use_lmstudio:
        try:
            embedder = OpenAICompatEmbedder(model="text-embedding-nomic-embed-text-v1.5", base_url=args.base_url)
        except Exception:
            # fall back silently to sentence-transformers if LM Studio is unavailable
            embedder = embedder

    nodes = store.iter_nodes()

    # Embedding cache load/save (validated by repo SHA)
    embeddings: tuple[list[str], np.ndarray] | None = None
    if args.emb_cache:
        cache = EmbeddingCache(args.emb_cache)
        loaded = cache.load()
        if loaded:
            ids, vecs, meta = loaded
            if (meta.repo_sha is None or repo_sha is None or meta.repo_sha == repo_sha) and vecs.shape[0] == len(ids):
                embeddings = (ids, vecs)

    if embeddings:
        ids, vecs = embeddings
        # ensure ids align with store nodes; if mismatch, rebuild
        node_ids = {n.id for n in nodes}
        if set(ids) != node_ids:
            embeddings = None

    if embeddings is None:
        ids, vecs = embed_nodes(nodes, embedder)
        embeddings = (ids, vecs)
        if args.emb_cache and args.save_emb_cache:
            cache = EmbeddingCache(args.emb_cache)
            model_name = getattr(embedder, "_model", "embedder")
            cache.save(ids, vecs, embedder=embedder.__class__.__name__, model=model_name, repo_sha=repo_sha)

    ids, vecs = embeddings
    vector_store = build_vector_store(nodes, ids, vecs)
    bm25_index = BM25Index(nodes)

    simple = SimpleGraphRetriever(store, depth=effective_depth)
    lexical = BM25Retriever(store, bm25_index, depth=effective_depth)
    hybrid = HybridRetriever(
        store,
        vector_store,
        embedder,
        lexical_index=bm25_index,
        vector_weight=args.vector_weight,
        lexical_weight=args.lexical_weight,
        depth=effective_depth,
    )
    ensemble = EnsembleRetriever(
        [("lexical", lexical), ("graph", simple), ("hybrid", hybrid)],
        per_retriever_k=max(args.k, 10),
        edge_policy="both_in",
    )
    router = RoutingRetriever(
        routes={"lexical": lexical, "graph": simple, "hybrid": hybrid, "ensemble": ensemble},
        classifier=SimpleQueryClassifier(),
        default_strategy="hybrid",
        fallback=ensemble,
    )

    if args.strategy == "routing":
        retriever = router
    elif args.strategy == "ensemble":
        retriever = ensemble
    elif args.strategy == "lexical":
        retriever = lexical
    elif args.strategy == "graph":
        retriever = simple
    else:
        retriever = hybrid

    if not args.no_rerank:
        retriever = RerankingRetriever(
            retriever,
            embedder,
            min_score=args.min_score,
            max_candidates=max(args.k * 4, 40),
        )

    if args.max_nodes is not None or args.max_edges is not None or args.edge_priority:
        edge_priority = [p.strip() for p in args.edge_priority.split(",") if p.strip()]
        budget = SubgraphBudget(
            max_nodes=args.max_nodes,
            max_edges=args.max_edges,
            edge_type_priority=edge_priority or SubgraphBudget().edge_type_priority,
        )
        retriever = BudgetedRetriever(retriever, budget)

    result = retriever.retrieve(args.query, k=args.k)
    meta = result.metadata or {}
    score_map = meta.get("rerank_scores") or meta.get("scores") or {}
    vector_scores = meta.get("vector_scores") or {}
    vector_hits = [node_id for node_id, _ in sorted(vector_scores.items(), key=lambda item: item[1], reverse=True)]

    nodes_json = attach_scores(result.nodes, score_map)
    edges_json = [e.model_dump(mode="json") for e in result.edges]

    # Also perform lexical-ish graph search as a sanity check
    graph_result = simple.retrieve(args.query, k=10)

    evidence_bundle = build_evidence_bundle(
        result,
        max_items=args.max_evidence,
        max_per_section=args.max_per_section,
        include_relations=True,
        include_relation_details=True,
    )
    if args.no_intent_paragraphs:
        evidence_paragraphs = build_evidence_paragraphs(result)
    else:
        evidence_paragraphs = build_evidence_paragraphs_for_intent(result, intent)
    required_sections = [
        normalize_section_name(section)
        for section in args.require_sections.split(",")
        if section.strip()
    ]
    if not required_sections and not args.no_auto_require_sections:
        required_sections = infer_required_sections(args.query)
    gate = EvidenceGate(
        min_items=args.min_evidence_items,
        required_sections=required_sections or None,
        min_score=args.min_evidence_score,
        require_provenance=not args.allow_missing_provenance,
    )
    assessment = gate.assess(evidence_bundle)
    relation_summary = evidence_bundle.relation_summary
    relation_details = evidence_bundle.relation_details
    answer_scaffold = build_answer_scaffold(
        args.query,
        evidence_bundle,
        assessment,
        intent=intent,
        auto_filter_sections=args.auto_slim_scaffold,
    )
    answer_payload = None
    if not args.no_answer_payload:
        answer_payload = build_answer_payload(args.query, evidence_bundle, assessment, intent=intent)
    answer_lint = None
    if args.lint_answer and answer_payload is not None:
        answer_lint = lint_answer_payload(
            answer_payload,
            require_locations=args.lint_require_locations,
        )
        if args.lint_strict and answer_lint.status == "fail":
            print(json.dumps(answer_lint.to_dict(), indent=2, ensure_ascii=False))
            raise SystemExit(1)
    output = {
        "query": args.query,
        "strategy": args.strategy,
        "vector_hits": vector_hits,
        "nodes": nodes_json,
        "edges": edges_json,
        "effective_depth": effective_depth,
        "graph_nodes": [n.model_dump(mode="json") for n in graph_result.nodes],
        "evidence_status": assessment.status,
        "repo_sha": repo_sha,
        "refusal": assessment.status == "insufficient",
        "relation_summary": relation_summary,
        "relation_details": relation_details,
        "evidence_bundle": evidence_bundle.to_dict(),
        "evidence_paragraphs": [asdict(paragraph) for paragraph in evidence_paragraphs],
        "evidence_assessment": assessment.to_dict(),
        "intent": {"required_sections": intent.require_sections, "hints": intent.hints},
        "answer_scaffold": answer_scaffold.to_dict(),
        "answer_payload": answer_payload.model_dump(mode="json") if answer_payload else None,
        "answer_lint": answer_lint.to_dict() if answer_lint else None,
        "retrieval_metadata": meta,
    }
    print(json.dumps(output, indent=2, ensure_ascii=False))
    if args.save_answer_json:
        args.save_answer_json.write_text(json.dumps(output, indent=2, ensure_ascii=False))

    # Human-readable evidence summary
    kept = nodes_json
    if assessment.status != "ok":
        reason_text = ", ".join(assessment.reasons) if assessment.reasons else "unspecified"
        print(f"\nEvidence insufficient ({reason_text}).")
        if args.strict:
            raise SystemExit(1)
    if not kept:
        print("\nNo evidence found. (Try increasing --k or lowering --min-score.)")
        if args.strict:
            raise SystemExit(1)
        return

    print("\nTop evidence (retrieved subgraph):")
    for node in kept[: min(args.max_evidence, len(kept))]:
        props = node.get("properties", {})
        prov = node.get("provenance", {})
        path = prov.get("source_id", props.get("path", ""))
        span = prov.get("source_chunk", "")
        name = props.get("name", node.get("id"))
        snippet = props.get("snippet", "") or props.get("text", "")
        snippet = snippet.replace("\n", " ")[:200]
        score = node.get("score")
        score_str = f" score={score:.3f}" if score is not None else ""
        print(f"- {node.get('type')} {name} @ {path}:{span}{score_str} | {snippet}")

    if not args.no_sectioned_evidence:
        print("\nEvidence by section:")
        for line in render_evidence_bundle(evidence_bundle, show_scores=True):
            print(line)

    if not args.no_evidence_paragraphs:
        print("\nEvidence paragraphs:")
        for line in render_evidence_paragraphs(evidence_paragraphs, show_scores=True):
            print(line)

    # Structured answer (template without LLM): surface top definitions and locations
    direct_answer = []
    for node in kept[:3]:
        props = node.get("properties", {})
        prov = node.get("provenance", {})
        path = prov.get("source_id", props.get("path", ""))
        span = prov.get("source_chunk", "")
        score = node.get("score")
        score_str = f" (score={score:.3f})" if score is not None else ""
        direct_answer.append(f"{props.get('name', node.get('id'))} in {path}:{span}{score_str}")
    print("\nAnswer (evidence-based):")
    if direct_answer:
        for line in direct_answer:
            print(f"- {line}")
    else:
        print("- Insufficient evidence.")

    if not args.no_answer_scaffold:
        print("\nAnswer scaffold:")
        for line in render_answer_scaffold(answer_scaffold):
            print(line)

    # Show relation evidence if present
    if relation_details:
        print("\nRelations:")
        for rtype, descs in relation_details.items():
            for desc in descs[: min(5, len(descs))]:
                print(f"- {desc}")


if __name__ == "__main__":
    main()
