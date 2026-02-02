# Knowledge Graph Library Tooling (Jan 2026)

## 1) Purpose
This document defines the recommended Python libraries, tooling, and integration patterns to build a production-grade knowledge graph (KG) library for agentic systems. It complements `KG_SPEC.md` by focusing on the concrete software stack and how teams should assemble it into a reusable library.

## 2) Design Goals
- **Backend-agnostic**: support multiple graph databases and RDF stores via adapters.
- **Composable**: clean interfaces for ingestion, storage, retrieval, and orchestration.
- **Provenance-first**: every edge and retrieval result should track source metadata.
- **Hybrid retrieval**: combine graph traversal with vector + lexical search.
- **Agent-ready**: expose retrievers as tools for agentic workflows.
- **Enterprise-ready**: RBAC, audit, and policy enforcement hooks.

## 3) Compatibility Targets
- **Python**: 3.12+ recommended (3.13 supported where dependencies allow).
- **OS**: Linux/macOS primary; Windows supported where upstream drivers allow.
- **Packaging**: `pyproject.toml` with optional extras for backends.
- **Type safety**: `pydantic` models and static typing for tool contracts.

## 4) Core Library Architecture
Recommended modules (separate Python packages or namespaces):
- `kg_core`: entity/edge models, provenance, schema definitions, serialization.
- `kg_ingest`: data connectors, document parsing, extraction, and linking.
- `kg_store`: graph store adapters (Neo4j, Memgraph, RDF, etc.).
- `kg_vector`: embedding + vector index adapters (FAISS, Qdrant, Milvus).
- `kg_retrieval`: GraphRAG + hybrid retrievers, query planning.
- `kg_orchestration`: agent tools, tool registry, execution policies.
- `kg_eval`: evaluation harness, tracing hooks, test fixtures.

## 5) Required Interfaces (Minimum Contracts)
Define stable interfaces to avoid lock-in:
- **GraphStore**: `upsert_node`, `upsert_edge`, `query`, `neighbors`, `subgraph`.
- **VectorStore**: `upsert`, `query`, `delete`, `metadata_filter`.
- **DocumentStore**: `add`, `get`, `search` (optional for lexical retrieval).
- **Retriever**: `retrieve(query, strategy, k, filters)` returns citations.
- **EntityLinker**: `link(mentions, candidates)`.
- **IngestPipeline**: `extract -> link -> validate -> write`.
- **PolicyEngine**: `check_read`, `check_write`, `redact`.

## 6) Recommended Libraries by Layer

### 6.1 Graph Storage Backends
Use as optional extras; do not hard-depend in core.
- **Neo4j** (Cypher, ACID, RBAC). Recommended for operational KGs.
- **Memgraph** (Cypher, vector search, algorithms). Strong for GraphRAG pipelines.
- **Amazon Neptune** (Gremlin, SPARQL, openCypher).
- **ArangoDB** (multi-model with graph + search).
- **TigerGraph**, **JanusGraph**, **TypeDB** (specialized deployments).

### 6.2 RDF and Ontology
- **RDFLib** for RDF parsing/serialization and SPARQL.
- **pySHACL** for SHACL constraint validation.
- **Owlready2** for OWL ontology management.
- **LinkML** for schema definition and code generation.

### 6.3 In-Memory Graph Analytics
- **NetworkX** for general-purpose graph operations.
- **python-igraph** or **rustworkx** for large/fast analytics.
- **graph-tool** if C++/Boost performance is needed.

### 6.4 Ingestion and Extraction
- **unstructured** for document parsing (PDFs, DOCX, HTML, email).
- **tika** or **Tikara** for deep file format support.
- **spaCy** for NER and linguistic pipelines.
- **Transformers** for domain-specific extraction and relation models.
- **Polars** + **DuckDB** for fast tabular ingest.

### 6.5 Entity Resolution and Linking
- **Splink** for scalable probabilistic entity resolution.
- **Dedupe** for ML-based de-duplication.
- **RapidFuzz** for string similarity.

### 6.6 Vector and Lexical Retrieval
- **FAISS** for local vector indexing.
- **Milvus**, **Qdrant**, **Weaviate**, **Pinecone** for managed vector search.
- **OpenSearch** or **Elasticsearch** for BM25 lexical retrieval.

### 6.7 Graph ML and Embeddings
- **PyKEEN** for KG embeddings and link prediction.
- **AmpliGraph**, **OpenKE**, **LibKGE**, **pykg2vec** for KGE alternatives.
- **PyTorch Geometric (PyG)** or **DGL** for GNN workflows.

### 6.8 Orchestration and GraphRAG
- **Neo4j GraphRAG Python** package for graph + vector retrieval pipelines.
- **LlamaIndex** KnowledgeGraphIndex / PropertyGraphIndex.
- **LangGraph** for stateful, multi-agent orchestration.
- **Haystack** for modular retriever pipelines.

### 6.9 Observability and Evaluation
- **OpenTelemetry** for tracing and metrics.
- **OpenInference** or **Phoenix** for LLM/RAG observability.
- **Ragas**, **TruLens**, **DeepEval** for evaluation harnesses.

## 7) Dependency Strategy
- Keep `kg_core` free of heavy third-party dependencies.
- Put each backend into an extra: `kg-neo4j`, `kg-memgraph`, `kg-rdf`, `kg-qdrant`.
- Avoid transitive conflicts by pinning in `constraints.txt`.
- Provide a `minimal` extra for lightweight deployments.

## 8) Security, Governance, and Compliance Hooks
- **RBAC**: adapter-level enforcement for graph stores that support it.
- **Data classification**: label sensitive nodes/edges; apply policy filters.
- **Audit logging**: all reads/writes tracked with actor + timestamp.
- **Redaction**: optional pre-response masking for PII/PHI.

Implementation note (kglib): `kglib.policy` provides a `PolicyEngine` interface plus `PolicyEnforcedGraphStore` and
`PolicyEnforcedRetriever` wrappers for read/write gating and redaction. A `PropertyPolicyEngine` is included for
classification-based filtering and property-level redaction.
CLI note (kglib): `kg retrieve` accepts `--policy-config` (JSON) or inline flags to apply policy filters/redaction.

## 9) Performance Guidance
- Cache embeddings and subgraph expansions.
- Use hybrid retrieval (vector + graph) for high recall.
- Precompute graph analytics (PageRank, communities) for fast retrieval.
- Use async pipelines to parallelize ingestion and retrieval.

## 10) Deliverables for the Library
- **Core API**: simple, typed interfaces with stable contracts.
- **Adapters**: graph DBs, vector stores, document stores.
- **GraphRAG utilities**: query classification, subgraph assembly.
- **Evaluation suite**: golden sets, unit tests, and RAG evals.
- **Examples**: reference pipelines for GraphRAG, hybrid RAG, KAG.

## 11) Verification Checklist (Before Release)
- Backend adapters tested against their target versions.
- End-to-end GraphRAG and hybrid RAG pipelines validated.
- Ontology constraints enforced via SHACL or schema rules.
- Provenance captured on all edges and retrieval outputs.
- Evaluation suite passes on real sample datasets.

## 12) Practical Workflows (kglib)
These are forward-looking workflows that keep graphs healthy and make CI actionable.

### 12.1 Export → Lint → Retrieve
1) Export a repo graph:
   - `kg ingest-repo --repo <path> --export repo_graph.json`
2) Lint graph quality (schema + provenance):
   - `kg lint-graph --graph-json repo_graph.json --schema-json src/kglib/examples/data/schema/basic_schema.json --strict`
3) Retrieve with strict load and no dangling edges:
   - `kg retrieve --query "<text>" --graph-json repo_graph.json --strict-graph-load --drop-dangling-edges`

### 12.2 Sample Assets
- Sample schema: `src/kglib/examples/data/schema/basic_schema.json`
- Sample graph: `src/kglib/examples/data/graph/sample_graph.json`

### 12.3 Quality Gate (local + CI)
Run a single command locally:
- `kg quality --pytest --with-ruff --with-mypy`

CI runs the default `kg quality --pytest` job plus graph lint with the sample schema/graph.

---

This document is intended to stay current. Re-validate versions and compatibility quarterly.
