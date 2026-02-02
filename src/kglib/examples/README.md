# kglib Examples — Textbook Walkthrough

This guide teaches you how each example works, what concepts it covers, and how to run and modify it. Read it top‑to‑bottom once; then jump to the example you need.

---

## 1) Prerequisites and environment
- Clone and enter the repo, activate your virtualenv, then install the library in editable mode:
  - `pip install -e .`
- Optional feature extras:
  - spaCy NER (better entity extraction): `pip install 'kglib[spacy]'` then `python -m spacy download en_core_web_sm`
  - Evaluation stack (Ragas + datasets + openai client): `pip install 'kglib[eval]'`
- LM Studio (or any OpenAI‑compatible server) must listen at `http://localhost:1234/v1` when running the LM-dependent examples. Load:
  - Chat model: `mistralai/ministral-3-14b-reasoning`
  - Embedding model: `text-embedding-nomic-embed-text-v1.5`
- Quick server self‑tests:
  - Embeddings: `curl -s http://127.0.0.1:1234/v1/embeddings -H 'Content-Type: application/json' -d '{"model":"text-embedding-nomic-embed-text-v1.5","input":"ping"}'`
  - Chat: `curl -s http://127.0.0.1:1234/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"mistralai/ministral-3-14b-reasoning","messages":[{"role":"user","content":"hi"}]}'`

---

## 2) Core building blocks (used by all examples)
- **Parser**: reads raw files into `DocumentChunk` objects with text + metadata.
- **Extractor(s)**: turn chunks into entity and relation mentions.
  - Rule/regex variants for structure; spaCy NER for people/places/etc.; LLMRelationExtractor for schema‑free relations via LM Studio.
- **Linker**: deduplicates near-identical mentions (`SimpleFuzzyLinker`).
- **Pipeline**: `IngestPipeline` stitches parser → extractor(s) → linker → validation → storage.
- **Store**: `InMemoryGraphStore` (NetworkX) holds nodes/edges and supports neighborhood + substring search.
- **Retriever**: `SimpleGraphRetriever` fetches nodes/edges around a text query.
- **Embedders**: `OpenAICompatEmbedder` calls LM Studio embeddings for semantic search.

Understanding these pieces lets you swap components (e.g., a different linker or store) or extend to your own data.

**Ingest/Retrieval flow (applies to every example)**

```mermaid
flowchart LR
  A[Raw text files] --> B["Parser"]
  B --> C["Extractor(s)<br/>spaCy + rules + optional LLM"]
  C --> D["Linker<br/>merge duplicates"]
  D --> E{"Validation"}
  E --> F["InMemoryGraphStore"]
  F --> G["Keyword Retriever"]
  F --> H["Embedding Index<br/>(OpenAICompatEmbedder)"]
  G & H --> I["Answers / Subgraphs"]
```

---

## 3) Space domain

### 3.1 `space_missions` — build a mission graph + hybrid search
- Data: `examples/data/space/space_brief.txt` (short facts about Artemis, Gateway, Starship, etc.).
- Run: `python -m kglib.examples.space_missions`
- Flow:
  1. Parse the briefing into one chunk.
  2. Extract entities:
     - spaCy NER if installed.
     - Rule hints (`domain_relation_seed`) add domain edges (PART_OF, PARTNERS_WITH, SUPPORTS) and generic capitalized entities.
  3. Link duplicates (e.g., “Gateway” variants).
  4. Store nodes/edges in memory.
  5. Keyword retrieval: substring search around “Gateway” and “Artemis”.
  6. Hybrid semantic search (optional): embed every node name via LM Studio embeddings, cosine‑rank against the query, then show the 1‑hop subgraph of the top hits. Falls back gracefully if embeddings are unavailable.
- Modify & observe: edit `space_brief.txt` to add a new vehicle or partnership; rerun to see new edges.

### 3.2 `space_eval` — RAG quality check
- Data: `examples/data/space/golden_space_eval.json` (Q/A, contexts, ground truth).
- Run: `python -m kglib.examples.space_eval`
- Requirements: LM Studio chat + embeddings; `kglib[eval]`.
- What happens:
  1. Normalizes the legacy dataset fields for Ragas 0.4+ (stringifying lists, wrapping contexts).
  2. Creates OpenAI‑compatible clients pointing at LM Studio and passes them into Ragas (LLM + embeddings).
  3. Uses metrics: faithfulness, context_precision, context_recall; prints scores as JSON.
- Why JSON‑schema mode? LM Studio rejects `response_format: json_object`; we patch Ragas to request `json_schema`, which LM Studio accepts.
- Try this: change an answer in the JSON and re‑evaluate to see metrics drop.

**RAG evaluation dataflow**

```mermaid
flowchart LR
  D[golden_space_eval.json] --> N["Normalize rows"]
  N --> HF["HuggingFace Dataset"]
  HF --> C["OpenAI client @ localhost:1234/v1"]
  C --> L["llm_factory<br/>chat model"]
  C --> M["OpenAIEmbeddings<br/>embed model"]
  L & M --> Ragas["ragas.evaluate<br/>faithfulness + ctx precision + ctx recall"]
  Ragas --> O["Metrics JSON output"]
```

---

## 4) Incident domain

### 4.1 `real_world_incident` — rule-based incident graphs
- Data: `examples/data/incident/*.txt` (key:value notes about services, teams, incidents, policies).
- Run: `python -m kglib.examples.real_world_incident`
- Flow:
  1. Parse each note file.
  2. Extract entities/relations using deterministic rules:
     - Keys like `service`, `team`, `incident`, `policy`, `customer`, `depends on`, `owns`, `impacted`, `applies to`.
     - Heuristics label components (Service/Database/Component).
  3. Link duplicates, store graph, print node/edge counts.
  4. Retrieve around “Payments API” to show a small neighborhood.
- Experiment: add a new incident file or a new “depends on” line; rerun to watch the dependency edges change.

### 4.2 `real_world_incident_lmstudio` — LM-assisted extraction + hybrid search
- Data: same incident files.
- Run: `python -m kglib.examples.real_world_incident_lmstudio`
- Requirements: LM Studio chat + embeddings; spaCy optional (fallback to a simple capitalized‑token extractor).
- Flow:
  1. Connectivity check to `http://localhost:1234/v1`; exits with a clear message if unreachable.
  2. Extract entities with spaCy (if present) plus relations via LLMRelationExtractor hitting LM Studio.
  3. Link duplicates; store the graph.
  4. Embed every node name via LM Studio embeddings; perform vector search for “Payments API”.
  5. Merge vector hits with keyword retrieval and print node/edge IDs for the subgraph.
- Extension ideas: swap `chat_model`/`embed_model` strings for other LM Studio models; adjust `SimpleFuzzyLinker` threshold to control merging.

**Incident (LM Studio) hybrid retrieval**

```mermaid
flowchart LR
  F[Incident .txt files] --> P["PlainTextParser"]
  P --> X1["spaCy NER? yes/no"]
  P --> X2["LLMRelationExtractor<br/>LM Studio chat"]
  X1 & X2 --> Lk["SimpleFuzzyLinker"]
  Lk --> S["InMemoryGraphStore"]
  S --> Emb["OpenAICompatEmbedder<br/>LM Studio embeddings"]
  S --> KW["Keyword search<br/>SimpleGraphRetriever"]
  Emb --> V["Vector search"]
  V & KW --> J["Union of hits"]
  J --> Sub["1-hop subgraph + print nodes/edges"]
```

---

## 5) LLM-backed chunking

### 5.1 `llm_chunking` — model-based document chunking
- Data: `src/kglib/examples/data/incident/incident_report.txt`
- Run: `python -m kglib.examples.llm_chunking`
- Requirements: LM Studio chat model (OpenAI‑compatible server).
- Notes: ModelParser requires `allow_llm=true`. Redaction is enabled by default; set `redact=false` to disable.
- External endpoints: set `data_boundary=external` or `allow_external=true` in the parser config.
- Redaction rules: supply a `redaction` object in the parser config; see `schemas/redaction_config.schema.json`.
- **Schema pinning**: use `kg llm-schemas --pretty` to see schema hashes and set `structured_schema_hash` in your parser/extractor configs to enforce compatibility.
  - Example: `kg llm-pin --config src/kglib/examples/data/parser/model_parser_config.json --spec chunking_v1`
  - For relation extraction: use `--llm-schema-hash` in CLI flows (or set `structured_schema_hash` on `LLMRelationExtractor`).
- **Schema linting**: `kg lint-graph --graph-json repo_graph.json --check-llm-schemas --pretty` will warn if stored schema hashes drift from current specs.
- Use `--strict-llm-schemas` to fail the lint when hashes drift (useful in CI).
- Use `--strict-missing-llm-schemas` to fail when schema hashes are missing, and `--llm-schema-details` to include exact ids.
- Quick schema audit: `kg schema-check --graph-json repo_graph.json --pretty`
- Telemetry budgets: `kg ingest --telemetry-summary --schema-mismatch-budget 0` will fail if any schema mismatches are observed.
- Graph lint budgets (CI): `kg quality --graph-json repo_graph.json --check-llm-schemas --llm-schema-mismatch-budget 0`
- Brief schema summary: `kg ingest --telemetry-brief --source ./docs`
- Schema health line: `kg ingest --telemetry-health --source ./docs`
- Telemetry config file: `kg ingest --telemetry-config telemetry.json --source ./docs`
- Quality budget config: `kg quality --graph-json repo_graph.json --check-llm-schemas --telemetry-config telemetry.json`
- Env override: set `KGLIB_TELEMETRY_CONFIG=telemetry.json` to apply defaults across commands.
- Telemetry log summary: `kg telemetry-summary --telemetry-log ingest.jsonl --pretty`
- Compact summary: `kg telemetry-summary --telemetry-log ingest.jsonl --compact`
- Multiple logs: `kg telemetry-summary --telemetry-logs run1.jsonl,run2.jsonl --compact`
- Globbed logs: `kg telemetry-summary --telemetry-glob 'logs/*.jsonl' --compact`
- Badge output: `kg telemetry-summary --telemetry-log ingest.jsonl --badge`
- Flow:
  1. Use `ModelParser` to chunk the document via the LLM.
  2. Extract relations via `LLMRelationExtractor`.
  3. Store chunk nodes + edges for exact recall.
- Config: see `src/kglib/examples/data/parser/model_parser_config.json` for a template (set `allow_llm=true` to opt in).

---

## 6) High-quality repo search

### 6.1 `high_quality_repo_search` — multi-language repo ingest + hybrid search (Memgraph)
- Data: any repo (Java, SQL, docs, configs).
- Run (Memgraph + LM Studio embeddings):
  - `python -m kglib.examples.high_quality_repo_search --repo /path/to/repo --store memgraph --use-lmstudio-relations --embedder lmstudio --query "where is the auth filter?"`
- Run (local embeddings):
  - `python -m kglib.examples.high_quality_repo_search --repo /path/to/repo --embedder sentence-transformers --query "transaction boundaries"`
- Requirements:
  - Memgraph adapter: `pip install 'kglib[memgraph]'` (optional if using `--store memory`)
  - Embeddings: `pip install 'kglib[embeddings]'` or use LM Studio/ollama embedders
  - LLM relations (optional): LM Studio running at `http://localhost:1234/v1`
- Flow:
  1. Parse files with the `text` (default) or `model` parser (use `--parser model --allow-llm-parser --parser-config src/kglib/examples/data/parser/code_chunker_config.json` for code-aware chunking).
  2. Extract relations via LM Studio (optional) + spaCy if installed.
  3. Store nodes/edges in Memgraph (or memory).
  4. Build BM25 + vector index over chunk nodes, run hybrid retrieval, optionally rerank.
- Why it's high quality: LLM chunking + hybrid retrieval makes recall and precision significantly better than graph-only substring search.

---

## 7) Meta repo Q&A

### 7.1 `meta_repo_qna` — query this repo with hybrid retrieval
- Data: this repo (AST symbols + Markdown docs).
- Run: `python -m kglib.examples.meta_repo_qna "Where is the ingest pipeline implemented?"`
- Strategy options:
  - `--strategy hybrid` (default): vector + BM25 with graph expansion.
  - `--strategy lexical`: BM25 only.
  - `--strategy graph`: substring + graph expansion.
  - `--strategy ensemble`: RRF fusion over multiple retrievers.
  - `--strategy routing`: heuristic router that picks a strategy by query type.
- Useful flags:
  - `--emb-cache cache_emb.npz --save-emb-cache` to speed up repeated runs.
  - `--no-rerank` to disable embedding-based reranking.
  - `--vector-weight` / `--lexical-weight` to tune hybrid mixing.
- Try this: compare `--strategy lexical` vs `--strategy hybrid` on code-location queries.

---

## 8) Troubleshooting checklist
- **LM Studio connection errors**: ensure the server is running on port 1234; rerun the curl smoke tests; adjust `base_url` if you changed the port.
- **spaCy missing**: install `kglib[spacy]` and download `en_core_web_sm`, or let the examples fall back to lightweight extraction.
- **Ragas 400 about `response_format`**: already patched in this repo’s `kglib.eval.ragas_eval`; make sure you’re running the in‑repo code (not a globally installed kglib).
- **Empty or weird graphs**: check your input files; rule-based extractors only understand the key names shown above.

---

## 9) Quick reference commands
- Space graph + hybrid search: `python -m kglib.examples.space_missions`
- Space RAG eval: `python -m kglib.examples.space_eval`
- Incident rules: `python -m kglib.examples.real_world_incident`
- Incident with LM Studio + embeddings: `python -m kglib.examples.real_world_incident_lmstudio`
- LLM chunking: `python -m kglib.examples.llm_chunking`
- High-quality repo search: `python -m kglib.examples.high_quality_repo_search --repo /path/to/repo --query "transaction boundaries"`
- Meta repo Q&A: `python -m kglib.examples.meta_repo_qna "Where is the ingest pipeline implemented?"`

Tweak the data, rerun, and observe how the graphs and metrics react—that’s the fastest way to internalize the pipeline. 
