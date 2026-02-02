# Spec: Agentic KG Tooling 2026 (Post-Aug-2025 Evidence)

## Purpose
Define a forward-looking, evidence-backed plan for high-quality agentic knowledge graph (KG) tooling.
This spec is grounded in sources dated **August 1, 2025 or later**, per project guidance.

## Scope
- Agentic retrieval pipelines that combine knowledge graphs, text, and vector search.
- Tooling patterns that maximize retrieval precision and answer quality for agentic systems.
- Practical implementation guidance for kglib.

## Non-Goals
- Building a full LLM platform or model hosting stack.
- Replacing existing graph stores or vector DBs.
- Rewriting ingestion entirely; we extend and modularize it.

## Key Findings (Post-Aug-2025)
1) **Multi-strategy, iterative retrieval wins.** BYOKG-RAG reports a +4.5 percentage point gain over the second-best graph retrieval method across five benchmarks, and shows better generalization to custom KGs. (Source: `https://aclanthology.org/2025.emnlp-main.1417/`)
2) **Noise can *hurt* more than help.** GraphRAG-FI reports that GraphRAG *degrades* performance in 16.89% of cases (when LLM-only was correct), while only rectifying 45.64% of previously incorrect answers - strong evidence that filtering and integration are mandatory. (Source: `https://aclanthology.org/2025.emnlp-main.1293.pdf`)
3) **Modular multi-hop retrieval reaches higher absolute metrics.** GraphTrace reports MRR 0.4477, MAP 0.1906, Hit@10 0.8127 on a 267 Q/A dataset, with low variance (std < 0.015). (Source: `https://www.mdpi.com/2073-431X/14/9/382`)
4) **Query enrichment yields consistent gains.** KG-CQR improves mAP by ~4-6% and Recall@25 by ~2-3% on RAGBench and MultiHop-RAG. (Source: `https://aclanthology.org/2025.emnlp-main.824/`)
5) **Agent outcomes improve with KG-driven retrieval.** KG-RAG reports 75.8% success rate (+8.9% over AutoDroid), 84.6% decision accuracy (+8.1%), and fewer steps (4.5 -> 4.1). (Source: `https://aclanthology.org/2025.emnlp-main.274/`)
6) **Efficiency + transferability are achievable.** KG-R1 reports 300-370 tokens per query vs 520-650 baselines, ~6.4s latency, 3.7 samples/s throughput, and F1/Hits@1 up to 64.0/68.3 and 67.2/72.1 across five datasets. (Source: `https://www.emergentmind.com/papers/2509.26383`)
7) **Tooling is moving to retrievers-as-tools + server-side agent loops.** Neo4j's ToolsRetriever exposes retrievers as tools for LLM selection, while MCP now supports sampling with tools, server-side agent loops, and parallel tool calls. (Sources: `https://neo4j.com/blog/developer/introducing-toolsretriever-graphrag-python-package/`, `https://blog.modelcontextprotocol.io/posts/2025-11-25-first-mcp-anniversary/`)

## Why "Good" Isn't Enough (Failure Modes With Numbers)
- **GraphRAG can mislead.** In GraphRAG-FI, 16.89% of cases got worse with GraphRAG than LLM-only, highlighting the need for aggressive filtering and integration. (Source: `https://aclanthology.org/2025.emnlp-main.1293.pdf`)
- **Multi-hop retrieval needs explicit structure.** GraphTrace's modular pipeline reaches MRR 0.4477 and MAP 0.1906, far above baseline MAP 0.0873-0.1136 (Naive RAG vs Naive RAG + Subquery). "Good" systems that skip modularity will plateau lower. (Source: `https://www.mdpi.com/2073-431X/14/9/382`)
- **Query enrichment is measurable.** KG-CQR shows 4-6% mAP gains and 2-3% Recall@25 improvements; ignoring query enrichment leaves performance on the table. (Source: `https://aclanthology.org/2025.emnlp-main.824/`)
- **Agent outcomes are at stake.** KG-RAG shows meaningful gains in *actual agent tasks*, not just QA - 75.8% SR and 84.6% decision accuracy - setting a real bar for "incredible." (Source: `https://aclanthology.org/2025.emnlp-main.274/`)
- **Cost is part of quality.** KG-R1 demonstrates that agentic KG retrieval can be both *better* and *cheaper* (300-370 tokens/query, 6.4s latency, 3.7 samples/s). (Source: `https://openreview.net/pdf/953d304915dcf247a204154fb7801e2211f9c332.pdf`)

## "Good" vs "Incredible" (Quantitative Bar)
The numbers below are anchored in post-Aug-2025 evidence and define the gap between "good enough" and "incredible."

| Dimension | Good (Baseline Bar) | Incredible (Target Bar) | Evidence Anchor |
|---|---|---|---|
| **Multi-hop retrieval** | MAP ~0.11, MRR ~0.33 | **MRR >= 0.4477, MAP >= 0.1906, Hit@10 >= 0.8127**, std < 0.015 | GraphTrace reported MRR 0.4477, MAP 0.1906, Hit@10 0.8127 with low variance; Naive RAG MAP ~0.0873-0.1136. (Source: `https://www.mdpi.com/2073-431X/14/9/382`) |
| **Noise sensitivity** | <= 10% degradation vs LLM-only | **<= 5% degradation**, **>= 50% rectification** of previously incorrect answers | GraphRAG-FI reports 16.89% degradations and 45.64% rectification. (Source: `https://aclanthology.org/2025.emnlp-main.1293.pdf`) |
| **Query enrichment gains** | Recall@25 +2-3% | **mAP +4-6% and Recall@25 +2-3%** | KG-CQR's reported improvements on RAGBench/MultiHop-RAG. (Source: `https://aclanthology.org/2025.emnlp-main.824/`) |
| **Agent task success** | SR >= 70%, accuracy >= 80% | **SR >= 75.8%, accuracy >= 84.6%, steps <= 4.1** | KG-RAG reports 75.8% SR, 84.6% accuracy, steps 4.5->4.1. (Source: `https://aclanthology.org/2025.emnlp-main.274/`) |
| **Efficiency** | 500-650 tokens/query | **300-370 tokens/query**, ~6.4s latency, 3.7 samples/s | KG-R1 efficiency and throughput metrics. (Source: `https://openreview.net/pdf/953d304915dcf247a204154fb7801e2211f9c332.pdf`) |
| **Tooling capability** | Single retriever + static pipeline | **Retrievers-as-tools + server-side agent loops + parallel tool calls** | Neo4j ToolsRetriever and MCP sampling spec. (Sources: `https://neo4j.com/blog/developer/introducing-toolsretriever-graphrag-python-package/`, `https://modelcontextprotocol.io/specification/2025-11-25/client/sampling`) |

## Evidenced "How": Mechanisms That Produce "Incredible"

### A) Multi-strategy retrieval + iterative refinement (BYOKG-RAG)
**Why this matters:** Single-strategy graph traversal is brittle for custom KGs; multi-strategy retrieval plus iteration consistently improves hit rates. (Source: `https://aclanthology.org/2025.emnlp-main.1417.pdf`)

**How it works (evidenced):**
1) **Generate graph artifacts with an LLM** (entities, paths, queries). (Source: `https://aclanthology.org/2025.emnlp-main.1417.pdf`)
2) **Link artifacts to the KG and retrieve context with multiple tools** (scoring-based, agentic traversal, graph query). (Source: `https://aclanthology.org/2025.emnlp-main.1417.pdf`)
3) **Iterate:** feed retrieved context back to the LLM so it refines artifacts; repeat until no new information (self-termination). (Source: `https://aclanthology.org/2025.emnlp-main.1417.pdf`)

**Measured impact:** Refinement improves retrieval effectiveness (e.g., Graph-Query 55.3 -> 64.9; Path Retrieval 75.2 -> 80.2; Graph Reranker 63.0 -> 68.8). (Source: `https://aclanthology.org/2025.emnlp-main.1417.pdf`)

**kglib mapping (explicit steps):**
- Implement an artifact generator that emits `<entities>`, `<paths>`, and `<opencypher>` blocks.
- Add a retrieval toolkit that runs multiple strategies in parallel (scoring, BFS/agentic, graph query).
- Add a refinement loop with early-stop when no new entities or paths are discovered.

### B) Filter then integrate (GraphRAG-FI)
**Why this matters:** GraphRAG can **degrade** performance in 16.89% of cases and only fixes 45.64% of LLM errors, so raw retrieval is unsafe. (Source: `https://aclanthology.org/2025.emnlp-main.1293.pdf`)

**How it works (evidenced):**
1) **Two-stage filtering** to remove noisy or misleading KG context before generation. (Source: `https://aclanthology.org/2025.emnlp-main.1293.pdf`)
2) **Logits-based integration** to balance GraphRAG outputs with the LLM-only answer (avoid over-reliance on retrieval). (Source: `https://aclanthology.org/2025.emnlp-main.1293.pdf`)

**kglib mapping (explicit steps):**
- Stage 1 filter: drop low-relevance nodes/paths by similarity threshold.
- Stage 2 filter: drop paths that conflict with the highest-confidence LLM-only answer.
- Integration: compare LLM-only vs GraphRAG logits and select or blend by confidence margin.

### C) Modular multi-hop pipeline (GraphTrace)
**Why this matters:** GraphTrace's modular pipeline reaches MRR 0.4477, MAP 0.1906, Hit@10 0.8127 with std < 0.015, beating baseline RAG/GraphRAG. (Source: `https://www.mdpi.com/2073-431X/14/9/382`)

**How it works (evidenced):**
1) **Entity extraction**
2) **Path finding**
3) **Query decomposition**
4) **Semantic path ranking**
5) **Context aggregation**  
These five modules are explicitly described as the GraphTrace pipeline. (Source: `https://www.mdpi.com/2073-431X/14/9/382`)

**kglib mapping (explicit steps):**
- Add a query decomposition module (LLM or rules) before graph traversal.
- Rank candidate paths with semantic similarity instead of hop count alone.
- Aggregate only top-ranked paths into the final context.

### D) Query enrichment via structured relations (KG-CQR)
**Why this matters:** KG-CQR improves retrieval by **4-6% mAP** and **2-3% Recall@25**, directly moving "good" to "incredible." (Source: `https://aclanthology.org/2025.emnlp-main.824/`)

**How it works (evidenced):**
1) **Subgraph extraction** to identify relevant triples.
2) **Subgraph completion** to infer missing triples.
3) **Contextual generation** to produce enriched query contexts.  
KG-CQR explicitly uses structured relation representations and a subgraph extraction -> completion -> contextual generation pipeline. (Source: `https://aclanthology.org/2025.emnlp-main.824.pdf`)

**kglib mapping (explicit steps):**
- Build a query-enrichment stage that writes a "contextualized query" before retrieval.
- Use KG completion or LLM-based inference for missing relations.
- Inject enriched context into vector + lexical retrieval inputs.

### E) Agent task quality (KG-RAG)
**Why this matters:** For real agent tasks, KG-RAG reports **75.8% success**, **84.6% accuracy**, and **steps 4.5 -> 4.1**. (Source: `https://aclanthology.org/2025.emnlp-main.274.pdf`)

**How it works (evidenced):**
- Builds a KG from UI Transition Graphs (UTGs) and uses intent-guided retrieval to produce actionable paths for the agent. (Source: `https://aclanthology.org/2025.emnlp-main.274/`)

**kglib mapping (explicit steps):**
- Treat per-app navigation data as a KG with typed nodes and edges.
- Implement intent-guided retrieval that returns actionable, ordered path nodes.

### F) Efficiency + transferability (KG-R1)
**Why this matters:** KG-R1 achieves **300-370 tokens/query**, **6.4 +/- 1.5s latency**, and **3.7 samples/s** on one H100 while maintaining accuracy. (Source: `https://openreview.net/pdf/953d304915dcf247a204154fb7801e2211f9c332.pdf`)

**How it works (evidenced):**
- RL-trained agent with turn-level credit assignment and rollouts.
- Inference bounded by max turns (H=5) and stable per-turn cost. (Source: `https://openreview.net/pdf/953d304915dcf247a204154fb7801e2211f9c332.pdf`)

**kglib mapping (explicit steps):**
- Treat retrieval steps as an action policy with bounded turns.
- Use cost-aware routing: stop retrieval when marginal gain is low.

### G) Protocol-level agent orchestration (MCP)
**Why this matters:** MCP now supports tool use in sampling, server-side agent loops, and parallel tool calls - essential for multi-tool retrieval orchestration. (Source: `https://modelcontextprotocol.io/specification/2025-11-25/client/sampling`)

**How it works (evidenced):**
- Servers send tools and `toolChoice` in sampling requests.
- Models can request multiple tools in parallel.
- Servers can run multi-step loops inside sampling. (Source: `https://modelcontextprotocol.io/specification/2025-11-25/client/sampling`)

**kglib mapping (explicit steps):**
- Expose retrievers as MCP tools.
- Support `toolChoice=auto` for routing and allow parallel tool calls for vector+graph retrieval.

## Testing and Benchmarking System (Datasets + Pass/Fail Rules)
This section lists datasets released or updated after Aug 2025 (per constraint) that can unambiguously confirm success/failure at multiple levels (retrieval, RAG, and agentic action). Each dataset includes a "what it proves" target and a measurable failure condition.

### 1) Multi-hop KG retrieval (GraphTrace dataset)
**Dataset:** GraphTrace aggregated QA set (267 question-answer pairs) with converging, divergent, and linear subsets. (Source: `https://www.mdpi.com/2073-431X/14/9/382`)

**What it proves:** Multi-hop retrieval quality under controlled hop structure. (Source: `https://www.mdpi.com/2073-431X/14/9/382`)

**Pass/fail rules:**
- PASS if MRR >= 0.4477 and MAP >= 0.1906; FAIL if below these or if std >= 0.015 across repeated runs. (Source: `https://www.mdpi.com/2073-431X/14/9/382`)
- PASS if Hit@10 >= 0.8127; FAIL if below. (Source: `https://www.mdpi.com/2073-431X/14/9/382`)

### 2) Query enrichment for RAG (KG-CQR on RAGBench + MultiHop-RAG)
**Datasets:** RAGBench and MultiHop-RAG as used in KG-CQR evaluations. (Source: `https://aclanthology.org/2025.emnlp-main.824/`)

**What it proves:** Query enrichment effectiveness for complex RAG retrieval. (Source: `https://aclanthology.org/2025.emnlp-main.824/`)

**Pass/fail rules:**
- PASS if mAP improves by 4-6% and Recall@25 improves by ~2-3% over strong baselines. (Source: `https://aclanthology.org/2025.emnlp-main.824/`)
- FAIL if mAP and Recall@25 do not improve together (prevents "cheating" via ranking skew).

### 3) KG retrieval filtering + integration (GraphRAG-FI)
**Dataset type:** KGQA tasks used in GraphRAG-FI (multiple KGQA tasks; exact benchmark set specified in the paper). (Source: `https://aclanthology.org/2025.emnlp-main.1293/`)

**What it proves:** Retrieval noise control and safe integration with LLM-only outputs. (Source: `https://aclanthology.org/2025.emnlp-main.1293/`)

**Pass/fail rules (noise safety):**
- PASS if degradation rate <= 5% and rectification rate >= 50% relative to LLM-only. (Source: `https://aclanthology.org/2025.emnlp-main.1293.pdf`)
- FAIL if degradation rate increases vs LLM-only or if rectification rate < 50%.

### 4) Cross-KG generalization (BYOKG-RAG suite)
**Benchmarks:** Freebase (WebQSP, CWQ), Temp-Wikidata (CronQuestions), medical (MedQA + Disease DrugBank KG), and enterprise Cypher KGs (Northwind, Text2Cypher). (Source: `https://aclanthology.org/2025.emnlp-main.1417.pdf`)

**What it proves:** Retrieval generalization across KG schemas and domains. (Source: `https://aclanthology.org/2025.emnlp-main.1417/`)

**Pass/fail rules:**
- PASS if overall Hit@K improves by ~4.5 percentage points over the second-best graph retriever. (Source: `https://aclanthology.org/2025.emnlp-main.1417/`)
- FAIL if performance gains collapse on any one KG family (Freebase/Temp-Wikidata/Medical/Enterprise).

### 5) Agentic navigation tasks (KG-RAG)
**Datasets:** KG-Android-Bench and KG-Harmony-Bench (mobile UI agent benchmarks). (Source: `https://aclanthology.org/2025.emnlp-main.274/`)

**What it proves:** Agent success and decision quality, not just QA accuracy. (Source: `https://aclanthology.org/2025.emnlp-main.274/`)

**Pass/fail rules:**
- PASS if success rate >= 75.8%, decision accuracy >= 84.6%, and average steps <= 4.1. (Source: `https://aclanthology.org/2025.emnlp-main.274/`)
- FAIL if success rate drops below 70% or if steps increase beyond 4.5.

### 6) Repository-level agent tasks (GitTaskBench)
**Dataset:** 54 realistic tasks across 7 modalities and 7 domains; each task pairs a repository with an automated, human-curated evaluation harness and explicit success criteria. (Source: `https://arxiv.org/abs/2508.18993`)

**Metric definitions (from the paper):**
- **Execution Completion Rate (ECR):** fraction of tasks that complete the execution pipeline. (Source: `https://arxiv.org/pdf/2508.18993.pdf`)
- **Task Pass Rate (TPR):** task completion quality measured by evaluation test functions. (Source: `https://arxiv.org/pdf/2508.18993.pdf`)

**What it proves:** Repo-level execution + reasoning across multiple modalities with objective, task-specific pass/fail scoring. (Source: `https://arxiv.org/abs/2508.18993`)

**Pass/fail rules:**
- PASS if task pass rate >= 48.15% (best system reported); target >= 62.96% to be "incredible." (Source: `https://arxiv.org/abs/2508.18993`)
- PASS if alpha-value improves under cost constraints (alpha integrates task success, token cost, and developer salary). (Source: `https://arxiv.org/abs/2508.18993`)

### 7) Full agent + toolchain coding tasks (Sigmabench)
**Dataset:** 60 repositories (Python/Java/Go/JS/TS), 900 commits; balanced by repo size (XS 0.1-0.5 KLOC, S 0.5-1 KLOC, M 1-5 KLOC, L 5-50 KLOC, XL 50-200 KLOC) and commit size (S <= 5 files, M 5-15 files, L > 15 files). (Source: `https://sigmabench.com/methodology/`)

**What it proves:** End-to-end agent performance on real diffs with unambiguous diff-level scoring. (Source: `https://sigmabench.com/methodology/`)

**Pass/fail rules (explicit, objective):**
- **APR (Acceptable Patch Rate):** PASS if Jaccard similarity >= 0.5 between predicted and golden file operations (Add/Delete/Rename/Modify). (Source: `https://sigmabench.com/methodology/`)
- **PPR (Partial Patch Rate):** PASS if Jaccard similarity >= 0.2 on failed patches (useful partial work). (Source: `https://sigmabench.com/methodology/`)
- **TUS (Time Utilization Score):** FAIL if TUS is near 0 (timeouts dominate); PASS if TUS is healthy under time pressure. (Source: `https://sigmabench.com/methodology/`)
- **SBS (Sigmabench Score):** PASS only if APR, PPR, and TUS are balanced (geometric mean improves vs baseline). (Source: `https://sigmabench.com/methodology/`)

Pre-Aug 2025 benchmarks are intentionally omitted to honor the constraint above.

## Tooling Signals (Post-2025 Releases)
- **MCP (Nov 25, 2025):** adds sampling with tools, server-side agent loops, and parallel tool calls - capabilities we should assume for agent orchestration. (Source: `https://modelcontextprotocol.io/specification/2025-11-25/client/sampling`)
- **Neo4j ToolsRetriever (Sep 18, 2025):** formalizes "retrievers as tools" so an LLM can choose retrieval strategy per query. (Source: `https://neo4j.com/blog/developer/introducing-toolsretriever-graphrag-python-package/`)
- **neo4j-graphrag (Jan 8, 2026):** active release (1.12.0) indicates production-level GraphRAG tooling is maintained. (Source: `https://pypi.org/project/neo4j-graphrag/`)
- **Memgraph Unstructured2Graph:** documentation shows extraction + GraphRAG queries that combine vector search with BFS expansion, reinforcing hybrid retrieval patterns. (Source: `https://memgraph.com/docs/ai-ecosystem/graph-rag`)

## Design Principles
- **Agentic by default:** retrieval is a tool-selectable workflow, not a fixed step.
- **Hybrid retrieval:** KG traversal + vector + lexical, with configurable routing.
- **Evidence-first:** return traceable chunks and citations; avoid noisy entity-only outputs.
- **Filter then integrate:** remove retrieval noise before generation or synthesis.
- **Modular pipelines:** each stage is swappable and testable.
- **Local-first:** default to local, privacy-preserving workflows.

## Architecture Overview

### 1) Ingestion Layer
**Goals:** High-fidelity, code-aware chunks; accurate links; minimal noise.

Components:
- **Code-aware chunking** (LLM or deterministic fallback).
- **AST extraction per language** (plug-in interface; not a hard requirement for MVP).
- **Doc parsing** with chunk metadata (line spans, titles, headings).
- **Entity/relation extraction** with file-type routing:
  - Code: avoid spaCy NER by default; prefer AST or syntax-based extraction.
  - Docs: allow spaCy/LLM extraction.

Outputs:
- `DocumentChunk` nodes (primary retrieval units).
- `DEFINES`, `CALLS`, `IMPORTS`, `DOCS` edges.

### 2) Indexing Layer
**Goals:** Strong recall without sacrificing precision.

Components:
- **Vector index** on `DocumentChunk` nodes with code-aware embeddings.
- **Lexical/BM25 index** with identifier tokenization for code.
- **Graph index** for traversal and subgraph expansion.

### 3) Retrieval Layer (Agentic)
**Goals:** Choose the best retrieval strategy per query.

Strategies exposed as tools:
- Graph traversal (depth-limited, schema-aware)
- Vector retrieval (semantic)
- Lexical retrieval (identifier + keyword)
- Hybrid retrieval (vector + lexical + graph expansion)
- Subgraph expansion with priority edge types

Router:
- Query classifier selects retrieval strategy (hybrid is default).
- Supports iterative refinement (tool chaining).

### 4) Filtering + Integration
**Goals:** Mitigate retrieval noise before synthesis.

Filtering:
- Remove low-confidence nodes.
- Prefer `DocumentChunk` nodes as primary evidence.
- Score combining vector, lexical, and graph signals.

Integration:
- Merge overlapping evidence.
- Deduplicate citations.
- Preserve provenance and line spans.

### 5) Agent Orchestration
**Goals:** Tool-first retrieval with multi-turn loops.

Features:
- Tool selection from retrievers.
- Iterative retrieval if evidence coverage is low.
- Parallel tool calls when supported by orchestration layer.

## kglib Implementation Plan

### A) Ingestion Improvements
- **File-type router** in ingestion:
  - Code files -> code chunking + AST extractor (optional).
  - Docs -> LLM/NER extraction.
- **Chunk-quality defaults**:
  - Enable line numbers by default for code files.
  - Enforce `min_coverage` and `max_chunks` for LLM chunker.
- **Identifier-aware tokenization** for code in lexical index.

### B) Retrieval Improvements
- **Return-chunks-only option** for agent tools (default ON).
- **Hybrid retriever for graph stores** (Neo4j/Memgraph), not just memory.
- **Reranker** to prefer chunk nodes with stronger text match.

### C) Evaluation Harness
- Add **retrieval eval** metrics:
  - Recall@K on known file/line queries.
  - Noise rate (non-chunk nodes in top K).
  - Coverage (fraction of query terms present in retrieved chunks).
- Add **agent task benchmarks** (code search, refactor planning).

### D) MCP Integration
- Expose retrieval tools via MCP.
- Support tool-selection and parallel tool calls.

## Success Metrics (Incredible Bar)
- **Multi-hop retrieval:** MRR >= 0.4477, MAP >= 0.1906, Hit@10 >= 0.8127, std < 0.015. (Source: `https://www.mdpi.com/2073-431X/14/9/382`)
- **Noise sensitivity:** <= 5% degradation vs LLM-only and >= 50% rectification of incorrect answers. (Source: `https://aclanthology.org/2025.emnlp-main.1293.pdf`)
- **Query enrichment lift:** +4-6% mAP and +2-3% Recall@25 on RAGBench / MultiHop-RAG. (Source: `https://aclanthology.org/2025.emnlp-main.824/`)
- **Agent task success:** SR >= 75.8%, decision accuracy >= 84.6%, steps <= 4.1. (Source: `https://aclanthology.org/2025.emnlp-main.274/`)
- **Efficiency:** 300-370 tokens/query, ~6.4s latency, 3.7 samples/s. (Source: `https://openreview.net/pdf/953d304915dcf247a204154fb7801e2211f9c332.pdf`)

## Risks and Mitigations
- **Noise from NER on code:** disable NER for code by default.
- **Over-reliance on vector search:** enforce hybrid scoring.
- **Graph-store limitations:** implement local indices for retrieval.
- **LLM chunker variability:** use multi-run consistency + fallback parser.

## Open Questions
- Best default embedding model for mixed code+docs?
- Optimal chunk size and overlap for code boundaries?
- How to encode AST structure into embeddings without large cost?

## Proposed Milestones
1) **M1 (2-3 weeks):** routing-based ingestion + chunk-only retrieval outputs.
2) **M2 (4-6 weeks):** hybrid retrieval for graph stores + rerank.
3) **M3 (6-8 weeks):** eval harness + agent task benchmarks.
4) **M4 (8-12 weeks):** MCP tool exposure + parallel tool calls.

## References (Post-Aug-2025)
Note: URLs are listed as inline code per repo policy.
- BYOKG-RAG (EMNLP 2025): `https://aclanthology.org/2025.emnlp-main.1417/` (PDF: `https://aclanthology.org/2025.emnlp-main.1417.pdf`)
- GraphRAG-FI (EMNLP 2025): `https://aclanthology.org/2025.emnlp-main.1293/` (PDF: `https://aclanthology.org/2025.emnlp-main.1293.pdf`)
- GraphTrace (MDPI, Sep 11 2025): `https://www.mdpi.com/2073-431X/14/9/382`
- GraphSearch (arXiv Sep 26 2025): `https://www.emergentmind.com/papers/2509.22009`
- KG-RAG for agents (EMNLP 2025): `https://aclanthology.org/2025.emnlp-main.274/` (PDF: `https://aclanthology.org/2025.emnlp-main.274.pdf`)
- KG-CQR (EMNLP 2025): `https://aclanthology.org/2025.emnlp-main.824/` (PDF: `https://aclanthology.org/2025.emnlp-main.824.pdf`)
- KERAG (EMNLP Findings 2025): `https://aclanthology.org/2025.findings-emnlp.329/`
- KG-R1 (arXiv Sep 30 2025): `https://openreview.net/pdf/953d304915dcf247a204154fb7801e2211f9c332.pdf`
- MCP sampling spec (Nov 25 2025): `https://modelcontextprotocol.io/specification/2025-11-25/client/sampling`
- MCP blog update (Nov 25 2025): `https://blog.modelcontextprotocol.io/posts/2025-11-25-first-mcp-anniversary/`
- Neo4j ToolsRetriever (Sep 18 2025): `https://neo4j.com/blog/developer/introducing-toolsretriever-graphrag-python-package/`
- neo4j-graphrag release (Jan 8 2026): `https://pypi.org/project/neo4j-graphrag/`
- Memgraph AI Toolkit (Nov 12 2025): `https://memgraph.com/blog/introducing-ai-toolkit-for-graphrag-sql2graph-unstructured2graph`
- Memgraph GraphRAG docs: `https://memgraph.com/docs/ai-ecosystem/graph-rag`
