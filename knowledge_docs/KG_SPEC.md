Technical Reference Specification: Knowledge Graphs and Agentic Systems
1 Purpose and Scope

This document defines the architecture, design patterns, and operating principles for agentic systems built with knowledge graphs (KGs) and Large Language Models (LLMs). It is intended as a source of truth for principal engineers and architects across the company who are tasked with designing, implementing, and maintaining AI agents that plan actions, call external tools, retrieve and reason over knowledge, and deliver reliable outcomes. The specification covers conceptual definitions, data modeling, retrieval patterns, agent orchestration, failure modes, risk management, and recommended tools and libraries.

2 Terminology and Definitions
2.1 Agentic AI

Agentic AI is software that keeps a clear objective in its internal state, plans steps, selects tools, observes results, and iterates until it achieves the goal—ensuring reasoning, memory, and guardrails are built in. It does not wait for a prompt but proactively pursues an outcome. A single agent can choose the next action, call a tool, check the result, and continue until it reaches the goal or a safe stop. Agentic AI differs from conventional chat assistants in that it operates through a control loop: it holds a goal, plans, acts, observes, and adapts repeatedly.

2.2 AI Agent vs. Agentic System

An AI agent is a single unit—a concrete implementation that acts on a task with a defined interface. It can call a tool, check the result, and produce output.

An agentic system is a collection of multiple specialized agents, tools, and services coordinating around a shared goal and shared state. It typically includes roles such as planner, retriever, tool caller, validator, and reviewer, each doing one thing well and reporting back.

2.3 Knowledge Graph (KG)

A knowledge graph is a structured model of entities and their relationships, typically represented as triples (head, relation, tail). KGs provide explicit semantics, enabling multi-hop reasoning and provenance tracking. In agentic systems, the KG acts as a shared memory and control plane, allowing agents to query and traverse entities, relationships, and policies.

2.4 GraphRAG

GraphRAG is a retrieval-augmented generation pattern in which a knowledge graph is used as the retrieval index. Instead of retrieving text passages via vector similarity, GraphRAG queries nodes, edges, or subgraphs and returns entities and relationships with citations. This approach improves reasoning, reduces context length, and provides explainability. GraphRAG pipelines consist of graph-based indexing, graph-guided retrieval, and graph-enhanced generation.

2.5 Hybrid RAG

Hybrid RAG combines vector similarity search, lexical search (BM25), and knowledge graph traversals. It uses multiple retrievers and a re-ranking step to balance recall and precision. Hybrid RAG is recommended when some queries require precise document retrieval while others need relationship reasoning.

2.6 Knowledge-Augmented Generation (KAG)

KAG is a framework that integrates KGs and vector retrieval to improve generation and reasoning. It introduces LLM-friendly knowledge representation, mutual indexing between KGs and original text, hybrid reasoning, and knowledge alignment.

2.7 Cache-Augmented Generation (CAG)

CAG avoids real-time retrieval by preloading relevant resources into the LLM’s context and caching its runtime parameters. It is effective for small, stable knowledge bases where retrieval latency and errors dominate. Use CAG when all knowledge fits within the model’s context window and the cost of retrieval pipelines outweighs their benefits.

3 Architecture Overview for Agentic Systems

Agentic systems build on the plan–retrieve–act–observe–iterate loop. The architecture typically contains the following components:

Planner – Breaks the high-level goal into discrete steps. It maintains the objective, orchestrates the loop, and decides when to stop.

Retriever – Fetches relevant context. In GraphRAG, this is a graph query (nodes, edges, subgraphs). In hybrid RAG, it may include vector, lexical, and graph retrieval. The retriever must select the appropriate retrieval strategy based on query type.

Tool Caller – Executes actions via external tools or APIs (e.g., service calls, database transactions, ticket creation). Tools must have clear input/output contracts and timeouts.

Validator – Validates inputs and outputs, performs pre-flight checks, enforces guardrails, and verifies postconditions.

Memory Manager – Stores context, retrieved facts, intermediate results, and long-term knowledge. For agentic systems, the memory is often a KG, which provides context and provenance.

Reporter/Auditor – Records decisions, actions, and evidence for explainability and governance. Provenance must be captured to explain why an action was taken.

3.1 Single-Agent vs. Multi-Agent Systems

In a single-agent system, one agent performs all roles. Multi-agent systems assign specialized roles (planner, retriever, tool caller, validator) to separate agents that coordinate through a shared memory. Multi-agent architectures improve modularity and reliability, allowing agents to hand off work and recover from failures.

3.2 Control Loop and Guardrails

A minimal control loop should include:

Goals and tests – Represent objectives as executable tests; the loop ends when tests pass or fail.

Planner – Decompose the goal into steps and choose tools.

Tool contracts – Define input/output schemas, enforce timeouts, and ensure idempotency.

Pre-/post-validations – Validate inputs before tool calls and verify outputs afterward.

Provenance and least privilege – Ground actions in retrieved facts, capture citations, and limit scopes.

Unit economics monitoring – Track tokens, latency, and failure rates; alert on drift.

3.3 Agentic AI vs. GenAI and Traditional ML

Traditional ML: Fixed pipelines with no reasoning loop. Models process inputs and output predictions; humans orchestrate the workflow.

Generative AI (GenAI): Responds to prompts using model internal knowledge, sometimes augmented via retrieval; suitable for single-turn Q&A or content generation.

Agentic AI: Plans multi-step goals, chooses and sequences tools, maintains structured memory (GraphRAG, metadata, provenance), adapts to new context, and allows multi-agent collaboration. Use agentic systems when tasks need sequential actions, external system calls, and success tests rather than a single answer.

4 Data Design and Knowledge Graph Construction
4.1 Entity and Relationship Modeling

Define the ontology – Identify core entity types (e.g., customers, services, incidents, policies) and their relationships (e.g., owns, depends_on, violates, mitigated_by). Use domain experts to guide schema design. Start simple and evolve.

Attributes and properties – Store relevant attributes (names, IDs, timestamps, status) on nodes and edges.

Metadata and lineage – Record the source, timestamp, and extraction method for each triple to enable provenance tracking and auditing.

4.2 Data Ingestion Pipeline

Source identification – Identify structured (databases, spreadsheets) and unstructured sources (documents, logs, emails, transcripts). Determine which data requires real-time ingestion and which can be batch processed.

Extraction – Use LLM-based extraction (named entity recognition, relation extraction, event extraction) or rule-based extraction to capture entities and relations. Tools like GPT-NER, Graphusion, and ChatEL can help with extraction.

Entity linking – Resolve aliases and disambiguate entity mentions across sources. Tools such as ReFinED and SF-GPT can link to canonical entities.

Graph construction – Insert entities and relationships into the KG, preserving provenance (source, confidence). Maintain mutual indexing between KGs and original text to enable retrieval back to source documents.

Validation – Validate edges against business rules (e.g., allowed relationships, cardinality constraints) before ingestion.

Update and versioning – Track changes in source data and update the KG accordingly. Use ACID transactions and RBAC (e.g., Neo4j Enterprise) for secure updates.

4.2.1 Practical Graph Quality Gate (kglib)

For repo-scale KGs, enforce a minimal quality gate before retrieval:

- Export the graph: `kg ingest-repo --repo <path> --export repo_graph.json`
- (Optional) Materialize per-component subgraphs + reverse deps: `kg materialize-repo-graph-subgraphs --graph-json repo_graph.json [--watch]`
- Lint against a schema: `kg lint-graph --graph-json repo_graph.json --schema-json src/kglib/examples/data/schema/basic_schema.json --strict`
- Retrieve with strict load: `kg retrieve --query "<text>" --graph-json repo_graph.json --strict-graph-load --drop-dangling-edges`

This ensures provenance, schema conformance, and dangling-edge hygiene for every run.

4.2.2 AI-First Parsing and Multi-Modal Ingestion (kglib)

For heterogeneous sources, prefer an AI-first parsing strategy that treats extraction as a schema-driven contract rather than a fixed file-type parser. The goal is consistent recall, provenance, and extensibility across modalities.

Core contract:
- Parser protocol: `parse(path) -> [DocumentChunk]` with consistent metadata.
- Registry + routing: select a parser by extension/MIME or via an LLM router for ambiguous files.
- Invariants in chunk metadata: `source_id`, `content_type`, `chunk_id`, and optional spans (`line_start`, `line_end`, page/bbox) for citations.

Recall-friendly ingestion:
- Emit `DocumentChunk` nodes when exact recall is required.
- Link chunks to extracted entities via `MENTIONS` edges to enable bidirectional navigation between raw text and the KG.

Model routing guidance:
- Use deterministic routing (extension/MIME) as a first pass.
- Escalate to LLM routing only when the file type is unclear or mixed-modality.
- Validate model output against Pydantic schema before graph insertion.

4.3 Graph Storage and Access

Neo4j – Provides ACID transactions, role-based access control, and Cypher query language. Suitable for operational KGs and agentic systems.

Memgraph – Offers dynamic algorithms, built-in vector search, high availability, and support for BFS, DFS, PageRank, and community detection. Useful for agentic GraphRAG pipelines.

In-memory graphs – Use NetworkX or python-igraph for small graphs or offline analytics. Not recommended for production-scale agentic systems due to scalability limitations.

4.4 Embeddings and Indexing

Text embeddings – Use sentence transformers or domain-specific models to embed documents, paragraphs, and entity descriptions. Store embeddings in a vector index (e.g., FAISS, Milvus, Neo4j vector index) for similarity search.

Graph embeddings – Use knowledge graph embedding (KGE) models (e.g., TransE, DistMult, ComplEx) via PyKEEN or pykg2vec to learn latent representations of entities and relations. These can aid link prediction and entity similarity.

Hybrid indices – Maintain both vector and graph indices. GraphRAG pipelines can use vector search to find candidate entities/nodes, then traverse the KG to expand subgraphs.

4.5 Policy and Rule Modeling

Represent policies, rules, and constraints as edges or separate nodes with relations (e.g., policy, violates, complies_with).

Use rule engines (Drools, PL/SQL, or custom logic) to evaluate graph patterns and enforce compliance.

4.6 Multi-Modal Knowledge Graphs

Extend the KG to include images, audio, and other modalities by attaching media metadata and embeddings to nodes. Multi-modal modules can enrich long-tail entities.

5 Retrieval-Augmented Generation Patterns
5.1 Standard RAG

Standard RAG uses vector similarity search over text chunks. It consists of: (1) query embedding; (2) top-k retrieval from a vector index; (3) concatenation of retrieved passages; (4) generation by an LLM. Hybrid RAG combines BM25 lexical search, vector search, and re-ranking.

5.2 GraphRAG Pipeline

Index Construction – Build a KG from documents: extract entities and relations, map documents to entity nodes, and maintain embeddings. Store in a graph database.

Graph-Based Retrieval – Given a query, classify its type (question classification). Use graph traversal (BFS, DFS, PageRank, community detection) or vector search to locate candidate nodes and retrieve subgraphs.

Context Assembly – Serialize the subgraph (nodes, edges, properties) and include provenance (document snippets). The subgraph is shorter than full documents, reducing context length..

Generation – Provide the subgraph and supporting text to the LLM. Use instructions to ensure the model grounds responses in the retrieved graph. The generator may call external tools (e.g., Cypher queries) to fetch additional details.

Feedback and Learning – Track which graph retrieval strategies lead to correct answers, and refine the query classification and retrieval logic.

5.3 Agentic GraphRAG Workflow

An agentic GraphRAG system uses multiple agents to select retrieval strategies dynamically. A typical workflow is:

Question Classification – The first agent analyzes the user query and categorizes it as retrieval, structured, global, or database question.

Tool Selection – Another agent selects the best retrieval tool based on the query type: vector search, PageRank, BFS/DFS, or schema query.

Execution – The selected tool retrieves relevant data. Agents adapt parameters to match query specifics (e.g., number of hops, ranking by PageRank).

Feedback Loop – If a tool fails or returns incomplete results, the agent diagnoses the issue, retries, or switches to an alternative strategy. Feedback loops improve robustness.

Response Assembly – The processed data is transformed into a meaningful answer and passed to the user or to subsequent steps in the pipeline.

Memgraph’s implementation highlights dynamic algorithm selection (BFS, DFS, PageRank, community detection) and support for vector search and text-to-Cypher translation.

5.4 Knowledge-Augmented Generation (KAG) & Hybrid Systems

KAG is an advanced pattern that enhances both LLMs and KGs via five key components: (1) LLM-friendly knowledge representation; (2) mutual indexing between KGs and original text; (3) logical-form-guided hybrid reasoning; (4) knowledge alignment with semantic reasoning; and (5) model capability enhancement. KAG outperforms traditional RAG on multi-hop QA tasks and is recommended for professional domains where logic, numbers, and rules matter.

5.5 Cache-Augmented Generation (CAG)

CAG eliminates real-time retrieval by preloading relevant resources into the LLM’s extended context and caching runtime parameters. It is effective when the knowledge base is small and stable, reducing retrieval latency and errors. Use CAG when:

The corpus can fit into the model’s context window.

Retrieval pipelines introduce unacceptable latency or complexity.

Domain experts can curate a high-quality knowledge base upfront.

CAG is not suitable for large or frequently updated knowledge bases.

6 Agent Implementation and Orchestration
6.1 Agent Roles and Responsibilities

Planner Agent – Manages the control loop. Maintains goal state, decomposes tasks, and decides next steps.

Retriever Agent(s) – Retrieves relevant context from the KG, vector index, or full-text search. May use multiple strategies (vector, graph traversal, SQL) and choose based on query classification.

Tool Agent – Calls external tools or services (e.g., ticketing, CRM, HR systems) with strict input/output contracts. Tools should be idempotent and must enforce timeouts.

Validator Agent – Performs pre-flight validations (e.g., schema compliance, permission checks) and post-flight verifications (e.g., output correctness, consistency).

Memory Agent – Manages short-term and long-term memory. Reads from and writes to the KG, ensures provenance, and stores intermediate results.

Audit/Review Agent – Oversees decisions and provides human-readable justifications. Works with governance frameworks to ensure compliance.

6.2 Tool Integration

Agents interact with external systems via tools. Each tool must:

Have clear input and output schemas, with explicit parameter types and expected results.

Enforce timeouts and idempotency to prevent runaway calls.

Provide error responses with diagnostic information to enable retries or fallbacks.

Support RBAC and least-privilege permissions.

Tools include: Cypher queries to graph databases, SQL queries to relational databases, vector search calls, API calls to internal systems (e.g., ticketing, analytics), and external APIs.

6.3 Orchestration Frameworks

Use orchestration frameworks to manage agent flows:

Model Context Protocol (MCP) – Standard for exposing tools, prompts, and resources to LLMs.

LangChain/LangGraph – Frameworks for constructing agent flows, defining tool interfaces, and handling memory. They support GraphRAG patterns and allow custom retrieval strategies.

Neo4j GraphRAG Python package – Provides classes to build KGs, run graph and vector search side-by-side, traverse multi-hop paths using Cypher, and manage provenance.

Memgraph Agentic GraphRAG – Demonstrates agentic GraphRAG with dynamic algorithm selection, error recovery, and automation across vector and graph retrieval.

6.4 Shared State and Memory

Agents must coordinate through a shared memory. Use a KG as the canonical store for entities, relationships, and long-term knowledge. Ensure memory is transactional (ACID), consistent, and auditable.

6.5 Logging and Observability

Capture all actions, inputs, outputs, and decisions. Use structured logging (JSON) to allow trace reconstruction.

Store provenance (source, timestamp, retrieval path) alongside retrieved facts.

Instrument the system to collect metrics: token usage, latency, failure rates, cost. Alert on anomalies.

7 Failure Modes and Risk Management
7.1 Common Failure Patterns

Vague goals – Without clear objectives and success criteria, the agent cannot decide when to stop.

Missing tool contracts – Tools that lack clear schemas or timeouts lead to retries and unsafe actions.

Poor retrieval – Retrieval of look-alike passages can miss entities or time windows, causing the agent to target wrong records.

Missing provenance – Without provenance, decisions cannot be explained or reproduced.

Long plans without checkpoints – Without intermediate checks, failures propagate across many steps.

7.2 Mitigation Strategies

Executable goals – Represent goals as tests that can pass/fail automatically.

Strict tool schemas and timeouts – Define input and output contracts; enforce timeouts.

Pre-flight and post-flight validations – Validate inputs before each tool call and verify outputs after.

Provenance and least privilege – Ground actions in retrieved facts with citations and enforce least-privilege scopes.

Unit economics monitoring – Track token consumption, latency, and error rates; set alerts on deviations.

Human oversight – Determine when human approval is required, provide explanations, and audit results.

7.3 Governance and Compliance

RBAC – Use role-based access control in the graph database to restrict read/write permissions.

Data classification – Tag sensitive nodes and edges; restrict access by role.

Audit trails – Record all read/write operations with timestamps and user/agent identity.

Ethics and fairness – Ensure policies prevent discriminatory or harmful actions. Review model outputs for bias and correctness.

8 Guidelines for Knowledge Graph Adoption
8.1 When to Use Knowledge Graphs

Knowledge graphs are most beneficial when any of the following conditions hold:

Multi-hop relationships – Your questions or workflows require chaining multiple relationships (e.g., incidents → services → customers → SLAs).

Fact/neighbor retrieval – You need retrieval that returns facts, neighbors, and citations, not just similar text.

Entity resolution – Data comes from multiple systems with different identifiers; you need to unify them.

Graph analytics – You need to run algorithms like PageRank, community detection, or shortest paths.

Explainability – You must prove why the agent acted, showing evidence and lineage.

8.2 When to Avoid or Defer Knowledge Graphs

Small, bounded corpora – If all knowledge fits in memory and does not require complex relationships, CAG with long-context LLMs may suffice.

Single-turn or single-hop Q&A – For simple retrieval tasks, vector or hybrid search can be effective without a KG.

No capacity for ongoing maintenance – KGs require ontology design, ingestion pipelines, and data quality checks. If you cannot sustain these operations, start with hybrid RAG and plan incremental graph adoption.

8.3 Adoption Roadmap

Hybrid search baseline – Start with BM25 + vector search; add re-ranking.

KG-lite / Document Graph – Extract entities and relations from documents and build a graph index. Use GraphRAG to retrieve subgraphs and track provenance.

Curated KG – For domains where the graph proves valuable, design a curated ontology, ingest data with quality checks, and adopt graph-native retrieval. Use graph analytics and rules to enrich agent capabilities.

Multi-agent GraphRAG – Scale to multi-agent architectures when retrieval complexity increases or you need dynamic tool selection. Use frameworks like the Neo4j GraphRAG Python package or Memgraph’s agentic GraphRAG capabilities.

Full KAG – Adopt KAG patterns when you need logic-aware reasoning, mutual indexing, and hybrid reasoning.

9 Best Practices and Design Recommendations
9.1 Data Quality and Schema Evolution

Use domain-driven design to align the KG schema with business concepts. Involve subject matter experts.

Implement automated tests to validate new data against the schema and constraints.

Use version control for ontology changes. Maintain migration scripts for updating existing graphs.

Incrementally expand the ontology; avoid over-engineering early on.

9.2 Graph Retrieval and Algorithms

Use appropriate traversal algorithms (BFS, DFS) based on use-case: BFS for shortest paths, DFS for deep exploration, PageRank for importance ranking.

Combine vector search with graph traversals: vector search identifies candidate nodes; graph traversal expands subgraphs.

Use community detection for global queries (e.g., top clusters).

Store graph algorithms results (e.g., PageRank scores) in the KG for faster retrieval.

9.3 Graph Updates and Dynamic Knowledge

For dynamic environments (e.g., incidents, services, deployments), implement event-driven ingestion: update the KG whenever a new event occurs.

Maintain a queue or stream (Kafka, Pulsar) to process updates asynchronously.

Recompute derived metrics (e.g., PageRank) periodically or incrementally.

9.4 LLM Prompt and Context Engineering

Design prompts that instruct the LLM to cite retrieved facts and avoid hallucinations. Use format instructions, citing sources or node IDs.

Manage context length by summarizing subgraphs and using hierarchical retrieval.

Use system prompts to enforce tool usage and retrieval ordering (e.g., always call retrieval tools before answering).

Provide explicit instructions for multi-step reasoning.

9.5 Performance and Cost Optimization

Cache results of frequent queries and subgraphs.

Use embedding caching to avoid repeated embedding computations.

Monitor memory usage, latency, and token consumption to adjust retrieval size and summarization.

Use asynchronous pipelines to parallelize retrieval and tool calls.

9.6 Monitoring and Evaluation Metrics

Accuracy – Task success rate, answer correctness, plan completion. Use human evaluation and automated tests.

Latency – Time per retrieval, per tool call, and end-to-end loop.

Cost – Token consumption (LLM calls), API calls, graph queries. Calculate unit economics per task.

Reliability – Frequency of failures, retries, and fallback usage.

Explainability – Presence of citations, number of steps with provenance.

Safety/Compliance – Violations of policies or unauthorized tool calls.

10 Tools and Libraries
10.1 Graph Databases and Retrieval Platforms

Neo4j – ACID transactions, RBAC, Cypher, vector and hybrid search; GraphRAG pipelines via Neo4j GraphRAG package; managed service (AuraDB).

Memgraph – In-memory graph database with dynamic algorithms, vector search, high availability, and support for BFS/DFS/PageRank.

TigerGraph, Amazon Neptune, ArangoDB – Alternative graph databases with varying support for graph queries and analytics.

10.2 Knowledge Graph Embedding Libraries

PyKEEN – Comprehensive library for training and evaluating KGE models with Optuna-based hyperparameter optimization.

pykg2vec – Implements many KGE algorithms, supports Bayesian hyperparameter tuning, and provides embedding visualization.

AmpliGraph – TensorFlow-based toolkit for link prediction and KGE with customization and GPU support.

OpenKE – Open-source toolkit providing unified KGE implementations and efficiency improvements.

LibKGE – Highly configurable PyTorch library for reproducible KGE experiments.

10.3 Graph Processing and Machine Learning

NetworkX – Python library for creating, manipulating, and studying small to medium graphs.

python-igraph – Efficient C-based graph library for larger graphs and graph algorithms.

StellarGraph – Graph ML library supporting GNNs (GCN, GAT, GraphSAGE) and graph embeddings.

DGL (Deep Graph Library) – Framework for building GNNs with support for multiple backends (PyTorch, TensorFlow).

PyTorch Geometric (PyG) – Tensor-centric GNN library with heterogenous and temporal graph support.

10.4 Agent Orchestration Frameworks and RAG Tools

LangChain and LangGraph – Frameworks for building agent flows, connecting to LLMs, and defining tool interfaces.

Neo4j GraphRAG Python package – Provides classes for constructing KGs from documents, combining graph and vector retrieval, traversing with Cypher, and enforcing provenance.

Memgraph 3.0 – Offers vector search, text-to-Cypher translation, BFS/DFS/PageRank, and high availability, powering agentic GraphRAG pipelines.

Haystack – Modular framework for building RAG systems; can integrate with graph retrievers and vector stores.

LlamaIndex – High-level library for indexing and retrieving data for LLMs, including GraphRAG integrations.

ToolsRetriever (Neo4j) – Exposes multiple retrieval tools (vector, graph, text) as agentic tools and allows LLMs to select the best one per query (Neo4j updates after November 2025).

11 Future Directions and Research
11.1 Multi-Modal Graphs and Multi-Agent Knowledge Workspaces

Universal Knowledge Graphs – Use LLMs to construct general-purpose KGs from multi-source data, enabling cross-domain reasoning; improvements shown in remote sensing segmentation tasks.

Multi-modal KGs – Integrate images, audio, and other modalities to represent richer semantics; combine with multi-modal LLMs.

Agent Workspaces – Evolving from single agents to agentic workspaces where specialized agents coordinate through shared memory and graph-based state. Agent workspaces watch signals, plan next steps, and ask for approval when risk rises.

11.2 Advanced Retrieval and Reasoning

Anchorless Retrieval and Multi-Agent Grounding – AnchorRAG addresses limitations of KG-based RAG by using a predictor agent to identify candidate anchors and multiple retriever agents to explore the KG.

Graph-Constrained Reasoning (GCR) – Constrains LLM decoding using a graph trie to ensure outputs follow valid KG paths and reduces hallucinations.

SubgraphRAG – Retrieves subgraphs of appropriate size and uses a triple-scoring MLP to focus on relevant knowledge, allowing small LLMs to perform competitively.

Knowledge Graph Completion with LLMs – Treat triples as text and use entity/relation descriptions as prompts. Fine-tuning smaller LLMs can outperform larger models for KG completion.

Multi-Modal Knowledge Graph Completion (MLKGC) – Combines LLMs with multi-modal modules to integrate images and audio in KGs.

11.3 Automatic Tool Selection and Universal Retrieval Agents

Dynamic tool selection – Future agentic systems will automatically choose retrieval methods without predefined mappings. The system will reason over available tools (vector search, graph traversal, SQL, API calls) and select the best path on demand.

Universal retrieval agents – Agents capable of pulling knowledge from any graph, seamlessly switching between retrieval methods, graph algorithms, and external sources.

11.4 Reasoning Evaluation and Benchmarks

Evaluation frameworks – Standardize metrics for agentic systems (accuracy, plan length, cost, reliability). Include multi-hop reasoning benchmarks, retrieval quality measures, and provenance integrity.

Lifecycle management – Develop frameworks for continuous training, fine-tuning, and updating of KG-driven agents.

12 References

The following citations support the guidelines and recommendations in this specification. Please refer to the respective sources for deeper exploration.

Neo4j’s “What Is Agentic AI?” article provides definitions, architecture guidelines, control loop components, failure modes, mitigation strategies, and the role of knowledge graphs in agentic systems.

Memgraph’s article on building Agentic GraphRAG explains dynamic retrieval and algorithm selection, question classification, tool selection, and feedback loops.

KAG: Boosting LLMs in Professional Domains introduces knowledge-augmented generation and its hybrid reasoning framework.

Don’t Do RAG: Cache-Augmented Generation proposes preloading knowledge into long-context LLMs for small, stable knowledge bases.

SubgraphRAG, AnchorRAG, Graph-Constrained Reasoning, and other academic papers present advanced retrieval and reasoning approaches.

PyKEEN, pykg2vec, AmpliGraph, OpenKE, LibKGE, NetworkX, DGL, PyG, and StellarGraph are recommended libraries for graph embedding and GNN tasks.
