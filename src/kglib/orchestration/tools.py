from __future__ import annotations

from typing import Any, Dict

from pydantic import BaseModel

from kglib.core.models import Node, RetrievalResult
from kglib.policy.engine import PolicyEngine
from kglib.policy.enforce import PolicyEnforcedRetriever
from kglib.repo.graph import RepoGraph
from kglib.retrieval.base import Retriever
from kglib.store.base import GraphStore


class RetrieveSubgraphInput(BaseModel):
    query: str
    k: int = 10
    strategy: str | None = None


class RetrieveSubgraphOutput(BaseModel):
    result: RetrievalResult


class RetrieveSubgraphTool:
    def __init__(
        self,
        retriever: Retriever,
        policy: PolicyEngine | None = None,
        redact: bool = True,
    ) -> None:
        if policy is not None:
            retriever = PolicyEnforcedRetriever(retriever, policy, redact=redact)
        self._retriever = retriever

    def __call__(self, payload: RetrieveSubgraphInput) -> RetrieveSubgraphOutput:
        result = self._retriever.retrieve(payload.query, k=payload.k, strategy=payload.strategy)
        return RetrieveSubgraphOutput(result=result)


class GraphQueryInput(BaseModel):
    query: str
    params: Dict[str, Any] | None = None


class GraphQueryOutput(BaseModel):
    records: list[dict]


class GraphQueryTool:
    def __init__(self, store: GraphStore) -> None:
        self._store = store

    def __call__(self, payload: GraphQueryInput) -> GraphQueryOutput:
        records = self._store.query(payload.query, payload.params)
        return GraphQueryOutput(records=records)


class SymbolHit(BaseModel):
    id: str
    type: str
    name: str | None = None
    qualname: str | None = None
    path: str | None = None
    span: str | None = None
    signature: str | None = None


class SearchSymbolsInput(BaseModel):
    query: str
    k: int = 10
    types: list[str] | None = None


class SearchSymbolsOutput(BaseModel):
    hits: list[SymbolHit]


class SymbolQueryInput(BaseModel):
    symbol: str
    k: int | None = None
    types: list[str] | None = None


class DefinitionOutput(BaseModel):
    found: bool
    symbol: SymbolHit | None = None
    defined_in: list[SymbolHit] = []


class RelatedSymbolsOutput(BaseModel):
    found: bool
    symbol: SymbolHit | None = None
    items: list[SymbolHit] = []


class SearchSymbolsTool:
    def __init__(self, repo_graph: RepoGraph) -> None:
        self._repo_graph = repo_graph

    def __call__(self, payload: SearchSymbolsInput) -> SearchSymbolsOutput:
        nodes = self._repo_graph.search_symbols(payload.query, k=payload.k, types=payload.types)
        return SearchSymbolsOutput(hits=[_node_to_hit(node) for node in nodes])


class GetDefinitionTool:
    def __init__(self, repo_graph: RepoGraph) -> None:
        self._repo_graph = repo_graph

    def __call__(self, payload: SymbolQueryInput) -> DefinitionOutput:
        node = self._repo_graph.resolve_symbol(payload.symbol, types=payload.types)
        if node is None:
            return DefinitionOutput(found=False, symbol=None, defined_in=[])
        defined_in = self._repo_graph.get_defining_modules(node, k=payload.k)
        return DefinitionOutput(
            found=True,
            symbol=_node_to_hit(node),
            defined_in=[_node_to_hit(n) for n in defined_in],
        )


class GetCallersTool:
    def __init__(self, repo_graph: RepoGraph) -> None:
        self._repo_graph = repo_graph

    def __call__(self, payload: SymbolQueryInput) -> RelatedSymbolsOutput:
        node = self._repo_graph.resolve_symbol(payload.symbol, types=payload.types)
        if node is None:
            return RelatedSymbolsOutput(found=False, symbol=None, items=[])
        callers = self._repo_graph.get_callers(node, k=payload.k)
        return RelatedSymbolsOutput(
            found=True,
            symbol=_node_to_hit(node),
            items=[_node_to_hit(n) for n in callers],
        )


class GetTestsTool:
    def __init__(self, repo_graph: RepoGraph) -> None:
        self._repo_graph = repo_graph

    def __call__(self, payload: SymbolQueryInput) -> RelatedSymbolsOutput:
        node = self._repo_graph.resolve_symbol(payload.symbol, types=payload.types)
        if node is None:
            return RelatedSymbolsOutput(found=False, symbol=None, items=[])
        tests = self._repo_graph.get_tests(node, k=payload.k)
        return RelatedSymbolsOutput(
            found=True,
            symbol=_node_to_hit(node),
            items=[_node_to_hit(n) for n in tests],
        )


class GetExamplesTool:
    def __init__(self, repo_graph: RepoGraph) -> None:
        self._repo_graph = repo_graph

    def __call__(self, payload: SymbolQueryInput) -> RelatedSymbolsOutput:
        node = self._repo_graph.resolve_symbol(payload.symbol, types=payload.types)
        if node is None:
            return RelatedSymbolsOutput(found=False, symbol=None, items=[])
        examples = self._repo_graph.get_examples(node, k=payload.k)
        return RelatedSymbolsOutput(
            found=True,
            symbol=_node_to_hit(node),
            items=[_node_to_hit(n) for n in examples],
        )


class GetDocsTool:
    def __init__(self, repo_graph: RepoGraph) -> None:
        self._repo_graph = repo_graph

    def __call__(self, payload: SymbolQueryInput) -> RelatedSymbolsOutput:
        node = self._repo_graph.resolve_symbol(payload.symbol, types=payload.types)
        if node is None:
            return RelatedSymbolsOutput(found=False, symbol=None, items=[])
        docs = self._repo_graph.get_docs(node, k=payload.k)
        return RelatedSymbolsOutput(
            found=True,
            symbol=_node_to_hit(node),
            items=[_node_to_hit(n) for n in docs],
        )


def _node_to_hit(node: Node) -> SymbolHit:
    path, span = _node_location(node)
    return SymbolHit(
        id=node.id,
        type=node.type,
        name=node.properties.get("name"),
        qualname=node.properties.get("qualname"),
        path=path,
        span=span,
        signature=node.properties.get("signature"),
    )


def _node_location(node: Node) -> tuple[str | None, str | None]:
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
    return path, span
