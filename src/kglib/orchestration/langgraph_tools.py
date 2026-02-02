from __future__ import annotations

# Optional integration helpers for LangGraph.
# These functions return tool callables compatible with LangGraph/LC tool registries.

from kglib.orchestration.tools import GraphQueryTool, RetrieveSubgraphTool
from kglib.retrieval.base import Retriever
from kglib.store.base import GraphStore


def build_retrieve_tool(retriever: Retriever) -> RetrieveSubgraphTool:
    return RetrieveSubgraphTool(retriever)


def build_query_tool(store: GraphStore) -> GraphQueryTool:
    return GraphQueryTool(store)
