from __future__ import annotations

from typing import Any, Dict

from pydantic import BaseModel

from kglib.orchestration.tools import (
    DefinitionOutput,
    RelatedSymbolsOutput,
    RetrieveSubgraphInput,
    RetrieveSubgraphOutput,
    SearchSymbolsInput,
    SearchSymbolsOutput,
    SymbolQueryInput,
)


def tool_schemas() -> dict[str, Any]:
    """Return JSON schemas for core MCP tools."""
    return {
        "schema_version": 1,
        "tools": {
            "search_symbols": _tool_schema(SearchSymbolsInput, SearchSymbolsOutput),
            "get_definition": _tool_schema(SymbolQueryInput, DefinitionOutput),
            "get_callers": _tool_schema(SymbolQueryInput, RelatedSymbolsOutput),
            "get_tests": _tool_schema(SymbolQueryInput, RelatedSymbolsOutput),
            "retrieve_subgraph": _tool_schema(RetrieveSubgraphInput, RetrieveSubgraphOutput),
        },
    }


def _tool_schema(input_model: type[BaseModel], output_model: type[BaseModel]) -> Dict[str, Any]:
    return {
        "input_schema": input_model.model_json_schema(),
        "output_schema": output_model.model_json_schema(),
    }
