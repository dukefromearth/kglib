from kglib.mcp.schemas import tool_schemas


def test_tool_schemas_include_core_tools():
    payload = tool_schemas()
    tools = payload.get("tools", {})
    assert "search_symbols" in tools
    assert "get_definition" in tools
    assert "get_callers" in tools
    assert "get_tests" in tools
    assert "retrieve_subgraph" in tools
    assert "input_schema" in tools["search_symbols"]
    assert "output_schema" in tools["search_symbols"]
