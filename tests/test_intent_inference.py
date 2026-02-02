from kglib.retrieval.intent import infer_depth, infer_intent, infer_required_sections


def test_infer_intent_definitions():
    intent = infer_intent("Where is the Foo class implemented?")
    assert "definitions" in intent.require_sections


def test_infer_intent_usage():
    intent = infer_intent("How do I run the example?")
    assert "usage" in intent.require_sections


def test_infer_intent_docs():
    intent = infer_intent("Check the README docs")
    assert "docs" in intent.require_sections


def test_infer_required_sections_minimum():
    sections = infer_required_sections("random query", minimum=["Docs"])
    assert "docs" in sections


def test_infer_depth_usage_and_graph_hints():
    assert infer_depth("How do I run the example?", base=1) >= 2
    assert infer_depth("Show the dependency graph", base=1) >= 2
