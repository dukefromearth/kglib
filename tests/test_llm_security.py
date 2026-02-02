from pathlib import Path

import pytest

from kglib.core.models import DocumentChunk
from kglib.ingest.parsers.model_parser import ModelParser, ModelParserConfig
from kglib.ingest.extractors.llm_extractor import LLMRelationExtractor
from kglib.llm.clients import ChatRequest, ChatResponse, OpenAICompatClient


class DummyClient:
    capabilities = type("Caps", (), {"supports_json_schema": True})()

    def chat(self, request: ChatRequest) -> ChatResponse:
        return ChatResponse(content='{"chunks":[{"text":"Alpha"}]}')


def test_model_parser_requires_opt_in(tmp_path: Path):
    source = tmp_path / "doc.txt"
    source.write_text("Alpha\nBeta", encoding="utf-8")

    parser = ModelParser(DummyClient(), ModelParserConfig())
    with pytest.raises(ValueError, match="allow_llm"):
        parser.parse(source)


def test_endpoint_policy_blocks_external():
    with pytest.raises(ValueError):
        OpenAICompatClient(model="demo", base_url="https://example.com/v1")


def test_endpoint_policy_allows_external_when_opted_in():
    client = OpenAICompatClient(
        model="demo",
        base_url="https://example.com/v1",
        endpoint_policy={"data_boundary": "external"},
    )
    assert client is not None


class CaptureClient:
    def __init__(self) -> None:
        self.request: ChatRequest | None = None
        self.capabilities = type("Caps", (), {"supports_json_schema": True})()

    def chat(self, request: ChatRequest) -> ChatResponse:
        self.request = request
        return ChatResponse(content='{"relations": []}')


def test_llm_relation_extractor_redacts_input():
    client = CaptureClient()
    extractor = LLMRelationExtractor(client=client, redact=True)
    chunks = [
        DocumentChunk(
            id="c1",
            text="Contact alice@example.com for details.",
            metadata={},
        )
    ]
    extractor.extract(chunks)

    assert client.request is not None
    user_message = client.request.messages[-1].content
    assert "alice@example.com" not in user_message
    assert "[REDACTED:email]" in user_message
