import pytest

from pydantic import BaseModel

from kglib.llm.clients import ChatMessage, ChatRequest, ChatResponse
from kglib.llm.structured import (
    StructuredOutputError,
    StructuredOutputSpec,
    StructuredRunner,
    StructuredRunnerConfig,
)


class _Row(BaseModel):
    text: str


class _Output(BaseModel):
    rows: list[_Row]


def test_structured_output_parses_object():
    spec = StructuredOutputSpec(_Output, list_field="rows")
    output = spec.parse('{"rows":[{"text":"Alpha"}]}')

    assert output.rows[0].text == "Alpha"


def test_structured_output_parses_list():
    spec = StructuredOutputSpec(_Output, list_field="rows")
    output = spec.parse('[{"text":"Alpha"}]')

    assert output.rows[0].text == "Alpha"


def test_structured_output_optional_on_error():
    spec = StructuredOutputSpec(_Output, list_field="rows")

    assert spec.parse_optional("not-json") is None


def test_structured_output_prompt_includes_schema():
    spec = StructuredOutputSpec(_Output, list_field="rows")
    prompt = spec.system_prompt("Return rows.")

    assert "JSON Schema" in prompt
    assert "rows" in prompt


class _StructuredClient:
    def __init__(self, responses: list[str]) -> None:
        self.responses = responses
        self.calls: list[ChatRequest] = []
        self.capabilities = type(
            "Caps",
            (),
            {"supports_json_schema": True, "supports_json_object": True},
        )()

    def chat(self, request: ChatRequest) -> ChatResponse:
        self.calls.append(request)
        content = self.responses.pop(0)
        return ChatResponse(content=content)


def test_structured_runner_retries_and_repairs():
    spec = StructuredOutputSpec(_Output, list_field="rows")
    client = _StructuredClient(["not-json", '{"rows":[{"text":"Alpha"}]}'])
    runner = StructuredRunner(config=StructuredRunnerConfig(max_attempts=2))
    output = runner.run(
        spec=spec,
        client=client,
        system="sys",
        user="user",
    )

    assert output.rows[0].text == "Alpha"
    assert len(client.calls) == 2
    assert [msg.role for msg in client.calls[-1].messages] == [
        "system",
        "user",
        "assistant",
        "user",
    ]


def test_structured_runner_retries_on_truncation():
    spec = StructuredOutputSpec(_Output, list_field="rows")

    class _TruncatingClient:
        def __init__(self) -> None:
            self.calls = []
            self.capabilities = type(
                "Caps",
                (),
                {"supports_json_schema": True, "supports_json_object": True},
            )()

        def chat(self, request: ChatRequest) -> ChatResponse:
            self.calls.append(request)
            if len(self.calls) == 1:
                return ChatResponse(content='{"rows":[{"text":"Alpha"}]}', finish_reason="length")
            return ChatResponse(content='{"rows":[{"text":"Alpha"}]}', finish_reason="stop")

    client = _TruncatingClient()
    runner = StructuredRunner(
        config=StructuredRunnerConfig(max_attempts=2, truncation_max_tokens_multiplier=2.0)
    )
    output = runner.run(
        spec=spec,
        client=client,
        system="sys",
        user="user",
        max_tokens=100,
    )

    assert output.rows[0].text == "Alpha"
    assert client.calls[1].max_tokens == 200


def test_structured_runner_allows_truncated_when_configured():
    spec = StructuredOutputSpec(_Output, list_field="rows")
    class _TruncatingClient:
        def __init__(self) -> None:
            self.calls = []
            self.capabilities = type(
                "Caps",
                (),
                {"supports_json_schema": True, "supports_json_object": True},
            )()

        def chat(self, request: ChatRequest) -> ChatResponse:
            self.calls.append(request)
            return ChatResponse(content='{"rows":[{"text":"Alpha"}]}', finish_reason="length")

    client = _TruncatingClient()
    runner = StructuredRunner(config=StructuredRunnerConfig(allow_truncated=True))

    output = runner.run(
        spec=spec,
        client=client,
        system="sys",
        user="user",
    )

    assert output.rows[0].text == "Alpha"


def test_structured_runner_requires_capability():
    spec = StructuredOutputSpec(_Output, list_field="rows")

    class _NoSchemaClient:
        capabilities = type("Caps", (), {"supports_json_schema": False})()

        def chat(self, request: ChatRequest) -> ChatResponse:
            return ChatResponse(content='{"rows":[]}')

    runner = StructuredRunner()
    with pytest.raises(StructuredOutputError):
        runner.run(spec=spec, client=_NoSchemaClient(), system="s", user="u")


def test_structured_schema_registry():
    from kglib.ingest.extractors.llm_extractor import LLMRelationExtractor
    from kglib.ingest.parsers.model_parser import ModelParser
    from kglib.llm.structured import registered_specs

    _ = (LLMRelationExtractor, ModelParser)
    specs = registered_specs()
    assert "relation_extraction_v1" in specs
    assert "chunking_v1" in specs


def test_structured_runner_audit_logs(tmp_path):
    from kglib.audit import AuditLogger

    spec = StructuredOutputSpec(_Output, list_field="rows")
    client = _StructuredClient(["not-json", "still-not-json"])
    log_path = tmp_path / "audit.jsonl"
    runner = StructuredRunner(
        config=StructuredRunnerConfig(max_attempts=2),
        audit=AuditLogger(log_path),
    )

    with pytest.raises(StructuredOutputError):
        runner.run(spec=spec, client=client, system="s", user="u")

    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) >= 2
    payload = lines[-1]
    assert "\"llm_structured\"" in payload


def test_structured_runner_hash_mismatch():
    spec = StructuredOutputSpec(_Output, list_field="rows")
    client = _StructuredClient(['{"rows":[{"text":"Alpha"}]}'])
    runner = StructuredRunner()

    with pytest.raises(StructuredOutputError):
        runner.run(
            spec=spec,
            client=client,
            system="s",
            user="u",
            required_hash="deadbeef",
        )


def test_schema_hash_is_stable():
    spec = StructuredOutputSpec(_Output, list_field="rows")
    schema_hash = spec.schema_hash()

    assert len(schema_hash) == 64
