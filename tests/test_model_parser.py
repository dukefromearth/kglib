from pathlib import Path

from kglib.ingest.parsers.model_parser import ModelParser, ModelParserConfig
from kglib.llm.clients import ChatRequest, ChatResponse


class DummyClient:
    def __init__(self) -> None:
        self.request: ChatRequest | None = None
        self.capabilities = type("Caps", (), {"supports_json_schema": True})()

    def chat(self, request: ChatRequest) -> ChatResponse:
        self.request = request
        return ChatResponse(content='{"chunks":[{"text":"Alpha","title":"Section 1"}]}')


def test_model_parser_returns_chunks(tmp_path: Path):
    source = tmp_path / "doc.txt"
    source.write_text("Alpha\nBeta")

    client = DummyClient()
    parser = ModelParser(
        client,
        ModelParserConfig(provider="openai-compat", model="dummy-model", allow_llm=True),
    )
    chunks = parser.parse(source)

    assert client.request is not None
    assert client.request.response_format is not None
    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.text == "Alpha"
    assert chunk.metadata.get("heading") == "Section 1"
    assert chunk.metadata.get("source_id") == str(source)
    assert chunk.metadata.get("content_type") == "text/plain"
    assert chunk.metadata.get("llm_model") == "dummy-model"
    assert chunk.metadata.get("llm_parse_status") == "ok"


class CaptureClient:
    def __init__(self) -> None:
        self.request: ChatRequest | None = None
        self.capabilities = type("Caps", (), {"supports_json_schema": True})()

    def chat(self, request: ChatRequest) -> ChatResponse:
        self.request = request
        return ChatResponse(content='{"chunks":[{"text":"Alpha"}]}')


def test_model_parser_redacts_input(tmp_path: Path):
    source = tmp_path / "doc.txt"
    source.write_text("Contact alice@example.com for details.", encoding="utf-8")

    client = CaptureClient()
    parser = ModelParser(client, ModelParserConfig(redact=True, allow_llm=True))
    parser.parse(source)

    assert client.request is not None
    user_message = client.request.messages[-1].content
    assert "alice@example.com" not in user_message
    assert "[REDACTED:email]" in user_message


class MissingLinesClient:
    capabilities = type("Caps", (), {"supports_json_schema": True})()

    def chat(self, request: ChatRequest) -> ChatResponse:
        return ChatResponse(content='{"chunks":[{"text":"Alpha"}]}')


def test_model_parser_falls_back_on_missing_line_numbers(tmp_path: Path):
    source = tmp_path / "doc.txt"
    source.write_text("Alpha\nBeta", encoding="utf-8")

    parser = ModelParser(
        MissingLinesClient(),
        ModelParserConfig(
            include_line_numbers=True, strict_validation=True, fallback_parser=None, allow_llm=True
        ),
    )
    chunks = parser.parse(source)

    assert chunks
    assert chunks[0].metadata.get("llm_fallback") is True
    assert chunks[0].metadata.get("llm_fallback_reason") == "validation"
    assert chunks[0].metadata.get("llm_parse_status") in {"fallback", "error"}


def test_model_parser_marks_truncation(tmp_path: Path):
    source = tmp_path / "doc.txt"
    source.write_text("Alpha\nBeta\nGamma")

    parser = ModelParser(
        DummyClient(),
        ModelParserConfig(provider="openai-compat", model="dummy-model", max_chars=5, allow_llm=True),
    )
    chunks = parser.parse(source)

    assert len(chunks) == 1
    assert chunks[0].metadata.get("truncated") is True


class LineNumberClient:
    capabilities = type("Caps", (), {"supports_json_schema": True})()

    def chat(self, request: ChatRequest) -> ChatResponse:
        return ChatResponse(
            content=(
                '{\"chunks\":[{\"text\":\"1| Contact [REDACTED:email] today.\",'
                '\"start_line\":1,\"end_line\":1}]}'
            )
        )


def test_model_parser_redaction_with_line_numbers_no_leak(tmp_path: Path):
    source = tmp_path / "doc.txt"
    source.write_text("Contact alice@example.com today.", encoding="utf-8")

    parser = ModelParser(
        LineNumberClient(),
        ModelParserConfig(include_line_numbers=True, redact=True, allow_llm=True),
    )
    chunks = parser.parse(source)

    assert len(chunks) == 1
    assert "alice@example.com" not in chunks[0].text
    assert "[REDACTED:email]" in chunks[0].text
    assert "1| " not in chunks[0].text


class PrefixOnlyClient:
    capabilities = type("Caps", (), {"supports_json_schema": True})()

    def chat(self, request: ChatRequest) -> ChatResponse:
        return ChatResponse(content='{"chunks":[{"text":"1| Alpha\\n2| Beta"}]}')


def test_model_parser_strips_line_prefixes_without_spans(tmp_path: Path):
    source = tmp_path / "doc.txt"
    source.write_text("Alpha\nBeta", encoding="utf-8")

    parser = ModelParser(
        PrefixOnlyClient(),
        ModelParserConfig(include_line_numbers=True, strict_validation=False, allow_llm=True),
    )
    chunks = parser.parse(source)

    assert chunks[0].text == "Alpha\nBeta"


class FailingClient:
    capabilities = type("Caps", (), {"supports_json_schema": True})()

    def chat(self, request: ChatRequest) -> ChatResponse:
        raise RuntimeError("boom")


def test_model_parser_fallback_redacts_chunks(tmp_path: Path):
    source = tmp_path / "doc.txt"
    source.write_text("Contact alice@example.com", encoding="utf-8")

    parser = ModelParser(
        FailingClient(),
        ModelParserConfig(
            allow_llm=True,
            redact=True,
            fallback_parser=None,
        ),
    )
    chunks = parser.parse(source)

    assert chunks
    assert "alice@example.com" not in chunks[0].text
    assert "[REDACTED:email]" in chunks[0].text
