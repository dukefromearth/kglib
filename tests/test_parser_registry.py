from pathlib import Path

from kglib.ingest.md_parser import MarkdownParser
from kglib.ingest.parsers.registry import create_parser, select_parser_name
from kglib.ingest.parsers.text_parser import PlainTextParser


def test_select_parser_name_by_extension():
    assert select_parser_name(Path("doc.md")) == "markdown"
    assert select_parser_name(Path("notes.txt")) == "text"
    assert select_parser_name(Path("data.json")) == "text"


def test_create_parser_builtins():
    parser = create_parser("markdown")
    assert isinstance(parser, MarkdownParser)
    parser = create_parser("text")
    assert isinstance(parser, PlainTextParser)
