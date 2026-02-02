from __future__ import annotations

import inspect
import mimetypes
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

from kglib.ingest.parsers.base import Parser


@dataclass(frozen=True)
class ParserRegistration:
    name: str
    factory: Callable[..., Parser]
    extensions: tuple[str, ...] = ()
    mime_types: tuple[str, ...] = ()
    priority: int = 0


_REGISTRY: dict[str, ParserRegistration] = {}
_BUILTINS_REGISTERED = False


def register_parser(
    name: str,
    factory: Callable[[], Parser],
    *,
    extensions: Iterable[str] | None = None,
    mime_types: Iterable[str] | None = None,
    priority: int = 0,
    overwrite: bool = False,
) -> None:
    key = name.strip().lower()
    if not key:
        raise ValueError("Parser name is required")
    if key in _REGISTRY and not overwrite:
        return
    exts = tuple(sorted({ext.lower() for ext in (extensions or []) if ext}))
    mimes = tuple(sorted({mt.lower() for mt in (mime_types or []) if mt}))
    _REGISTRY[key] = ParserRegistration(
        name=key,
        factory=factory,
        extensions=exts,
        mime_types=mimes,
        priority=priority,
    )


def list_parsers() -> list[ParserRegistration]:
    return sorted(_REGISTRY.values(), key=lambda reg: (reg.name, -reg.priority))


def create_parser(name: str, config: dict | None = None) -> Parser:
    key = name.strip().lower()
    registration = _REGISTRY.get(key)
    if registration is None:
        raise ValueError(f"Unknown parser: {name}")
    factory = registration.factory
    if config is not None and _accepts_config(factory):
        return factory(config)
    return factory()


def select_parser_name(path: str | Path) -> str | None:
    p = Path(path)
    ext = p.suffix.lower()
    mime = mimetypes.guess_type(p.name)[0]
    candidates: list[ParserRegistration] = []
    for reg in _REGISTRY.values():
        if ext and ext in reg.extensions:
            candidates.append(reg)
            continue
        if mime and mime.lower() in reg.mime_types:
            candidates.append(reg)
    if not candidates:
        return None
    candidates.sort(key=lambda reg: reg.priority, reverse=True)
    return candidates[0].name


def resolve_parser_name(name: str | None, path: str | Path | None = None) -> str:
    if name and name.lower() != "auto":
        return name.lower()
    if path is not None:
        selected = select_parser_name(path)
        if selected:
            return selected
    if "unstructured" in _REGISTRY:
        return "unstructured"
    if "text" in _REGISTRY:
        return "text"
    raise ValueError("No parser available for auto selection")


def register_builtin_parsers() -> None:
    global _BUILTINS_REGISTERED
    if _BUILTINS_REGISTERED:
        return

    from kglib.ingest.md_parser import MarkdownParser
    from kglib.ingest.parsers.text_parser import PlainTextParser

    register_parser(
        "markdown",
        lambda _cfg=None: MarkdownParser(),
        extensions=(".md", ".markdown"),
        mime_types=("text/markdown",),
        priority=50,
    )
    register_parser(
        "text",
        lambda _cfg=None: PlainTextParser(),
        extensions=(
            ".txt",
            ".log",
            ".rst",
            ".json",
            ".jsonl",
            ".yaml",
            ".yml",
            ".toml",
            ".csv",
            ".tsv",
            ".ini",
            ".cfg",
            ".conf",
        ),
        mime_types=("text/plain", "application/json", "text/csv"),
        priority=10,
    )

    def _unstructured_factory(_cfg=None) -> Parser:
        from kglib.ingest.parsers.unstructured_parser import UnstructuredParser

        return UnstructuredParser()

    register_parser(
        "unstructured",
        _unstructured_factory,
        priority=-10,
    )

    def _model_factory(cfg: dict | None = None) -> Parser:
        from kglib.ingest.parsers.model_parser import ModelParser

        return ModelParser.from_config(cfg or {})

    register_parser(
        "model",
        _model_factory,
        priority=-100,
    )
    _BUILTINS_REGISTERED = True


register_builtin_parsers()


def _accepts_config(factory: Callable[..., Parser]) -> bool:
    try:
        sig = inspect.signature(factory)
    except (TypeError, ValueError):
        return False
    params = list(sig.parameters.values())
    if not params:
        return False
    first = params[0]
    return first.kind in (
        inspect.Parameter.POSITIONAL_ONLY,
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
    )
