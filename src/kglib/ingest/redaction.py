from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Pattern


@dataclass(frozen=True)
class RedactionRule:
    name: str
    pattern: Pattern[str] | str
    replacement: str | None = None
    validator: Callable[[str], bool] | None = None

    def __post_init__(self) -> None:
        if isinstance(self.pattern, str):
            compiled = re.compile(self.pattern)
            object.__setattr__(self, "pattern", compiled)


@dataclass(frozen=True)
class RedactionConfig:
    enabled: bool = True
    replacement_template: str = "[REDACTED:{name}]"
    rules: tuple[RedactionRule, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "rules", _coerce_rules(self.rules))

    @classmethod
    def default(cls, replacement_template: str | None = None) -> "RedactionConfig":
        template = replacement_template or cls.replacement_template
        rules = (
            _rule("email", r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", template),
            _rule(
                "phone",
                r"\b(?:\+?1[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?)\d{3}[\s.-]?\d{4}\b",
                template,
            ),
            _rule("ssn", r"\b\d{3}-\d{2}-\d{4}\b", template),
            _rule(
                "credit_card",
                r"\b(?:\d[ -]*?){13,19}\b",
                template,
                validator=_luhn_check,
            ),
            _rule("aws_access_key", r"\bAKIA[0-9A-Z]{16}\b", template),
            _rule("api_token", r"\b(?:sk|pk|api)_?[A-Za-z0-9_-]{16,}\b", template),
        )
        return cls(replacement_template=template, rules=rules)


@dataclass
class RedactionResult:
    text: str
    counts: dict[str, int]

    @property
    def redacted(self) -> bool:
        return any(count > 0 for count in self.counts.values())


def redact_text(text: str, config: RedactionConfig | None = None) -> RedactionResult:
    cfg = config or RedactionConfig.default()
    if not cfg.enabled or not cfg.rules:
        return RedactionResult(text=text, counts={})
    redacted = text
    counts: dict[str, int] = {}
    for rule in cfg.rules:
        if not rule.pattern:
            continue
        replacement = rule.replacement or cfg.replacement_template.format(name=rule.name)

        def _repl(match: re.Match[str]) -> str:
            value = match.group(0)
            if rule.validator is not None and not rule.validator(value):
                return value
            counts[rule.name] = counts.get(rule.name, 0) + 1
            return replacement

        redacted = rule.pattern.sub(_repl, redacted)
    return RedactionResult(text=redacted, counts=counts)


def _rule(
    name: str,
    pattern: str,
    template: str,
    validator: Callable[[str], bool] | None = None,
) -> RedactionRule:
    compiled = re.compile(pattern)
    replacement = template.format(name=name)
    return RedactionRule(name=name, pattern=compiled, replacement=replacement, validator=validator)


def _coerce_rules(rules: tuple[RedactionRule, ...] | list[RedactionRule | dict]) -> tuple[RedactionRule, ...]:
    if isinstance(rules, tuple):
        values = list(rules)
    else:
        values = list(rules or [])
    coerced: list[RedactionRule] = []
    for rule in values:
        if isinstance(rule, RedactionRule):
            coerced.append(rule)
        elif isinstance(rule, dict):
            coerced.append(RedactionRule(**rule))
        else:
            raise TypeError("Redaction rules must be RedactionRule or dict")
    return tuple(coerced)


def _luhn_check(value: str) -> bool:
    digits = [int(ch) for ch in re.sub(r"\D", "", value) if ch.isdigit()]
    if not digits or len(digits) < 13:
        return False
    checksum = 0
    parity = len(digits) % 2
    for idx, digit in enumerate(digits):
        if idx % 2 == parity:
            digit *= 2
            if digit > 9:
                digit -= 9
        checksum += digit
    return checksum % 10 == 0
