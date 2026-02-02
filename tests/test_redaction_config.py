from kglib.ingest.redaction import RedactionConfig, redact_text


def test_redaction_config_accepts_rule_dicts():
    cfg = RedactionConfig(
        replacement_template="[REDACTED:{name}]",
        rules=(
            {"name": "token", "pattern": "tok_[A-Za-z0-9]+"},
        ),
    )
    result = redact_text("token tok_ABC123", cfg)
    assert "[REDACTED:token]" in result.text
