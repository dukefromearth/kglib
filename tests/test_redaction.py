from kglib.ingest.redaction import RedactionConfig, redact_text


def test_redaction_masks_sensitive_values():
    text = (
        "Email alice@example.com and call 415-555-1234. "
        "SSN 123-45-6789. Card 4242 4242 4242 4242."
    )
    result = redact_text(text, RedactionConfig.default())

    assert result.redacted
    assert result.counts.get("email") == 1
    assert result.counts.get("phone") == 1
    assert result.counts.get("ssn") == 1
    assert result.counts.get("credit_card") == 1
    assert "alice@example.com" not in result.text
    assert "415-555-1234" not in result.text
    assert "123-45-6789" not in result.text
