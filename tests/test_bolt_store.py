import pytest

from kglib.store.bolt_store import safe_label


def test_safe_label_accepts_valid():
    assert safe_label("Node") == "Node"
    assert safe_label("node_1") == "node_1"


def test_safe_label_rejects_invalid():
    with pytest.raises(ValueError):
        safe_label("1Bad")
    with pytest.raises(ValueError):
        safe_label("bad-label")
