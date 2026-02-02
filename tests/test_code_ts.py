from pathlib import Path

from kglib.ingest.code_ts import TypeScriptSymbolExtractor


def test_ts_extractor_defines_and_calls(tmp_path: Path):
    src = tmp_path / "example.ts"
    src.write_text(
        """
function helper() {
  return 1;
}

export function foo() {
  helper();
}

const arrow = () => helper();

class A {
  helper() { return 2; }
  method() { return this.helper(); }
}
""",
        encoding="utf-8",
    )
    extractor = TypeScriptSymbolExtractor(tmp_path)
    nodes, edges, _ = extractor.extract_file(src)

    node_by_qual = {n.properties.get("qualname"): n for n in nodes}
    assert "example.foo" in node_by_qual
    assert "example.arrow" in node_by_qual
    assert "example.A.helper" in node_by_qual
    assert "example.A.method" in node_by_qual

    calls = {(e.src, e.dst) for e in edges if e.type == "CALLS"}
    assert (node_by_qual["example.foo"].id, node_by_qual["example.helper"].id) in calls
    assert (node_by_qual["example.A.method"].id, node_by_qual["example.A.helper"].id) in calls


def test_ts_extractor_captures_types(tmp_path: Path):
    src = tmp_path / "types.ts"
    src.write_text(
        """
export interface IFace { ping(): number; }
export type ID = string | number;
export enum Color { Red, Blue }
export namespace NS { export function nsFunc() { return 1; } }
""",
        encoding="utf-8",
    )
    extractor = TypeScriptSymbolExtractor(tmp_path)
    nodes, _edges, _ = extractor.extract_file(src)
    node_types = {n.type for n in nodes}
    assert {"Interface", "TypeAlias", "Enum", "Namespace"}.issubset(node_types)


def test_ts_extractor_captures_default_export(tmp_path: Path):
    src = tmp_path / "default.ts"
    src.write_text(
        """
export default function() {
  return 1;
}
""",
        encoding="utf-8",
    )
    extractor = TypeScriptSymbolExtractor(tmp_path)
    nodes, _edges, _ = extractor.extract_file(src)
    qualnames = {n.properties.get("qualname") for n in nodes}
    assert "default.default" in qualnames
