from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from kglib.core.models import DocumentChunk, EntityMention, ExtractionResult, RelationMention
from kglib.ingest.linker.simple_linker import SimpleFuzzyLinker
from kglib.ingest.pipeline import IngestPipeline
from kglib.retrieval.simple_retriever import SimpleGraphRetriever
from kglib.store.memory_store import InMemoryGraphStore


class PlainTextParser:
    def parse(self, path: str | Path) -> List[DocumentChunk]:
        text = Path(path).read_text()
        return [DocumentChunk(id=Path(path).stem, text=text, metadata={"source_id": str(path)})]


class IncidentDomainExtractor:
    def extract(self, chunks: List[DocumentChunk]) -> ExtractionResult:
        entities: List[EntityMention] = []
        relations: List[RelationMention] = []

        for chunk in chunks:
            current_service: Optional[str] = None
            current_team: Optional[str] = None
            current_incident: Optional[str] = None
            current_policy: Optional[str] = None
            current_component_label: Optional[str] = None

            for raw_line in chunk.text.splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue

                key, value = _split_kv(line)
                if key == "service":
                    current_service = value
                    current_component_label = "Service"
                    entities.append(_entity(value, "Service", chunk))
                    continue
                if key == "database":
                    current_service = value
                    current_component_label = "Database"
                    entities.append(_entity(value, "Database", chunk))
                    continue
                if key == "team":
                    current_team = value
                    entities.append(_entity(value, "Team", chunk))
                    continue
                if key == "incident":
                    current_incident = value
                    entities.append(_entity(value, "Incident", chunk))
                    continue
                if key == "policy":
                    current_policy = value
                    entities.append(_entity(value, "Policy", chunk))
                    continue
                if key == "customer":
                    entities.append(_entity(value, "Customer", chunk))
                    if current_incident:
                        relations.append(_relation(current_incident, value, "AFFECTS", chunk))
                    continue
                if key == "summary":
                    # Optional: could store summary on incident later.
                    continue

                if key == "depends on":
                    label = _label_for_component(value)
                    entities.append(_entity(value, label, chunk))
                    if current_service:
                        relations.append(_relation(current_service, value, "DEPENDS_ON", chunk))
                    continue
                if key == "owned by":
                    entities.append(_entity(value, "Team", chunk))
                    if current_service:
                        relations.append(_relation(value, current_service, "OWNS", chunk))
                    continue
                if key == "owns":
                    label = current_component_label or _label_for_component(value)
                    entities.append(_entity(value, label, chunk))
                    if current_team:
                        relations.append(_relation(current_team, value, "OWNS", chunk))
                    continue
                if key == "impacted":
                    label = _label_for_component(value)
                    entities.append(_entity(value, label, chunk))
                    if current_incident:
                        relations.append(_relation(current_incident, value, "IMPACTS", chunk))
                    continue
                if key == "applies to":
                    entities.append(_entity(value, "Service", chunk))
                    if current_policy:
                        relations.append(_relation(current_policy, value, "APPLIES_TO", chunk))
                    continue

        return ExtractionResult(entities=entities, relations=relations)


def _split_kv(line: str) -> tuple[str, str]:
    if ":" not in line:
        return line.strip().lower(), ""
    key, value = line.split(":", 1)
    return key.strip().lower(), value.strip()


def _entity(text: str, label: str, chunk: DocumentChunk) -> EntityMention:
    return EntityMention(
        text=text,
        label=label,
        metadata={"chunk_id": chunk.id, "source_id": chunk.metadata.get("source_id")},
    )


def _relation(src: str, dst: str, rel: str, chunk: DocumentChunk) -> RelationMention:
    return RelationMention(
        src_text=src,
        dst_text=dst,
        relation=rel,
        metadata={"chunk_id": chunk.id, "source_id": chunk.metadata.get("source_id")},
    )


def _label_for_component(name: str) -> str:
    lowered = name.lower()
    if "db" in lowered or "database" in lowered:
        return "Database"
    if "service" in lowered or "api" in lowered:
        return "Service"
    return "Component"


def main() -> None:
    data_dir = Path(__file__).parent / "data" / "incident"
    parser = PlainTextParser()
    extractor = IncidentDomainExtractor()
    linker = SimpleFuzzyLinker()
    store = InMemoryGraphStore()

    pipeline = IngestPipeline(parser, extractor, linker, store)
    for path in data_dir.glob("*.txt"):
        pipeline.ingest_path(path)

    graph = store.dump()
    print(f"Nodes: {len(graph['nodes'])}, Edges: {len(graph['edges'])}")

    retriever = SimpleGraphRetriever(store)
    result = retriever.retrieve("Payments API", k=5)
    print("Retrieved nodes:", [node.id for node in result.nodes])
    print("Retrieved edges:", [edge.id for edge in result.edges])


if __name__ == "__main__":
    main()
