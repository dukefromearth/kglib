from kglib.core.models import Node
from kglib.vector.indexer import NodeVectorIndexer


class DummyEmbedder:
    def __init__(self, vectors):
        self._vectors = vectors

    def embed(self, texts):
        return self._vectors


class DummyStore:
    def upsert(self, id, vector, metadata):
        return None


def test_indexer_raises_on_mismatched_vectors():
    nodes = [Node(id="A", type="Entity"), Node(id="B", type="Entity")]
    embedder = DummyEmbedder([[0.0, 1.0]])
    indexer = NodeVectorIndexer(DummyStore(), embedder)
    try:
        indexer.index_nodes(nodes)
        assert False, "Expected ValueError for mismatched embeddings"
    except ValueError as exc:
        assert "mismatched" in str(exc)
