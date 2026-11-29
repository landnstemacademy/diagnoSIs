from collections.abc import Sequence
from pathlib import Path

import pytest

from utils.graph import parse_knowledge_graph
from utils.vector_store import (
    EMBEDDING_DIMENSIONS,
    SQLiteKnowledgeGraphIndex,
    VectorIndexNotReadyError,
)


class KeywordEmbedder:
    def embed(self, texts: Sequence[str], task_type: str) -> list[list[float]]:
        vectors = []
        for text in texts:
            vector = [0.0] * EMBEDDING_DIMENSIONS
            vector[0 if "flood" in text.lower() else 1] = 1.0
            vectors.append(vector)
        return vectors


def _graph(flood_summary: str = "Flood exposure"):
    return parse_knowledge_graph(
        {
            "nodes": [
                {"id": "condition", "name": "Condition", "entity_type": "condition"},
                {"id": "region", "name": "Region", "entity_type": "region"},
                {"id": "chemical", "name": "Chemical", "entity_type": "chemical"},
            ],
            "edges": [
                {
                    "id": "flood_edge",
                    "source": "condition",
                    "target": "region",
                    "relationship": "associated_with",
                    "summary": flood_summary,
                },
                {
                    "id": "chemical_edge",
                    "source": "chemical",
                    "target": "condition",
                    "relationship": "affects",
                    "summary": "Chemical exposure",
                },
            ],
        }
    )


def test_index_requires_a_built_graph_and_ranks_vector_matches(tmp_path: Path) -> None:
    index = SQLiteKnowledgeGraphIndex(tmp_path / "vectors.db")
    graph = _graph()

    with pytest.raises(VectorIndexNotReadyError):
        index.search(graph, "flood exposure", KeywordEmbedder())

    assert index.build(graph, KeywordEmbedder()) == 2
    assert index.search(graph, "flood exposure", KeywordEmbedder()) == (
        "flood_edge",
        "chemical_edge",
    )


def test_index_detects_changed_graph_and_updates_incrementally(tmp_path: Path) -> None:
    index = SQLiteKnowledgeGraphIndex(tmp_path / "vectors.db")
    embedder = KeywordEmbedder()
    initial = _graph()
    updated = _graph("Chemical exposure after flooding")

    index.build(initial, embedder)
    with pytest.raises(VectorIndexNotReadyError):
        index.search(updated, "flood exposure", embedder)

    assert index.build(updated, embedder) == 2
    assert index.search(updated, "flood exposure", embedder)[0] == "flood_edge"
