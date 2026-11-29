"""SQLite vector index for semantic retrieval over knowledge-graph claims."""

from __future__ import annotations

import hashlib
import math
import sqlite3
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path
from typing import Protocol

import sqlite_vec
from google import genai
from google.genai import errors, types

from utils.models import EdgeId, GraphEdgeRecord, GraphNodeRecord, KnowledgeGraphData

EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIMENSIONS = 768
EMBEDDING_BATCH_SIZE = 64


class TextEmbedder(Protocol):
    def embed(self, texts: Sequence[str], task_type: str) -> list[list[float]]:
        """Return one embedding for each input text."""


class GeminiTextEmbedder:
    """Produces retrieval embeddings through the configured Gemini API key."""

    def __init__(self, api_key: str) -> None:
        if not api_key.strip():
            raise ValueError("A Gemini API key is required to build semantic search.")
        self._client = genai.Client(api_key=api_key.strip())

    def embed(self, texts: Sequence[str], task_type: str) -> list[list[float]]:
        try:
            response = self._client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=list(texts),
                config=types.EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=EMBEDDING_DIMENSIONS,
                ),
            )
        except errors.APIError as exc:
            raise RuntimeError(f"Gemini embedding request failed: {exc}") from exc
        if response.embeddings is None or len(response.embeddings) != len(texts):
            raise RuntimeError("Gemini returned an incomplete embedding response.")
        return [list(embedding.values or []) for embedding in response.embeddings]


class VectorIndexNotReadyError(RuntimeError):
    """Raised when semantic search is requested before indexing this graph."""


class SQLiteKnowledgeGraphIndex:
    """Stores graph-edge embeddings in a small, local sqlite-vec database."""

    def __init__(self, path: Path) -> None:
        self._path = path

    def build(self, data: KnowledgeGraphData, embedder: TextEmbedder) -> int:
        """Create or incrementally update embeddings for every graph edge."""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        node_map = {node.id: node for node in data.nodes}
        documents = {
            str(edge.id): _edge_document(
                edge, node_map[edge.source_id], node_map[edge.target_id]
            )
            for edge in data.edges
        }
        hashes = {edge_id: _content_hash(text) for edge_id, text in documents.items()}

        with closing(self._connect()) as connection:
            existing = {
                edge_id: (rowid, content_hash)
                for rowid, edge_id, content_hash in connection.execute(
                    "SELECT rowid, edge_id, content_hash FROM graph_edge_documents"
                )
            }
            changed = [
                edge_id
                for edge_id, content_hash in hashes.items()
                if edge_id not in existing or existing[edge_id][1] != content_hash
            ]
            embeddings: dict[str, list[float]] = {}
            for start in range(0, len(changed), EMBEDDING_BATCH_SIZE):
                batch_ids = changed[start : start + EMBEDDING_BATCH_SIZE]
                batch = embedder.embed(
                    [documents[edge_id] for edge_id in batch_ids],
                    "RETRIEVAL_DOCUMENT",
                )
                _validate_embeddings(batch, len(batch_ids))
                embeddings.update(zip(batch_ids, batch, strict=True))

            with connection:
                for edge_id, (rowid, _) in existing.items():
                    if edge_id not in hashes or edge_id in embeddings:
                        connection.execute(
                            "DELETE FROM graph_edge_vectors WHERE rowid = ?", (rowid,)
                        )
                        connection.execute(
                            "DELETE FROM graph_edge_documents WHERE rowid = ?", (rowid,)
                        )
                for edge_id, vector in embeddings.items():
                    cursor = connection.execute(
                        "INSERT INTO graph_edge_documents (edge_id, content_hash) VALUES (?, ?)",
                        (edge_id, hashes[edge_id]),
                    )
                    connection.execute(
                        "INSERT INTO graph_edge_vectors (rowid, embedding) VALUES (?, ?)",
                        (cursor.lastrowid, sqlite_vec.serialize_float32(vector)),
                    )
        return len(documents)

    def search(
        self,
        data: KnowledgeGraphData,
        query: str,
        embedder: TextEmbedder,
        limit: int = 100,
    ) -> tuple[EdgeId, ...]:
        """Return the closest matching edge IDs, ranked by vector distance."""
        if not query.strip():
            return ()
        if limit < 1:
            raise ValueError("Search limit must be positive.")
        with closing(self._connect()) as connection:
            indexed = {
                edge_id: content_hash
                for edge_id, content_hash in connection.execute(
                    "SELECT edge_id, content_hash FROM graph_edge_documents"
                )
            }
            node_map = {node.id: node for node in data.nodes}
            current = {
                str(edge.id): _content_hash(
                    _edge_document(
                        edge, node_map[edge.source_id], node_map[edge.target_id]
                    )
                )
                for edge in data.edges
            }
            if indexed != current:
                raise VectorIndexNotReadyError(
                    "The semantic index is missing or out of date. Build/update it first."
                )

            query_vectors = embedder.embed([query], "RETRIEVAL_QUERY")
            _validate_embeddings(query_vectors, 1)
            matches = connection.execute(
                """
                SELECT documents.edge_id
                FROM graph_edge_vectors AS vectors
                JOIN graph_edge_documents AS documents ON documents.rowid = vectors.rowid
                WHERE vectors.embedding MATCH ? AND k = ?
                ORDER BY vectors.distance
                """,
                (sqlite_vec.serialize_float32(query_vectors[0]), limit),
            )
            return tuple(EdgeId(edge_id) for (edge_id,) in matches)

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self._path)
        try:
            connection.enable_load_extension(True)
            sqlite_vec.load(connection)
            connection.enable_load_extension(False)
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS graph_edge_documents (
                    rowid INTEGER PRIMARY KEY AUTOINCREMENT,
                    edge_id TEXT NOT NULL UNIQUE,
                    content_hash TEXT NOT NULL
                )
                """
            )
            connection.execute(
                f"""
                CREATE VIRTUAL TABLE IF NOT EXISTS graph_edge_vectors
                USING vec0(embedding float[{EMBEDDING_DIMENSIONS}])
                """
            )
        except OSError, sqlite3.Error:
            connection.close()
            raise
        return connection


def _edge_document(
    edge: GraphEdgeRecord, source: GraphNodeRecord, target: GraphNodeRecord
) -> str:
    values = (
        f"Subject: {source.name} ({source.entity_type.value})",
        f"Relationship: {edge.relationship.replace('_', ' ')}",
        f"Object: {target.name} ({target.entity_type.value})",
        edge.summary,
        edge.supporting_text,
        edge.source_title,
        edge.source_citation,
        edge.study_type,
        edge.population,
        edge.region,
        edge.time_period,
        edge.exposure_route,
        edge.result_direction,
        edge.limitations,
    )
    return "\n".join(value for value in values if value)


def _content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _validate_embeddings(embeddings: Sequence[Sequence[float]], expected: int) -> None:
    if len(embeddings) != expected:
        raise ValueError(f"Expected {expected} embeddings, received {len(embeddings)}.")
    for vector in embeddings:
        if len(vector) != EMBEDDING_DIMENSIONS:
            raise ValueError(
                f"Expected {EMBEDDING_DIMENSIONS} embedding dimensions, received {len(vector)}."
            )
        if not all(math.isfinite(value) for value in vector):
            raise ValueError("Embedding values must be finite numbers.")
