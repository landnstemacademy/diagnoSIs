"""Loads the generated graph and builds the drawable view."""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import streamlit as st

from utils.entities import Entity, FetchContext, entity_from_record
from utils.models import (
    ClaimFilters,
    EdgeId,
    EntityType,
    EvidenceState,
    FetchStatus,
    GraphEdgeRecord,
    GraphNodeRecord,
    KnowledgeGraphData,
    NodeId,
    NodeShape,
)

GRAPH_PATH = Path(__file__).resolve().parents[1] / "data" / "knowledge_graph.json"


class GraphDataError(ValueError):
    """Raised when the generated graph file is malformed."""


@dataclass(frozen=True, slots=True)
class GraphNode:
    """One entity ready to be drawn."""

    id: NodeId
    label: str
    entity_type: EntityType
    color: str
    shape: NodeShape
    size: int
    fetch_status: FetchStatus
    fetch_source: str
    fetch_record_count: int
    fetch_message: str | None
    fetch_records: tuple[object, ...]


@dataclass(frozen=True, slots=True)
class GraphEdge:
    """One relationship ready to be drawn and inspected."""

    record: GraphEdgeRecord
    source: Entity
    target: Entity
    label: str
    state: EvidenceState


@dataclass(frozen=True, slots=True)
class GraphView:
    """Everything the graph renderer needs."""

    nodes: tuple[GraphNode, ...]
    edges: tuple[GraphEdge, ...]


class KnowledgeGraphService:
    """Loads the generated graph file and filters it for display."""

    def __init__(self, graph_path: Path = GRAPH_PATH) -> None:
        self._graph_path = graph_path

    def build_semantic_index(self, api_key: str) -> int:
        """Index the current graph locally using Gemini retrieval embeddings."""
        from utils.vector_store import GeminiTextEmbedder, SQLiteKnowledgeGraphIndex

        index = SQLiteKnowledgeGraphIndex(self._vector_index_path)
        return index.build(self.load(), GeminiTextEmbedder(api_key))

    def semantic_search(
        self, data: KnowledgeGraphData, query: str, api_key: str, limit: int = 100
    ) -> tuple[EdgeId, ...]:
        """Find graph claims by meaning instead of exact word matches."""
        from utils.vector_store import GeminiTextEmbedder, SQLiteKnowledgeGraphIndex

        index = SQLiteKnowledgeGraphIndex(self._vector_index_path)
        return index.search(data, query, GeminiTextEmbedder(api_key), limit)

    @property
    def _vector_index_path(self) -> Path:
        return self._graph_path.with_name("knowledge_graph_vectors.db")

    def load(self) -> KnowledgeGraphData:
        # Session cache keeps runtime AI additions isolated until explicit disk persist.
        try:
            import streamlit as st

            if "custom_knowledge_graph_data" in st.session_state:
                session_data = st.session_state["custom_knowledge_graph_data"]
                if isinstance(session_data, KnowledgeGraphData):
                    return session_data
        except (ImportError, AttributeError, KeyError):
            pass
        return load_knowledge_graph(self._graph_path)

    def save(self, data: KnowledgeGraphData, persist: bool = False) -> None:
        try:
            import streamlit as st

            st.session_state["custom_knowledge_graph_data"] = data
        except (ImportError, AttributeError, KeyError):
            pass

        if persist:
            raw = {
                "title": data.title,
                "description": data.description,
                "generated_at": data.generated_at,
                "model": data.model,
                "nodes": [
                    {
                        "id": node.id,
                        "name": node.name,
                        "entity_type": str(node.entity_type),
                        "aliases": list(node.aliases),
                        "description": node.description,
                        "external_ids": dict(node.external_ids),
                    }
                    for node in data.nodes
                ],
                "edges": [
                    {
                        "id": edge.id,
                        "source": edge.source_id,
                        "target": edge.target_id,
                        "relationship": edge.relationship,
                        "evidence_state": str(edge.evidence_state),
                        "summary": edge.summary,
                        "source_title": edge.source_title,
                        "source_url": edge.source_url,
                        "source_citation": edge.source_citation,
                        "supporting_text": edge.supporting_text,
                        "study_type": edge.study_type,
                        "population": edge.population,
                        "region": edge.region,
                        "time_period": edge.time_period,
                        "exposure_route": edge.exposure_route,
                        "result_direction": edge.result_direction,
                        "limitations": edge.limitations,
                        "reviewer": edge.reviewer,
                        "review_date": edge.review_date,
                        "review_notes": edge.review_notes,
                    }
                    for edge in data.edges
                ],
            }
            self._graph_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")

    def add_nodes_and_edges(
        self,
        new_nodes: list[GraphNodeRecord],
        new_edges: list[GraphEdgeRecord],
        persist: bool = False,
    ) -> KnowledgeGraphData:
        current = self.load()
        existing_nodes = {node.id: node for node in current.nodes}
        for node in new_nodes:
            if node.id not in existing_nodes:
                existing_nodes[node.id] = node

        existing_edges = {edge.id: edge for edge in current.edges}
        for edge in new_edges:
            if (
                edge.source_id in existing_nodes
                and edge.target_id in existing_nodes
                and edge.id not in existing_edges
            ):
                existing_edges[edge.id] = edge

        updated = KnowledgeGraphData(
            title=current.title,
            description=current.description,
            generated_at=current.generated_at,
            model=current.model,
            nodes=tuple(existing_nodes.values()),
            edges=tuple(existing_edges.values()),
        )
        self.save(updated, persist=persist)
        return updated

    @staticmethod
    def available_states(data: KnowledgeGraphData) -> tuple[EvidenceState, ...]:
        return tuple(
            state
            for state in EvidenceState
            if any(edge.evidence_state == state for edge in data.edges)
        )

    @staticmethod
    def available_entity_types(data: KnowledgeGraphData) -> tuple[EntityType, ...]:
        return tuple(
            entity_type
            for entity_type in EntityType
            if any(node.entity_type == entity_type for node in data.nodes)
        )

    @staticmethod
    def filter_edges(
        data: KnowledgeGraphData, filters: ClaimFilters
    ) -> tuple[GraphEdgeRecord, ...]:
        node_map = {node.id: node for node in data.nodes}
        search = filters.search.strip().lower()
        filtered = []
        for edge in data.edges:
            if (
                filters.evidence_states is not None
                and edge.evidence_state not in filters.evidence_states
            ):
                continue
            source = node_map.get(edge.source_id)
            target = node_map.get(edge.target_id)
            if source is None or target is None:
                continue
            if (
                filters.entity_types is not None
                and source.entity_type not in filters.entity_types
                and target.entity_type not in filters.entity_types
            ):
                continue
            if search and search not in _search_text(edge, source, target):
                continue
            filtered.append(edge)
        return tuple(filtered)

    @staticmethod
    def build_view(
        data: KnowledgeGraphData,
        edges: tuple[GraphEdgeRecord, ...],
        context: FetchContext | None = None,
    ) -> GraphView:
        if context is None:
            return _build_local_view(data, edges)
        return _build_view(data, edges, context)


@st.cache_data(show_spinner=False, max_entries=8)
def _build_local_view(
    data: KnowledgeGraphData,
    edges: tuple[GraphEdgeRecord, ...],
) -> GraphView:
    return _build_view(data, edges, None)


def _build_view(
    data: KnowledgeGraphData,
    edges: tuple[GraphEdgeRecord, ...],
    context: FetchContext | None,
) -> GraphView:
    # Default to local-only registry for bulk graph layout to prevent blocking remote API roundtrips.
    from utils.entities import create_local_registry

    fetch_context = (
        context
        if context is not None
        else FetchContext(providers=create_local_registry())
    )
    node_map = {node.id: entity_from_record(node) for node in data.nodes}
    graph = nx.MultiDiGraph()
    for edge in edges:
        source = node_map[edge.source_id]
        target = node_map[edge.target_id]
        graph.add_node(source.id, entity=source)
        graph.add_node(target.id, entity=target)
        graph.add_edge(
            source.id,
            target.id,
            key=edge.id,
            edge=edge,
        )

    degrees = dict(graph.degree())
    nodes: dict[NodeId, GraphNode] = {}
    for node_id, node_data in graph.nodes(data=True):
        entity = node_data["entity"]
        fetch = entity.fetch(fetch_context)
        nodes[node_id] = GraphNode(
            id=entity.id,
            label=entity.name,
            entity_type=entity.entity_type,
            color=entity.node_color,
            shape=entity.node_shape,
            size=12 + min(degrees[node_id] * 3, 18),
            fetch_status=fetch.status,
            fetch_source=fetch.source,
            fetch_record_count=len(fetch.records),
            fetch_message=fetch.message,
            fetch_records=fetch.records,
        )

    view_edges = tuple(
        GraphEdge(
            record=edge_data["edge"],
            source=node_map[edge_data["edge"].source_id],
            target=node_map[edge_data["edge"].target_id],
            label=edge_data["edge"].relationship_label,
            state=edge_data["edge"].evidence_state,
        )
        for _, _, edge_data in graph.edges(data=True)
    )
    return GraphView(tuple(nodes.values()), view_edges)


def load_knowledge_graph(path: Path = GRAPH_PATH) -> KnowledgeGraphData:
    """Reads the JSON graph generated by generate_graph.py."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise GraphDataError("Knowledge graph file must contain a JSON object")
    return parse_knowledge_graph(raw)


def parse_knowledge_graph(raw: Mapping[str, object]) -> KnowledgeGraphData:
    """Validates one graph object and converts it to typed records."""
    nodes = tuple(_parse_node(item) for item in _records(raw, "nodes"))
    node_ids = {node.id for node in nodes}
    edges = tuple(_parse_edge(item) for item in _records(raw, "edges"))
    for edge in edges:
        if edge.source_id not in node_ids or edge.target_id not in node_ids:
            raise GraphDataError(f"Unknown node on edge {edge.id}")
    return KnowledgeGraphData(
        title=_optional_text(raw, "title") or "Knowledge graph",
        description=_optional_text(raw, "description"),
        generated_at=_optional_text(raw, "generated_at") or "",
        model=_optional_text(raw, "model") or "",
        nodes=nodes,
        edges=edges,
    )


def _records(raw: Mapping[str, object], key: str) -> tuple[Mapping[str, object], ...]:
    value = raw.get(key)
    if not isinstance(value, list):
        raise GraphDataError(f"Graph key {key} must be a list")
    if not all(isinstance(item, dict) for item in value):
        raise GraphDataError(f"Every item in {key} must be an object")
    return tuple(value)


def _text(record: Mapping[str, object], field: str) -> str:
    value = record.get(field)
    if not isinstance(value, str) or not value:
        raise GraphDataError(f"Missing text field {field}")
    return value


def _optional_text(record: Mapping[str, object], field: str) -> str | None:
    value = record.get(field)
    if value is None:
        return None
    if not isinstance(value, str):
        raise GraphDataError(f"Field {field} must be text or null")
    return value


def _text_tuple(record: Mapping[str, object], field: str) -> tuple[str, ...]:
    value = record.get(field)
    if value is None:
        return ()
    if not isinstance(value, list):
        raise GraphDataError(f"Field {field} must be a list")
    return tuple(str(item) for item in value)


def _external_ids(record: Mapping[str, object]) -> dict[str, str]:
    value = record.get("external_ids")
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise GraphDataError("Field external_ids must be an object")
    return {str(key): str(item) for key, item in value.items()}


def _parse_node(record: Mapping[str, object]) -> GraphNodeRecord:
    return GraphNodeRecord(
        id=NodeId(_text(record, "id")),
        name=_text(record, "name"),
        entity_type=EntityType(_text(record, "entity_type")),
        aliases=_text_tuple(record, "aliases"),
        description=_optional_text(record, "description"),
        external_ids=_external_ids(record),
    )


def _parse_edge(record: Mapping[str, object]) -> GraphEdgeRecord:
    state = _optional_text(record, "evidence_state") or EvidenceState.PROPOSED
    return GraphEdgeRecord(
        id=EdgeId(_text(record, "id")),
        source_id=NodeId(_text(record, "source")),
        target_id=NodeId(_text(record, "target")),
        relationship=_text(record, "relationship"),
        evidence_state=EvidenceState(state),
        summary=_optional_text(record, "summary"),
        source_title=_optional_text(record, "source_title"),
        source_url=_optional_text(record, "source_url"),
        source_citation=_optional_text(record, "source_citation"),
        supporting_text=_optional_text(record, "supporting_text"),
        study_type=_optional_text(record, "study_type"),
        population=_optional_text(record, "population"),
        region=_optional_text(record, "region"),
        time_period=_optional_text(record, "time_period"),
        exposure_route=_optional_text(record, "exposure_route"),
        result_direction=_optional_text(record, "result_direction"),
        limitations=_optional_text(record, "limitations"),
        reviewer=_optional_text(record, "reviewer"),
        review_date=_optional_text(record, "review_date"),
        review_notes=_optional_text(record, "review_notes"),
    )


def _search_text(
    edge: GraphEdgeRecord, source: GraphNodeRecord, target: GraphNodeRecord
) -> str:
    values = (
        source.name,
        target.name,
        edge.relationship,
        edge.summary,
        edge.supporting_text,
        edge.source_title,
        edge.source_citation,
        edge.region,
        edge.population,
        edge.limitations,
    )
    return " ".join(value for value in values if value).lower()
