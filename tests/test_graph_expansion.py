"""Unit tests for the expanded knowledge graph and dynamic service operations."""

from unittest.mock import patch

from utils.graph import (
    GRAPH_PATH,
    KnowledgeGraphService,
    _build_local_view,
    _build_view,
    load_knowledge_graph,
)
from utils.image import CONDITION_NAMES, condition_graph_terms
from utils.models import (
    EdgeId,
    EntityType,
    EvidenceState,
    GraphEdgeRecord,
    GraphNodeRecord,
    NodeId,
)


def test_expanded_knowledge_graph_scale() -> None:
    kg = load_knowledge_graph(GRAPH_PATH)
    assert len(kg.nodes) >= 100, f"Expected >= 100 nodes, got {len(kg.nodes)}"
    assert len(kg.edges) >= 150, f"Expected >= 150 edges, got {len(kg.edges)}"


def test_local_graph_view_reuses_cached_fetch_results() -> None:
    graph = load_knowledge_graph(GRAPH_PATH)
    _build_local_view.clear()

    with patch("utils.graph._build_view", wraps=_build_view) as build:
        first = KnowledgeGraphService.build_view(graph, graph.edges)
        second = KnowledgeGraphService.build_view(graph, graph.edges)

    assert first == second
    assert first is not second
    assert build.call_count == 1


def test_expanded_knowledge_graph_node_types() -> None:
    kg = load_knowledge_graph(GRAPH_PATH)
    present_types = {node.entity_type for node in kg.nodes}
    for expected_type in EntityType:
        assert expected_type in present_types, f"Missing entity type: {expected_type}"


def test_expanded_knowledge_graph_edge_referential_integrity() -> None:
    kg = load_knowledge_graph(GRAPH_PATH)
    node_ids = {node.id for node in kg.nodes}
    for edge in kg.edges:
        assert edge.source_id in node_ids, f"Edge {edge.id} source {edge.source_id} not in nodes"
        assert edge.target_id in node_ids, f"Edge {edge.id} target {edge.target_id} not in nodes"


def test_curated_skin_claims_have_sources_and_causality_limits() -> None:
    graph = load_knowledge_graph(GRAPH_PATH)
    node_names = {node.id: node.name for node in graph.nodes}
    skin_names = {
        "Cellulitis",
        "Impetigo",
        "Folliculitis",
        "Tinea Corporis",
        "Cutaneous Larva Migrans",
        "Chickenpox",
        "Shingles",
        "Vibriosis",
        "Onychomycosis",
        "Cutaneous warts",
        "Molluscum contagiosum",
        "Herpes simplex",
    }
    skin_ids = {node_id for node_id, name in node_names.items() if name in skin_names}
    skin_edges = [
        edge
        for edge in graph.edges
        if edge.source_id in skin_ids or edge.target_id in skin_ids
    ]

    assert len(skin_edges) >= 40
    assert all(
        edge.source_title and edge.source_url and edge.source_citation
        for edge in skin_edges
    )
    assert all(
        edge.evidence_state in {EvidenceState.PROPOSED, EvidenceState.LIMITED}
        for edge in skin_edges
    )
    assert all(
        not edge.source_url.endswith("/journal-ref")
        for edge in skin_edges
        if edge.source_url
    )
    assert not {
        "literature_orbital_cellulitis",
        "literature_dissecting_cellulitis_of_the_scalp",
    } & {node.id for node in graph.nodes}

    climate_edge = next(
        edge for edge in skin_edges if edge.id == "curated_impetigo_hot_humid_climate"
    )
    assert climate_edge.evidence_state is EvidenceState.LIMITED
    assert "does not establish that weather caused a case" in (
        climate_edge.limitations or ""
    )
    cattle_edge = next(
        edge
        for edge in skin_edges
        if edge.id == "curated_cattle_hookworm_larva_migrans"
    )
    assert cattle_edge.evidence_state is EvidenceState.PROPOSED
    assert "local cattle breed" in (cattle_edge.limitations or "")
    transmission_edge = next(
        edge
        for edge in skin_edges
        if edge.id == "curated_shingles_can_transmit_chickenpox"
    )
    assert "not shingles" in (transmission_edge.limitations or "")


def test_every_photo_label_resolves_to_existing_graph_concepts() -> None:
    graph = load_knowledge_graph(GRAPH_PATH)
    graph_names = {
        value.casefold()
        for node in graph.nodes
        for value in (node.name, *node.aliases)
    }

    for label in CONDITION_NAMES.values():
        assert all(
            term.casefold() in graph_names for term in condition_graph_terms(label)
        ), label


def test_knowledge_graph_service_add_nodes_and_edges() -> None:
    service = KnowledgeGraphService()
    initial_data = service.load()
    initial_node_count = len(initial_data.nodes)
    initial_edge_count = len(initial_data.edges)

    new_node1 = GraphNodeRecord(
        id=NodeId("test_chemical_a"),
        name="Test Chemical A",
        entity_type=EntityType.CHEMICAL,
        description="A test chemical",
    )
    new_node2 = GraphNodeRecord(
        id=NodeId("test_condition_b"),
        name="Test Condition B",
        entity_type=EntityType.CONDITION,
        description="A test condition",
    )
    new_edge = GraphEdgeRecord(
        id=EdgeId("test_edge_1"),
        source_id=NodeId("test_chemical_a"),
        target_id=NodeId("test_condition_b"),
        relationship="triggers",
        evidence_state=EvidenceState.PROPOSED,
        summary="Test relationship",
    )

    updated = service.add_nodes_and_edges([new_node1, new_node2], [new_edge], persist=False)
    assert len(updated.nodes) == initial_node_count + 2
    assert len(updated.edges) == initial_edge_count + 1

    # Adding again should avoid duplicate IDs
    duplicate_add = service.add_nodes_and_edges([new_node1], [new_edge], persist=False)
    assert len(duplicate_add.nodes) == initial_node_count + 2
    assert len(duplicate_add.edges) == initial_edge_count + 1
