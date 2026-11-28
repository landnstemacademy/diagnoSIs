"""Unit tests for the expanded knowledge graph and dynamic service operations."""

from utils.graph import GRAPH_PATH, KnowledgeGraphService, load_knowledge_graph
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
