"""Unit tests for geospatial projections and state centroids."""

from utils.geo import (
    STATE_CENTROIDS,
    build_geospatial_graph_data,
    get_state_centroid,
    hex_to_rgb,
)
from utils.models import (
    EdgeId,
    EntityType,
    EvidenceState,
    GraphEdgeRecord,
    GraphNodeRecord,
    KnowledgeGraphData,
    NodeId,
)


def test_state_centroids() -> None:
    tn = get_state_centroid("Tennessee")
    assert tn is not None
    assert round(tn[0], 1) == 35.7
    assert round(tn[1], 1) == -86.7
    assert get_state_centroid("NonExistentLand") is None
    guam = get_state_centroid("Guam")
    assert guam is not None
    assert guam[1] > 0
    assert get_state_centroid("Virgin Islands") is not None


def test_hex_to_rgb() -> None:
    rgb = hex_to_rgb("#c62828")
    assert rgb[0] == 198
    assert rgb[1] == 40
    assert rgb[2] == 40

    custom = hex_to_rgb("#ffffff")
    assert custom[:3] == [255, 255, 255]


def test_build_geospatial_graph_data_shows_region_associations_as_schematic_nodes() -> (
    None
):
    data = KnowledgeGraphData(
        title="Test Graph",
        description="Test",
        generated_at="2026-11-22",
        model="test",
        nodes=(
            GraphNodeRecord(
                id=NodeId("reg_1"),
                name="Tennessee",
                entity_type=EntityType.REGION,
            ),
            GraphNodeRecord(
                id=NodeId("cond_1"),
                name="Eczema",
                entity_type=EntityType.CONDITION,
            ),
        ),
        edges=(
            GraphEdgeRecord(
                id=EdgeId("edge_1"),
                source_id=NodeId("cond_1"),
                target_id=NodeId("reg_1"),
                relationship="reported_in",
                evidence_state=EvidenceState.REVIEWED_SUPPORT,
                summary="Eczema reported in TN",
            ),
        ),
    )

    geo = build_geospatial_graph_data(data)
    assert len(geo["nodes"]) == 2
    assert len(geo["arcs"]) == 1

    reg_node = next(n for n in geo["nodes"] if n["id"] == "reg_1")
    assert reg_node["name"] == "Tennessee"
    assert reg_node["lat"] == STATE_CENTROIDS["tennessee"][0]
    assert reg_node["lon"] == STATE_CENTROIDS["tennessee"][1]
    assert "Tennessee" in reg_node["tooltip_text"]

    evidence_node = next(n for n in geo["nodes"] if n["graph_node_id"] == "cond_1")
    assert evidence_node["name"] == "Eczema"
    assert evidence_node["location_scope"] == "schematic regional association"
    assert evidence_node["anchor_region"] == "Tennessee"
    assert evidence_node["coordinates"] != list(reversed(STATE_CENTROIDS["tennessee"]))
    assert "not a precise location" in evidence_node["tooltip_text"]

    arc = geo["arcs"][0]
    assert arc["id"] == "edge_1"
    assert arc["region"] == "Tennessee"
    assert arc["relationship"] == "reported in"
    assert "schematic" in arc["tooltip_text"]
    assert geo["node_coords"] == {"reg_1": STATE_CENTROIDS["tennessee"]}


def test_non_geographic_nodes_without_region_links_remain_in_graph_inset_only() -> None:
    data = KnowledgeGraphData(
        title="Test Graph",
        description="Test",
        generated_at="2026-11-22",
        model="test",
        nodes=(
            GraphNodeRecord(
                id=NodeId("reg_1"),
                name="Tennessee",
                entity_type=EntityType.REGION,
            ),
            GraphNodeRecord(
                id=NodeId("unmapped_1"),
                name="Unmapped entity",
                entity_type=EntityType.CONDITION,
            ),
        ),
        edges=(),
    )

    geo = build_geospatial_graph_data(data)

    assert [node["id"] for node in geo["nodes"]] == ["reg_1"]
    assert geo["node_coords"] == {"reg_1": STATE_CENTROIDS["tennessee"]}
    assert geo["arcs"] == []
