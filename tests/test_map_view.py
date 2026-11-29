from unittest.mock import patch

from components.map_view import (
    _add_semantic_matches_to_map,
    _build_graph_inset,
    _build_region_overview,
    _cached_nws_region_record,
    _epa_target_state,
    _fetch_nws_weather_records,
    _filter_data_for_condition,
    _filter_data_for_node,
    _fit_region_view,
)
from utils.geo import build_geospatial_graph_data
from utils.graph import GRAPH_PATH, load_knowledge_graph
from utils.models import (
    EdgeId,
    EntityType,
    EnvironmentalObservation,
    EvidenceState,
    GraphEdgeRecord,
    GraphNodeRecord,
    KnowledgeGraphData,
    NodeId,
)


def test_epa_target_uses_state_codes_and_explicit_tennessee_pilot() -> None:
    assert _epa_target_state(None) == ("Tennessee", "TN")
    assert _epa_target_state("California") == ("California", "CA")
    assert _epa_target_state("Thailand") is None


def test_graph_inset_prefers_reviewed_direct_connections_and_is_bounded() -> None:
    data = KnowledgeGraphData(
        title="Test graph",
        description=None,
        generated_at="2026-11-28",
        model="test",
        nodes=(
            GraphNodeRecord(
                id=NodeId("condition"),
                name="Impetigo",
                entity_type=EntityType.CONDITION,
            ),
            GraphNodeRecord(
                id=NodeId("organism"),
                name="Staphylococcus aureus",
                entity_type=EntityType.ORGANISM,
            ),
            GraphNodeRecord(
                id=NodeId("region"),
                name="Tennessee",
                entity_type=EntityType.REGION,
            ),
        ),
        edges=(
            GraphEdgeRecord(
                id=EdgeId("proposed"),
                source_id=NodeId("condition"),
                target_id=NodeId("organism"),
                relationship="associated_with",
                evidence_state=EvidenceState.PROPOSED,
            ),
            GraphEdgeRecord(
                id=EdgeId("reviewed"),
                source_id=NodeId("condition"),
                target_id=NodeId("region"),
                relationship="reported_in",
                evidence_state=EvidenceState.REVIEWED_SUPPORT,
            ),
        ),
    )

    nodes, edges = _build_graph_inset(data, NodeId("condition"), max_edges=1)

    assert {node.id for node in nodes} == {NodeId("condition"), NodeId("region")}
    assert [edge.id for edge in edges] == [EdgeId("reviewed")]


def test_region_overview_aggregates_state_links_without_mapping_disease_burden() -> None:
    data = KnowledgeGraphData(
        title="Test graph",
        description=None,
        generated_at="2026-11-28",
        model="test",
        nodes=(
            GraphNodeRecord(
                NodeId("tennessee"),
                "Tennessee",
                EntityType.REGION,
            ),
            GraphNodeRecord(
                NodeId("new_york_city"),
                "New York City",
                EntityType.REGION,
            ),
            GraphNodeRecord(
                NodeId("guam"),
                "Guam",
                EntityType.REGION,
            ),
            GraphNodeRecord(
                NodeId("impetigo"),
                "Impetigo",
                EntityType.CONDITION,
            ),
            GraphNodeRecord(
                NodeId("staph"),
                "Staphylococcus aureus",
                EntityType.ORGANISM,
            ),
        ),
        edges=(
            GraphEdgeRecord(
                EdgeId("tennessee-impetigo"),
                NodeId("tennessee"),
                NodeId("impetigo"),
                "reported_in",
                EvidenceState.PROPOSED,
            ),
            GraphEdgeRecord(
                EdgeId("tennessee-staph"),
                NodeId("tennessee"),
                NodeId("staph"),
                "reported_in",
                EvidenceState.REVIEWED_SUPPORT,
            ),
        ),
    )
    geo_data = build_geospatial_graph_data(data)

    overview = _build_region_overview(geo_data, data, selected_region="Tennessee")

    assert {region["name"] for region in overview} == {"Tennessee", "Guam"}
    tennessee = next(region for region in overview if region["name"] == "Tennessee")
    guam = next(region for region in overview if region["name"] == "Guam")
    assert tennessee["graph_concept_count"] == 2
    assert tennessee["graph_link_count"] == 2
    assert tennessee["color"] == [234, 88, 12, 240]
    assert "not disease incidence" in tennessee["tooltip_text"]
    assert "\n" in tennessee["tooltip_text"]
    assert "\\n" not in tennessee["tooltip_text"]
    assert guam["graph_concept_count"] == 0


def test_semantic_matches_are_added_as_filter_context_not_geographic_claims() -> None:
    data = KnowledgeGraphData(
        title="Test graph",
        description=None,
        generated_at="2026-11-28",
        model="test",
        nodes=(
            GraphNodeRecord(
                id=NodeId("region"),
                name="Tennessee",
                entity_type=EntityType.REGION,
            ),
            GraphNodeRecord(
                id=NodeId("condition"),
                name="Impetigo",
                entity_type=EntityType.CONDITION,
            ),
            GraphNodeRecord(
                id=NodeId("organism"),
                name="Staphylococcus aureus",
                entity_type=EntityType.ORGANISM,
            ),
        ),
        edges=(
            GraphEdgeRecord(
                id=EdgeId("semantic-edge"),
                source_id=NodeId("condition"),
                target_id=NodeId("organism"),
                relationship="associated_with",
                evidence_state=EvidenceState.PROPOSED,
                summary="A related proposed connection.",
                source_citation="Example study",
            ),
        ),
    )
    geo_data = build_geospatial_graph_data(data)

    node_count, arc_count = _add_semantic_matches_to_map(
        geo_data,
        data,
        ("semantic-edge",),
        "Tennessee",
    )

    semantic_nodes = [
        node
        for node in geo_data["nodes"]
        if node["location_scope"] == "semantic regional map context"
    ]
    semantic_arcs = geo_data["semantic_arcs"]
    assert (node_count, arc_count) == (2, 1)
    assert {node["name"] for node in semantic_nodes} == {
        "Impetigo",
        "Staphylococcus aureus",
    }
    assert all(
        "not a geographic claim" in node["tooltip_text"] for node in semantic_nodes
    )
    assert semantic_arcs[0]["id"] == "semantic:semantic-edge:tennessee"
    assert "Vector-similar evidence" in semantic_arcs[0]["tooltip_text"]


def test_semantic_matches_without_region_anchor_are_not_plotted() -> None:
    data = KnowledgeGraphData(
        title="Test graph",
        description=None,
        generated_at="2026-11-28",
        model="test",
        nodes=(
            GraphNodeRecord(
                id=NodeId("condition"),
                name="Impetigo",
                entity_type=EntityType.CONDITION,
            ),
            GraphNodeRecord(
                id=NodeId("organism"),
                name="Staphylococcus aureus",
                entity_type=EntityType.ORGANISM,
            ),
        ),
        edges=(
            GraphEdgeRecord(
                id=EdgeId("semantic-edge"),
                source_id=NodeId("condition"),
                target_id=NodeId("organism"),
                relationship="associated_with",
            ),
        ),
    )
    geo_data = build_geospatial_graph_data(data)

    assert _add_semantic_matches_to_map(
        geo_data,
        data,
        ("semantic-edge",),
        None,
    ) == (0, 0)


def test_condition_focus_limits_map_to_condition_and_geographic_evidence() -> None:
    data = KnowledgeGraphData(
        title="Test graph",
        description=None,
        generated_at="2026-11-28",
        model="test",
        nodes=(
            GraphNodeRecord(
                id=NodeId("impetigo"),
                name="Impetigo",
                entity_type=EntityType.CONDITION,
            ),
            GraphNodeRecord(
                id=NodeId("eczema"),
                name="Eczema",
                entity_type=EntityType.CONDITION,
            ),
            GraphNodeRecord(
                id=NodeId("staph"),
                name="Staphylococcus aureus",
                entity_type=EntityType.ORGANISM,
            ),
            GraphNodeRecord(
                id=NodeId("tennessee"),
                name="Tennessee",
                entity_type=EntityType.REGION,
            ),
            GraphNodeRecord(
                id=NodeId("alaska"),
                name="Alaska",
                entity_type=EntityType.REGION,
            ),
        ),
        edges=(
            GraphEdgeRecord(
                id=EdgeId("condition-organism"),
                source_id=NodeId("impetigo"),
                target_id=NodeId("staph"),
                relationship="associated_with",
            ),
            GraphEdgeRecord(
                id=EdgeId("organism-region"),
                source_id=NodeId("staph"),
                target_id=NodeId("tennessee"),
                relationship="reported_in",
                evidence_state=EvidenceState.REVIEWED_SUPPORT,
            ),
            GraphEdgeRecord(
                id=EdgeId("unrelated-region"),
                source_id=NodeId("eczema"),
                target_id=NodeId("alaska"),
                relationship="reported_in",
            ),
        ),
    )

    focused = _filter_data_for_condition(data, "Impetigo")

    assert focused is not None
    assert {node.id for node in focused.nodes} == {
        NodeId("impetigo"),
        NodeId("staph"),
        NodeId("tennessee"),
    }
    assert {edge.id for edge in focused.edges} == {
        EdgeId("condition-organism"),
        EdgeId("organism-region"),
    }

    node_focused = _filter_data_for_node(data, NodeId("staph"))
    assert {node.id for node in node_focused.nodes} == {
        NodeId("impetigo"),
        NodeId("staph"),
        NodeId("tennessee"),
    }
    assert {edge.id for edge in node_focused.edges} == {
        EdgeId("condition-organism"),
        EdgeId("organism-region"),
    }


def test_combined_condition_focus_includes_each_conditions_neighbors() -> None:
    data = KnowledgeGraphData(
        title="Combined condition graph",
        description=None,
        generated_at="",
        model="test",
        nodes=(
            GraphNodeRecord(NodeId("cellulitis"), "Cellulitis", EntityType.CONDITION),
            GraphNodeRecord(NodeId("impetigo"), "Impetigo", EntityType.CONDITION),
            GraphNodeRecord(NodeId("strep"), "Streptococcus", EntityType.ORGANISM),
            GraphNodeRecord(NodeId("staph"), "Staphylococcus", EntityType.ORGANISM),
            GraphNodeRecord(NodeId("tennessee"), "Tennessee", EntityType.REGION),
            GraphNodeRecord(NodeId("ohio"), "Ohio", EntityType.REGION),
        ),
        edges=(
            GraphEdgeRecord(
                EdgeId("cellulitis-organism"),
                NodeId("strep"),
                NodeId("cellulitis"),
                "associated_with",
            ),
            GraphEdgeRecord(
                EdgeId("impetigo-organism"),
                NodeId("staph"),
                NodeId("impetigo"),
                "associated_with",
            ),
            GraphEdgeRecord(
                EdgeId("organism-tennessee"),
                NodeId("strep"),
                NodeId("tennessee"),
                "reported_in",
            ),
            GraphEdgeRecord(
                EdgeId("organism-ohio"),
                NodeId("staph"),
                NodeId("ohio"),
                "reported_in",
            ),
        ),
    )

    focused = _filter_data_for_condition(data, ("Cellulitis", "Impetigo"))

    assert focused is not None
    assert {node.id for node in focused.nodes} == {
        NodeId("cellulitis"),
        NodeId("impetigo"),
        NodeId("strep"),
        NodeId("staph"),
        NodeId("tennessee"),
        NodeId("ohio"),
    }
    assert {edge.id for edge in focused.edges} == {
        EdgeId("cellulitis-organism"),
        EdgeId("impetigo-organism"),
        EdgeId("organism-tennessee"),
        EdgeId("organism-ohio"),
    }


def test_bundled_varicella_surveillance_is_reachable_from_chickenpox() -> None:
    graph = load_knowledge_graph(GRAPH_PATH)

    focused = _filter_data_for_condition(graph, ("Chickenpox", "Varicella"))

    assert focused is not None
    surveillance_edges = [
        edge
        for edge in focused.edges
        if str(edge.id).startswith("surveillance_varicella_disease_")
    ]
    assert len(surveillance_edges) >= 30
    assert all(
        edge.evidence_state is EvidenceState.LIMITED
        and "cumulative year-to-date" in (edge.summary or "")
        and "not causation or prevalence" in (edge.summary or "")
        for edge in surveillance_edges
    )


def test_region_view_fits_focused_area_including_antimeridian_regions() -> None:
    single_region_view = _fit_region_view(["Tennessee"])
    assert single_region_view is not None
    assert abs(single_region_view[0] - 35.747845) < 0.001
    assert abs(single_region_view[1] - (-86.692345)) < 0.001
    assert 1.5 <= single_region_view[2] <= 6.5

    broad_view = _fit_region_view(["California", "Guam"])
    assert broad_view is not None
    assert abs(broad_view[1] - (-167.443932)) < 0.001
    assert broad_view[2] < single_region_view[2]


def test_condition_focus_returns_none_for_unknown_condition() -> None:
    data = KnowledgeGraphData(
        title="Test graph",
        description=None,
        generated_at="2026-11-28",
        model="test",
        nodes=(),
        edges=(),
    )

    assert _filter_data_for_condition(data, "Unknown") is None


def test_condition_focus_does_not_guess_when_alias_is_ambiguous() -> None:
    data = KnowledgeGraphData(
        title="Ambiguous alias graph",
        description=None,
        generated_at="",
        model="test",
        nodes=(
            GraphNodeRecord(
                NodeId("condition_one"),
                "Condition One",
                EntityType.CONDITION,
                aliases=("Shared name",),
            ),
            GraphNodeRecord(
                NodeId("condition_two"),
                "Condition Two",
                EntityType.CONDITION,
                aliases=("Shared name",),
            ),
        ),
        edges=(),
    )

    assert _filter_data_for_condition(data, "Shared name") is None


def test_nws_map_fetches_each_region_and_caches_results() -> None:
    _cached_nws_region_record.clear()
    observation = EnvironmentalObservation(
        id="nws_test",
        source="National Weather Service",
        latitude=35.0,
        longitude=-86.0,
        reporting_area="Test Region",
        value=72.0,
        unit="degrees F",
        quality_notes="Today: Sunny. RH: 45%",
    )

    try:
        with patch(
            "components.map_view.NWSWeatherClient.fetch_observations",
            return_value=[observation],
        ) as fetch_observations:
            records = _fetch_nws_weather_records(("Alabama", "Alaska"))
            repeated_records = _fetch_nws_weather_records(("Alabama", "Alaska"))

        assert fetch_observations.call_count == 2
        assert len(records) == 2
        assert {tuple(record["coordinates"]) for record in records} == {
            tuple(record["coordinates"]) for record in repeated_records
        }
        assert {
            call.kwargs["region_name"] for call in fetch_observations.call_args_list
        } == {"Alabama", "Alaska"}
    finally:
        _cached_nws_region_record.clear()
