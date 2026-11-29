import json

from generate_graph import generate_local_graph
from utils.geo import build_geospatial_graph_data, get_state_centroid
from utils.graph import GRAPH_PATH, parse_knowledge_graph
from utils.models import EntityType

EXPECTED_STATES = {
    "Alabama",
    "Alaska",
    "Arizona",
    "Arkansas",
    "California",
    "Colorado",
    "Connecticut",
    "Delaware",
    "District of Columbia",
    "Florida",
    "Georgia",
    "Hawaii",
    "Idaho",
    "Illinois",
    "Indiana",
    "Iowa",
    "Kansas",
    "Kentucky",
    "Louisiana",
    "Maine",
    "Maryland",
    "Massachusetts",
    "Michigan",
    "Minnesota",
    "Mississippi",
    "Missouri",
    "Montana",
    "Nebraska",
    "Nevada",
    "New Hampshire",
    "New Jersey",
    "New Mexico",
    "New York",
    "North Carolina",
    "North Dakota",
    "Ohio",
    "Oklahoma",
    "Oregon",
    "Pennsylvania",
    "Rhode Island",
    "South Carolina",
    "South Dakota",
    "Tennessee",
    "Texas",
    "Utah",
    "Vermont",
    "Virginia",
    "Washington",
    "West Virginia",
    "Wisconsin",
    "Wyoming",
}


def test_local_generation_adds_nationwide_coverage_and_preserves_existing_graph(
    tmp_path,
) -> None:
    output = tmp_path / "knowledge_graph.json"
    original = parse_knowledge_graph(json.loads(GRAPH_PATH.read_text(encoding="utf-8")))
    original_nodes = {node.id: node for node in original.nodes}
    original_non_alcohol_edge_ids = {
        edge.id
        for edge in original.edges
        if "alcohol" not in original_nodes[edge.source_id].name.casefold()
        and "alcohol" not in original_nodes[edge.target_id].name.casefold()
    }

    generate_local_graph(output)
    graph = parse_knowledge_graph(json.loads(output.read_text(encoding="utf-8")))
    regions = {
        node.name for node in graph.nodes if node.entity_type == EntityType.REGION
    }
    covered_regions = {
        next(node.name for node in graph.nodes if node.id == edge.target_id)
        for edge in graph.edges
        if edge.id.startswith("surveillance_")
    }

    assert EXPECTED_STATES <= regions
    assert EXPECTED_STATES <= covered_regions
    assert all(get_state_centroid(region) is not None for region in EXPECTED_STATES)
    assert original_non_alcohol_edge_ids <= {edge.id for edge in graph.edges}
    assert any(node.id == "atopic_dermatitis" for node in graph.nodes)
    assert not any("alcohol" in node.name.casefold() for node in graph.nodes)

    varicella = next(
        node for node in graph.nodes if node.id == "surveillance_varicella_disease"
    )
    chickenpox_edge = next(
        edge
        for edge in graph.edges
        if edge.id == "chickenpox_varicella_surveillance"
    )
    varicella_region_edges = [
        edge
        for edge in graph.edges
        if edge.source_id == varicella.id
        and edge.id.startswith("surveillance_varicella_disease_")
    ]
    assert chickenpox_edge.source_id == "chickenpox"
    assert chickenpox_edge.target_id == varicella.id
    assert chickenpox_edge.evidence_state.value == "limited"
    assert len(varicella_region_edges) >= 30
    assert all(
        edge.source_url
        and edge.time_period
        and "cumulative year-to-date" in (edge.summary or "")
        and "not causation or prevalence" in (edge.summary or "")
        for edge in varicella_region_edges
    )

    map_data = build_geospatial_graph_data(graph)
    varicella_arcs = [
        arc
        for arc in map_data["arcs"]
        if str(arc["id"]).startswith("surveillance_varicella_disease_")
    ]
    assert varicella_arcs
    assert all(
        "CDC NNDSS" in arc["tooltip_text"]
        and "Source:" in arc["tooltip_text"]
        and "Limitations:" in arc["tooltip_text"]
        for arc in varicella_arcs
    )
    map_region_names = {
        node["name"] for node in map_data["nodes"] if node["entity_type"] == "Region"
    }
    assert EXPECTED_STATES <= map_region_names
    assert any(
        node["location_scope"] == "schematic regional association"
        for node in map_data["nodes"]
    )
    assert map_data["arcs"]
    map_nodes_by_id = {node["id"]: node for node in map_data["nodes"]}
    state_nodes = {
        node.name: node
        for node in graph.nodes
        if node.entity_type == EntityType.REGION and node.name in EXPECTED_STATES
    }
    for state, node in state_nodes.items():
        assert map_nodes_by_id[node.id]["coordinates"] == list(
            reversed(get_state_centroid(state))
        )

    surveillance_edges = [
        edge for edge in graph.edges if edge.id.startswith("surveillance_")
    ]
    assert surveillance_edges
    assert all(edge.evidence_state.value == "limited" for edge in surveillance_edges)
    assert all("not causation" in edge.summary for edge in surveillance_edges)

    counts = (len(graph.nodes), len(graph.edges))
    generate_local_graph(output)
    regenerated = parse_knowledge_graph(json.loads(output.read_text(encoding="utf-8")))
    assert (len(regenerated.nodes), len(regenerated.edges)) == counts
