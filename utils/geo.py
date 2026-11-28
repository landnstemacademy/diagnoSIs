"""Geospatial utilities for mapping knowledge graph nodes and edges across the US."""

from __future__ import annotations

from typing import Any

from utils.entities import Entity, FetchContext, entity_from_record
from utils.models import EvidenceState, KnowledgeGraphData

# Approximate geographic centroids for US states and territories.
STATE_CENTROIDS: dict[str, tuple[float, float]] = {
    "alabama": (32.806671, -86.791130),
    "alaska": (61.370716, -152.404419),
    "arizona": (33.729759, -111.431221),
    "arkansas": (34.969704, -92.373123),
    "california": (36.116203, -119.681564),
    "colorado": (39.059811, -105.311104),
    "connecticut": (41.597782, -72.755371),
    "delaware": (39.318523, -75.507141),
    "district of columbia": (38.897438, -77.026817),
    "florida": (27.766279, -81.686783),
    "georgia": (33.040619, -83.643074),
    "guam": (13.4443, -144.7937),
    "hawaii": (21.094318, -157.498337),
    "idaho": (44.240459, -114.478828),
    "illinois": (40.349457, -88.986137),
    "indiana": (39.849426, -86.258278),
    "iowa": (42.011539, -93.210526),
    "kansas": (38.526600, -96.726486),
    "kentucky": (37.668140, -84.670067),
    "louisiana": (31.169546, -91.867805),
    "maine": (44.693947, -69.381927),
    "maryland": (39.063946, -76.802101),
    "massachusetts": (42.230171, -71.530106),
    "michigan": (43.326618, -84.536095),
    "minnesota": (45.694454, -93.900192),
    "mississippi": (32.741646, -89.678696),
    "missouri": (38.456085, -92.288368),
    "montana": (46.921925, -110.454353),
    "nebraska": (41.125370, -98.268082),
    "nevada": (38.313515, -117.055374),
    "new hampshire": (43.452492, -71.563896),
    "new jersey": (40.298904, -74.521011),
    "new mexico": (34.840515, -106.248482),
    "new york": (42.165726, -74.948051),
    "new york city": (40.7128, -74.0060),
    "north carolina": (35.630066, -79.806419),
    "north dakota": (47.528912, -99.784012),
    "ohio": (40.388783, -82.764915),
    "oklahoma": (35.565342, -96.928917),
    "oregon": (44.572021, -122.070938),
    "pennsylvania": (40.590752, -77.209755),
    "rhode island": (41.680893, -71.511780),
    "south carolina": (33.856892, -80.945007),
    "south dakota": (44.299782, -99.438828),
    "tennessee": (35.747845, -86.692345),
    "texas": (31.054487, -97.563461),
    "utah": (40.150032, -111.862434),
    "vermont": (44.045876, -72.710686),
    "virginia": (37.769337, -78.169968),
    "virgin islands": (18.3358, -64.8963),
    "u.s. virgin islands": (18.3358, -64.8963),
    "washington": (47.400902, -121.490494),
    "west virginia": (38.491226, -80.954453),
    "wisconsin": (44.268543, -89.616508),
    "wyoming": (42.755966, -107.302490),
    "puerto rico": (18.220833, -66.590149),
}

# Hex to RGB for Pydeck layer rendering.
HEX_COLORS: dict[str, list[int]] = {
    "#c62828": [198, 40, 40, 220],
    "#6a1b9a": [106, 27, 154, 220],
    "#8e24aa": [142, 36, 170, 220],
    "#00838f": [0, 131, 143, 220],
    "#5d4037": [93, 64, 55, 220],
    "#2e7d32": [46, 125, 50, 220],
    "#ef6c00": [239, 108, 0, 220],
    "#1565c0": [21, 101, 192, 220],
    "#ad1457": [173, 20, 87, 220],
    "#757575": [117, 117, 117, 200],
    "#b71c1c": [183, 28, 28, 220],
}


def hex_to_rgb(hex_code: str) -> list[int]:
    hex_code = hex_code.strip().lower()
    if hex_code in HEX_COLORS:
        return HEX_COLORS[hex_code]
    clean = hex_code.lstrip("#")
    if len(clean) == 6:
        try:
            return [int(clean[i : i + 2], 16) for i in (0, 2, 4)] + [220]
        except ValueError:
            pass
    return [50, 50, 50, 200]


def get_state_centroid(state_name: str) -> tuple[float, float] | None:
    return STATE_CENTROIDS.get(state_name.strip().lower())


def build_geospatial_graph_data(
    data: KnowledgeGraphData, context: FetchContext | None = None
) -> dict[str, Any]:
    """Projects knowledge graph nodes and relationships to geographic coordinates."""
    entities: dict[str, Entity] = {node.id: entity_from_record(node) for node in data.nodes}

    node_coords: dict[str, tuple[float, float]] = {}
    region_nodes: list[Entity] = [e for e in entities.values() if e.entity_type.value == "region"]

    # Assign region entities to exact state centroids.
    for reg in region_nodes:
        coords = get_state_centroid(reg.name)
        if coords:
            node_coords[reg.id] = coords

    for node_id in entities:
        if node_id in node_coords:
            continue

        associated_coords: set[tuple[float, float]] = set()
        for edge in data.edges:
            if edge.source_id == node_id and edge.target_id in node_coords:
                associated_coords.add(node_coords[edge.target_id])
            elif edge.target_id == node_id and edge.source_id in node_coords:
                associated_coords.add(node_coords[edge.source_id])

        if associated_coords:
            node_coords[node_id] = (
                sum(lat for lat, _ in associated_coords) / len(associated_coords),
                sum(lon for _, lon in associated_coords) / len(associated_coords),
            )
            continue

        edge_region_coords = {
            coords
            for edge in data.edges
            if edge.source_id == node_id or edge.target_id == node_id
            if (coords := get_state_centroid(edge.region or "")) is not None
        }
        if edge_region_coords:
            node_coords[node_id] = (
                sum(lat for lat, _ in edge_region_coords) / len(edge_region_coords),
                sum(lon for _, lon in edge_region_coords) / len(edge_region_coords),
            )

    # Compile node records for Pydeck ScatterplotLayer.
    node_records: list[dict[str, Any]] = []
    for node_id, ent in entities.items():
        if node_id not in node_coords:
            continue
        lat, lon = node_coords[node_id]
        rgb = hex_to_rgb(ent.node_color)
        desc = ent.description or f"{ent.entity_type.label} record in graph"
        node_records.append(
            {
                "id": ent.id,
                "name": ent.name,
                "entity_type": ent.entity_type.label,
                "lat": lat,
                "lon": lon,
                "coordinates": [lon, lat],
                "color": rgb,
                "size": 18 if ent.entity_type.value == "region" else 12,
                "description": desc,
                "tooltip_text": f"{ent.name} ({ent.entity_type.label})\n{desc}",
            }
        )

    # Compile arc records for Pydeck ArcLayer.
    arc_records: list[dict[str, Any]] = []
    for edge in data.edges:
        if edge.source_id not in node_coords or edge.target_id not in node_coords:
            continue
        src_lat, src_lon = node_coords[edge.source_id]
        tgt_lat, tgt_lon = node_coords[edge.target_id]

        state = (
            EvidenceState(edge.evidence_state)
            if isinstance(edge.evidence_state, str)
            else edge.evidence_state
        )
        rgb = hex_to_rgb(state.color)
        src_name = entities[edge.source_id].name
        tgt_name = entities[edge.target_id].name
        summary_text = edge.summary or f"{src_name} relates to {tgt_name}"

        arc_records.append(
            {
                "id": edge.id,
                "source_id": edge.source_id,
                "target_id": edge.target_id,
                "source_name": src_name,
                "target_name": tgt_name,
                "source_position": [src_lon, src_lat],
                "target_position": [tgt_lon, tgt_lat],
                "color": rgb,
                "relationship": edge.relationship_label,
                "summary": summary_text,
                "citation": edge.source_citation or edge.source_title or "Consolidated surveillance",
                "tooltip_text": (
                    f"{edge.relationship_label}: {src_name} -> {tgt_name}\n"
                    f"[{state.label}] {summary_text}"
                ),
            }
        )

    return {
        "nodes": node_records,
        "arcs": arc_records,
        "node_coords": node_coords,
    }
