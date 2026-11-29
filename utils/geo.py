"""Geospatial utilities for mapping knowledge graph nodes and edges across the US."""

from __future__ import annotations

import math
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
    "guam": (13.4443, 144.7937),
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
    """Build geographic markers and schematic region-level graph associations."""
    entities: dict[str, Entity] = {
        node.id: entity_from_record(node) for node in data.nodes
    }

    node_coords: dict[str, tuple[float, float]] = {}
    region_nodes: list[Entity] = [
        e for e in entities.values() if e.entity_type.value == "region"
    ]

    # State and territory entities have known centroids; graph concepts do not.
    for reg in region_nodes:
        coords = get_state_centroid(reg.name)
        if coords:
            node_coords[reg.id] = coords

    # Build unique concept-to-region anchors only from explicit graph relationships.
    associations: dict[str, set[str]] = {}
    association_edges: list[tuple[Any, str, str]] = []
    for edge in data.edges:
        source_region = edge.source_id in node_coords
        target_region = edge.target_id in node_coords
        if source_region == target_region:
            continue
        region_id = edge.source_id if source_region else edge.target_id
        entity_id = edge.target_id if source_region else edge.source_id
        if entities[entity_id].entity_type.value == "region":
            continue
        associations.setdefault(region_id, set()).add(entity_id)
        association_edges.append((edge, region_id, entity_id))

    association_coords: dict[tuple[str, str], tuple[float, float]] = {}
    for region_id, entity_ids in associations.items():
        center_lat, center_lon = node_coords[region_id]
        ordered_ids = sorted(entity_ids)
        count = len(ordered_ids)
        radius = min(0.65, 0.22 + count * 0.012)
        for index, entity_id in enumerate(ordered_ids):
            angle = 2 * math.pi * index / count
            latitude = center_lat + radius * math.sin(angle)
            longitude_scale = max(math.cos(math.radians(center_lat)), 0.2)
            longitude = center_lon + radius * math.cos(angle) / longitude_scale
            association_coords[(region_id, entity_id)] = (latitude, longitude)

    # Region markers are exact centroid anchors. Other graph symbols are schematic.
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
                "location_scope": "region centroid",
                "anchor_region": ent.name,
                "graph_node_id": ent.id,
            }
        )

    association_records: list[dict[str, Any]] = []
    for region_id, entity_ids in associations.items():
        region = entities[region_id]
        for entity_id in sorted(entity_ids):
            ent = entities[entity_id]
            lat, lon = association_coords[(region_id, entity_id)]
            association_records.append(
                {
                    "id": f"{ent.id}@{region.id}",
                    "graph_node_id": ent.id,
                    "name": ent.name,
                    "entity_type": ent.entity_type.label,
                    "lat": lat,
                    "lon": lon,
                    "coordinates": [lon, lat],
                    "color": hex_to_rgb(ent.node_color),
                    "size": 12,
                    "description": ent.description
                    or f"{ent.entity_type.label} in graph",
                    "location_scope": "schematic regional association",
                    "anchor_region": region.name,
                    "tooltip_text": (
                        f"{ent.name} ({ent.entity_type.label})\n"
                        f"Associated with {region.name} in graph evidence.\n"
                        "Symbol is offset from the state centroid for visibility; "
                        "it is not a precise location."
                    ),
                }
            )

    node_records.extend(association_records)

    # Show each source graph edge between the region and its associated concept.
    arc_records: list[dict[str, Any]] = []
    for edge, region_id, entity_id in association_edges:
        region = entities[region_id]
        ent = entities[entity_id]
        state = (
            EvidenceState(edge.evidence_state)
            if isinstance(edge.evidence_state, str)
            else edge.evidence_state
        )
        region_lat, region_lon = node_coords[region_id]
        entity_lat, entity_lon = association_coords[(region_id, entity_id)]
        if edge.source_id == region_id:
            source_position = [region_lon, region_lat]
            target_position = [entity_lon, entity_lat]
        else:
            source_position = [entity_lon, entity_lat]
            target_position = [region_lon, region_lat]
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
                "source_position": source_position,
                "target_position": target_position,
                "color": hex_to_rgb(state.color),
                "relationship": edge.relationship_label,
                "summary": summary_text,
                "citation": edge.source_citation
                or edge.source_title
                or "Consolidated surveillance",
                "region": region.name,
                "entity_name": ent.name,
                "location_scope": "schematic regional association",
                "tooltip_text": (
                    f"{edge.relationship_label}: {src_name} -> {tgt_name}\n"
                    f"[{state.label}] {summary_text}\n"
                    f"Source: {edge.source_title or 'Not recorded'}\n"
                    f"Citation: {edge.source_citation or 'Not recorded'}\n"
                    f"URL: {edge.source_url or 'Not recorded'}\n"
                    f"Region-level association: {region.name}. "
                    "The offset is schematic, not a precise entity location.\n"
                    f"Limitations: {edge.limitations or 'Not recorded'}"
                ),
            }
        )

    return {
        "nodes": node_records,
        "arcs": arc_records,
        "node_coords": node_coords,
        "associations": association_records,
    }
