"""Interactive US Map component overlaying the knowledge graph with live public API observations."""

from __future__ import annotations

import logging
import math
import sqlite3
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace

import pandas as pd
import pydeck as pdk
import requests
import streamlit as st
from pyvis.network import Network

logger = logging.getLogger(__name__)

from components.graph_component import graph_component
from utils.api.epa import EPAEnvirofactsClient
from utils.api.europe_pmc import EuropePMCClient
from utils.api.nws import NWSWeatherClient
from utils.entities import FetchContext, entity_from_record
from utils.geo import build_geospatial_graph_data, get_state_centroid
from utils.graph import KnowledgeGraphService
from utils.models import (
    EntityType,
    EvidenceState,
    GraphEdgeRecord,
    GraphNodeRecord,
    KnowledgeGraphData,
    NodeId,
)
from utils.providers import STATE_ABBRS

NWS_CACHE_TTL_SECONDS = 900
NWS_MAX_WORKERS = 8
GRAPH_INSET_MAX_EDGES = 24


def _filter_data_for_condition(
    data: KnowledgeGraphData, condition: str
) -> KnowledgeGraphData | None:
    """Return the condition's directly related evidence and geographic links."""
    term = condition.strip().casefold()
    if not term:
        return None

    condition_nodes = [
        node for node in data.nodes if node.entity_type == EntityType.CONDITION
    ]
    exact_matches = [
        node
        for node in condition_nodes
        if term == node.name.casefold()
        or term in {alias.casefold() for alias in node.aliases}
    ]
    if not exact_matches:
        exact_matches = [
            node
            for node in condition_nodes
            if term in node.name.casefold() or node.name.casefold() in term
        ]
    if len(exact_matches) != 1:
        return None

    condition_id = exact_matches[0].id
    direct_edges = [
        edge
        for edge in data.edges
        if edge.source_id == condition_id or edge.target_id == condition_id
    ]
    neighbor_ids = {
        edge.target_id if edge.source_id == condition_id else edge.source_id
        for edge in direct_edges
    }
    region_ids = {
        node.id for node in data.nodes if node.entity_type == EntityType.REGION
    }
    geographic_edges = [
        edge
        for edge in data.edges
        if (edge.source_id in neighbor_ids or edge.target_id in neighbor_ids)
        and (
            edge.source_id in region_ids
            or edge.target_id in region_ids
            or get_state_centroid(edge.region or "") is not None
        )
    ]
    selected_edges = list(dict.fromkeys([*direct_edges, *geographic_edges]))
    selected_node_ids = {condition_id}
    for edge in selected_edges:
        selected_node_ids.update((edge.source_id, edge.target_id))

    return replace(
        data,
        nodes=tuple(node for node in data.nodes if node.id in selected_node_ids),
        edges=tuple(selected_edges),
    )


def _build_graph_inset(
    data: KnowledgeGraphData,
    focus_id: NodeId,
    max_edges: int = GRAPH_INSET_MAX_EDGES,
) -> tuple[tuple[GraphNodeRecord, ...], tuple[GraphEdgeRecord, ...]]:
    """Return a bounded one-hop graph around the selected map-context entity."""
    focus_edges = [
        edge
        for edge in data.edges
        if edge.source_id == focus_id or edge.target_id == focus_id
    ]
    focus_edges.sort(
        key=lambda edge: (
            edge.evidence_state != EvidenceState.REVIEWED_SUPPORT,
            edge.id,
        )
    )
    selected_edges = tuple(focus_edges[:max_edges])
    selected_ids = {focus_id}
    for edge in selected_edges:
        selected_ids.update((edge.source_id, edge.target_id))
    selected_nodes = tuple(node for node in data.nodes if node.id in selected_ids)
    return selected_nodes, selected_edges


def _epa_target_state(region: str | None) -> tuple[str, str] | None:
    """Resolve a displayed region name to the EPA API's required state code."""
    state_name = region or "Tennessee"
    state_code = STATE_ABBRS.get(state_name.strip().casefold())
    return (state_name, state_code) if state_code else None


def _add_semantic_matches_to_map(
    geo_data: dict[str, object],
    graph_data: KnowledgeGraphData,
    matched_edge_ids: tuple[str, ...],
    selected_region: str | None,
) -> tuple[int, int]:
    """Add vector-related concepts as visibly schematic regional context."""
    nodes = geo_data["nodes"]
    arcs = geo_data["arcs"]
    if not isinstance(nodes, list) or not isinstance(arcs, list):
        return 0, 0

    graph_nodes = {node.id: node for node in graph_data.nodes}
    graph_edges = {str(edge.id): edge for edge in graph_data.edges}
    regions_by_name = {
        node["name"].casefold(): (node["name"], (node["lat"], node["lon"]))
        for node in nodes
        if node["entity_type"] == EntityType.REGION.label
    }

    matched_edges = [
        graph_edges[edge_id] for edge_id in matched_edge_ids if edge_id in graph_edges
    ]
    anchors: dict[str, tuple[str, tuple[float, float]]] = {}
    anchored_edges: list[tuple[GraphEdgeRecord, str]] = []
    for edge in matched_edges:
        edge_region = (edge.region or "").strip().casefold()
        if selected_region and selected_region.casefold() in regions_by_name:
            region_key = selected_region.casefold()
        elif edge_region in regions_by_name:
            region_key = edge_region
        else:
            continue
        region_name, coordinates = regions_by_name[region_key]
        anchors[region_key] = (region_name, coordinates)
        anchored_edges.append((edge, region_key))

    related_node_ids = {
        node_id
        for edge, _ in anchored_edges
        for node_id in (edge.source_id, edge.target_id)
        if node_id in graph_nodes
        and graph_nodes[node_id].entity_type != EntityType.REGION
    }
    positions: dict[tuple[str, NodeId], tuple[float, float]] = {}
    for region_key, (region_name, (center_lat, center_lon)) in anchors.items():
        region_node_ids = sorted(
            {
                node_id
                for edge, edge_region in anchored_edges
                if edge_region == region_key
                for node_id in (edge.source_id, edge.target_id)
                if node_id in related_node_ids
            }
        )
        radius = min(0.7, 0.28 + len(region_node_ids) * 0.015)
        longitude_scale = max(math.cos(math.radians(center_lat)), 0.2)
        for index, node_id in enumerate(region_node_ids):
            angle = 2 * math.pi * index / len(region_node_ids)
            positions[(region_key, node_id)] = (
                center_lat + radius * math.sin(angle),
                center_lon + radius * math.cos(angle) / longitude_scale,
            )

    semantic_nodes: dict[tuple[str, NodeId], dict[str, object]] = {}
    for edge, region_key in anchored_edges:
        region_name, _ = anchors[region_key]
        for node_id in (edge.source_id, edge.target_id):
            if node_id not in related_node_ids:
                continue
            key = (region_key, node_id)
            if key in semantic_nodes:
                continue
            node = graph_nodes[node_id]
            latitude, longitude = positions[key]
            entity = entity_from_record(node)
            semantic_nodes[key] = {
                "id": f"semantic:{region_key}:{node_id}",
                "graph_node_id": str(node_id),
                "name": node.name,
                "entity_type": node.entity_type.label,
                "lat": latitude,
                "lon": longitude,
                "coordinates": [longitude, latitude],
                "color": [255, 152, 0, 240],
                "size": 14,
                "location_scope": "semantic regional map context",
                "anchor_region": region_name,
                "tooltip_text": (
                    f"{node.name} ({node.entity_type.label})\n"
                    f"Vector-related to the active filter. Displayed near "
                    f"{region_name} for context only; not a geographic claim."
                ),
                "node_color": entity.node_color,
            }

    semantic_arcs: list[dict[str, object]] = []
    for edge, region_key in anchored_edges:
        region_name, _ = anchors[region_key]
        source_id = edge.source_id
        target_id = edge.target_id
        source_pos = (
            positions.get((region_key, source_id))
            if source_id in related_node_ids
            else None
        )
        target_pos = (
            positions.get((region_key, target_id))
            if target_id in related_node_ids
            else None
        )
        if source_pos is None or target_pos is None:
            continue
        source = graph_nodes[source_id]
        target = graph_nodes[target_id]
        semantic_arcs.append(
            {
                "id": f"semantic:{edge.id}:{region_key}",
                "source_id": str(source_id),
                "target_id": str(target_id),
                "source_name": source.name,
                "target_name": target.name,
                "source_position": [source_pos[1], source_pos[0]],
                "target_position": [target_pos[1], target_pos[0]],
                "color": [255, 152, 0, 240],
                "relationship": edge.relationship_label,
                "summary": edge.summary or "",
                "citation": edge.source_citation or edge.source_title or "",
                "region": region_name,
                "tooltip_text": (
                    f"Vector-similar evidence: {source.name} "
                    f"{edge.relationship_label} {target.name}\n"
                    f"{edge.summary or ''}\n"
                    f"{edge.source_citation or edge.source_title or 'No citation recorded'}\n"
                    "Semantic similarity is for discovery; this is not evidence "
                    f"that either concept is geographically located in {region_name}."
                ),
            }
        )

    nodes.extend(semantic_nodes.values())
    arcs.extend(semantic_arcs)
    geo_data["semantic_arcs"] = semantic_arcs
    return len(semantic_nodes), len(semantic_arcs)


def _render_graph_inset(data: KnowledgeGraphData, preferred_focus: str | None) -> None:
    """Show non-spatial evidence connections alongside the geographic map."""
    st.markdown("#### Knowledge graph context")
    st.caption(
        "Concepts without a defensible map location stay here. Select a node to "
        "inspect its direct, source-backed connections."
    )
    node_map = {node.id: node for node in data.nodes}
    ordered_nodes = sorted(data.nodes, key=lambda node: (node.name.casefold(), node.id))
    valid_ids = {node.id for node in ordered_nodes}
    preferred_id = next(
        (
            node.id
            for node in ordered_nodes
            if preferred_focus
            and (
                node.name.casefold() == preferred_focus.casefold()
                or preferred_focus.casefold()
                in {alias.casefold() for alias in node.aliases}
            )
        ),
        None,
    )
    if preferred_id is None:
        degree = {node.id: 0 for node in ordered_nodes}
        for edge in data.edges:
            degree[edge.source_id] += 1
            degree[edge.target_id] += 1
        candidates = [
            node for node in ordered_nodes if node.entity_type != EntityType.REGION
        ] or ordered_nodes
        if candidates:
            preferred_id = max(
                candidates,
                key=lambda node: (degree[node.id], node.name.casefold()),
            ).id
    focus_context = preferred_focus.casefold() if preferred_focus else None
    current_context = st.session_state.get("map_graph_focus_context")
    current_id = st.session_state.get("map_graph_focus_node")
    if current_context != focus_context or current_id not in valid_ids:
        st.session_state["map_graph_focus_node"] = preferred_id
        st.session_state["map_graph_focus_context"] = focus_context

    focus_id = st.selectbox(
        "Evidence node",
        options=[None, *(node.id for node in ordered_nodes)],
        format_func=lambda node_id: (
            "Choose a knowledge-graph node"
            if node_id is None
            else f"{node_map[node_id].name} · {node_map[node_id].entity_type.label}"
        ),
        key="map_graph_focus_node",
        label_visibility="collapsed",
    )
    if focus_id is None:
        st.info(f"{len(ordered_nodes)} graph nodes are available to explore.")
        return

    nodes, edges = _build_graph_inset(data, focus_id)
    if len(
        [
            edge
            for edge in data.edges
            if edge.source_id == focus_id or edge.target_id == focus_id
        ]
    ) > len(edges):
        st.caption(f"Showing up to {GRAPH_INSET_MAX_EDGES} direct connections.")

    net = Network(
        height="360px",
        width="100%",
        directed=True,
        bgcolor="#ffffff",
        font_color="#273449",
        cdn_resources="in_line",
    )
    net.set_options(
        """
        {
          "physics": {
            "enabled": true,
            "barnesHut": {"gravitationalConstant": -5000, "springLength": 120},
            "stabilization": {"enabled": true, "iterations": 120}
          },
          "edges": {"smooth": {"enabled": true, "type": "continuous"}},
          "interaction": {"hover": true, "tooltipDelay": 120},
          "nodes": {"font": {"size": 12, "face": "arial"}}
        }
        """
    )
    for node in nodes:
        entity = entity_from_record(node)
        net.add_node(
            node.id,
            label=node.name,
            title=f"{node.name} ({node.entity_type.label})",
            color=entity.node_color,
            shape=entity.node_shape.value,
            size=18 if node.id == focus_id else 13,
        )
    for edge in edges:
        source = node_map[edge.source_id]
        target = node_map[edge.target_id]
        net.add_edge(
            edge.source_id,
            edge.target_id,
            id=edge.id,
            label=edge.relationship_label,
            title=(
                f"{source.name} {edge.relationship_label} {target.name}"
                + (f"\n{edge.summary}" if edge.summary else "")
            ),
            color=edge.evidence_state.color,
            dashes=edge.evidence_state.is_dashed,
            arrows="to",
        )
    graph_component(
        net.generate_html(),
        height=375,
        key="map_graph_inset",
    )

    if not edges:
        st.caption("No direct connections are recorded for this node.")
        return

    edge_map = {edge.id: edge for edge in edges}
    if st.session_state.get("map_graph_selected_edge") not in edge_map:
        st.session_state["map_graph_selected_edge"] = next(iter(edge_map))
    selected_edge_id = st.selectbox(
        "Inspect a connection",
        options=list(edge_map),
        format_func=lambda edge_id: (
            f"{node_map[edge_map[edge_id].source_id].name} "
            f"{edge_map[edge_id].relationship_label} "
            f"{node_map[edge_map[edge_id].target_id].name}"
        ),
        key="map_graph_selected_edge",
    )
    selected_edge = edge_map[selected_edge_id]
    st.caption(
        f"{selected_edge.evidence_state.label} · "
        f"{selected_edge.source_citation or selected_edge.source_title or 'No source recorded'}"
    )
    if selected_edge.summary:
        st.write(selected_edge.summary)
    if selected_edge.source_title and selected_edge.source_url:
        st.markdown(
            f"[Open source: {selected_edge.source_title}]({selected_edge.source_url})"
        )
    if selected_edge.supporting_text:
        with st.expander("Supporting passage", expanded=False):
            st.write(selected_edge.supporting_text)


@st.cache_data(ttl=NWS_CACHE_TTL_SECONDS, max_entries=100, show_spinner=False)
def _cached_nws_region_record(
    region_name: str, latitude: float, longitude: float
) -> dict[str, object] | None:
    observations = NWSWeatherClient().fetch_observations(
        latitude, longitude, region_name=region_name
    )
    if not observations:
        return None

    observation = observations[0]
    forecast_lines = [
        f"{item.quality_notes or ''} {item.value} {item.unit}".strip()
        for item in observations
    ]
    return {
        "name": f"NWS: {observation.reporting_area or region_name}",
        "coordinates": [longitude, latitude],
        "color": [3, 169, 244, 220],
        "notes": " | ".join(forecast_lines),
        "tooltip_text": (
            f"NWS: {observation.reporting_area or region_name}\n"
            + "\n".join(forecast_lines)
        ),
    }


def _fetch_nws_weather_records(
    region_names: tuple[str, ...],
) -> list[dict[str, object]]:
    targets = []
    for region_name in region_names:
        coordinates = get_state_centroid(region_name)
        if coordinates is not None:
            targets.append((region_name, coordinates))

    if not targets:
        return []

    records: list[dict[str, object]] = []
    with ThreadPoolExecutor(max_workers=min(NWS_MAX_WORKERS, len(targets))) as executor:
        futures = {
            executor.submit(
                _cached_nws_region_record,
                region_name,
                coordinates[0],
                coordinates[1],
            ): region_name
            for region_name, coordinates in targets
        }
        for future in as_completed(futures):
            region_name = futures[future]
            try:
                record = future.result()
            except (requests.RequestException, ValueError, KeyError) as exc:
                logger.warning(
                    "NWS live query failed for %s in map overlay: %s",
                    region_name,
                    exc,
                )
                continue
            if record is not None:
                records.append(record)
    return records


def render_map_overlay(
    service: KnowledgeGraphService,
    default_region: str | None = None,
) -> None:
    st.markdown(
        """
        <style>
        div.deck-tooltip, .deck-tooltip {
            max-width: 290px !important;
            white-space: pre-wrap !important;
            overflow-wrap: anywhere !important;
            word-break: break-word !important;
            border-radius: 6px !important;
            line-height: 1.35 !important;
            pointer-events: none !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Regional context map")
    st.caption(
        "Map symbols and lines show graph entities linked to a state in evidence. "
        "Concept markers are schematic offsets around the state centroid, not precise "
        "locations; use the inset to explore the full evidence network."
    )
    case_onset_date = st.session_state.get("case_onset_date")
    if case_onset_date is not None:
        st.caption(
            f"Case onset: {case_onset_date.isoformat()}. Live environmental layers "
            "retain their own reporting periods and are not date-filtered here."
        )

    graph_data = service.load()
    map_focus = st.session_state.get("map_focus_condition")
    data = graph_data
    if isinstance(map_focus, str):
        focus_data = _filter_data_for_condition(graph_data, map_focus)
        focus_col, clear_col = st.columns([5, 1])
        focus_col.info(f"Map focused on evidence for **{map_focus}**.")
        if clear_col.button("Clear focus", key="clear_map_condition_focus"):
            del st.session_state["map_focus_condition"]
            st.rerun()
        if focus_data is None:
            st.warning(
                f"No matching condition was found in the knowledge graph for "
                f"'{map_focus}'. Showing the full map."
            )
        else:
            data = focus_data

    available_regions = sorted(
        {
            node.name
            for node in graph_data.nodes
            if node.entity_type.value == "region"
            and get_state_centroid(node.name) is not None
        }
    )

    col1, col2, col3 = st.columns([1.5, 1.5, 2])
    with col1:
        default_index = (
            available_regions.index(default_region) + 1
            if default_region in available_regions
            else 0
        )
        selected_region = st.selectbox(
            "Filter Region / State",
            options=["All Mapped Regions"] + available_regions,
            index=default_index,
            key="map_region_select_nationwide",
        )
    with col2:
        filter_state = (
            None if selected_region == "All Mapped Regions" else selected_region
        )
        ctx = FetchContext(region=filter_state)
        geo_data = build_geospatial_graph_data(data, context=ctx)
        st.metric(
            "Mapped Regions",
            sum(node["entity_type"] == "Region" for node in geo_data["nodes"]),
        )
    with col3:
        st.metric("Regional Evidence Links", len(geo_data["arcs"]))

    semantic_edge_ids: tuple[str, ...] = ()
    filter_query = map_focus or filter_state
    if filter_query:
        filter_context = f"{filter_query.casefold()}|{filter_state or ''}"
        if st.session_state.get("map_semantic_filter_context") != filter_context:
            st.session_state["map_semantic_filter_context"] = filter_context
            st.session_state["map_semantic_query"] = filter_query
            st.session_state["map_semantic_edge_ids"] = ()
            st.session_state["map_semantic_result_query"] = None
            st.session_state["map_semantic_result_context"] = None

        with st.expander("Related evidence · vector database", expanded=False):
            st.caption(
                "Compare this map filter with indexed graph claims to find semantically "
                "related concepts. Similarity is a discovery aid, not a scientific claim."
            )
            semantic_query = st.text_input(
                "Search for related concepts",
                key="map_semantic_query",
            )
            if st.button(
                "Compare with indexed evidence",
                key="map_semantic_search_button",
                disabled=not semantic_query.strip(),
            ):
                from utils.ai.config import get_gemini_api_key
                from utils.vector_store import VectorIndexNotReadyError

                api_key = get_gemini_api_key()
                if not api_key:
                    st.warning(
                        "Configure a Gemini API key in AI Discovery to compare "
                        "the filter with the local vector index."
                    )
                else:
                    try:
                        matched = service.semantic_search(
                            graph_data,
                            semantic_query,
                            api_key,
                            limit=30,
                        )
                    except VectorIndexNotReadyError as error:
                        st.warning(
                            f"{error} Build/update the index in the Evidence network "
                            "popover first."
                        )
                    except (RuntimeError, ValueError, sqlite3.Error) as error:
                        st.error(f"Semantic comparison failed: {error}")
                    else:
                        st.session_state["map_semantic_edge_ids"] = tuple(
                            str(edge_id) for edge_id in matched
                        )
                        st.session_state["map_semantic_result_query"] = (
                            semantic_query.strip()
                        )
                        st.session_state["map_semantic_result_context"] = filter_context
                        if matched:
                            st.success(
                                f"Found {len(matched)} related evidence connection(s)."
                            )
                        else:
                            st.info("No related indexed claims were returned.")

            result_query = st.session_state.get("map_semantic_result_query")
            result_context = st.session_state.get("map_semantic_result_context")
            if result_query:
                st.caption(f"Showing vector results for: **{result_query}**")
                if (
                    result_query == st.session_state["map_semantic_query"].strip()
                    and result_context == filter_context
                ):
                    semantic_edge_ids = tuple(
                        st.session_state.get("map_semantic_edge_ids", ())
                    )

    semantic_node_count = 0
    semantic_arc_count = 0
    if semantic_edge_ids:
        semantic_node_count, semantic_arc_count = _add_semantic_matches_to_map(
            geo_data,
            graph_data,
            semantic_edge_ids,
            filter_state,
        )
        if semantic_edge_ids and not semantic_arc_count:
            st.caption(
                "Related claims were found, but none had a supported regional anchor "
                "to display on the map. They remain available in the Evidence network."
            )
        elif semantic_arc_count:
            st.caption(
                f"Showing {semantic_node_count} semantically related concept(s) and "
                f"{semantic_arc_count} dashed vector-match connection(s). "
                "Their map offsets are for context only."
            )

    with st.expander(":material/map: Map layers", expanded=False):
        st.caption(
            "Live layers are opt-in. EPA TRI reports are not measurements of personal "
            "exposure; NWS markers show forecast query points at state centroids. "
            "An ambient-air monitor/AQS feed is not configured in this build."
        )
        lcol1, lcol2, lcol3, lcol4 = st.columns(4)
        show_nodes = lcol1.checkbox("Regions and evidence nodes", value=True)
        show_arcs = lcol2.checkbox("Regional evidence connections", value=True)
        show_epa = lcol3.checkbox("Live EPA TRI Facilities", value=False)
        show_weather = lcol4.checkbox("Live NWS Weather", value=False)

    layers: list[pdk.Layer] = []
    nodes_df = pd.DataFrame(geo_data["nodes"])
    arcs_df = pd.DataFrame(geo_data["arcs"])

    if filter_state and not nodes_df.empty:
        nodes_df = nodes_df[
            (nodes_df["name"] == filter_state)
            | (nodes_df["anchor_region"] == filter_state)
        ]
        if not arcs_df.empty:
            arcs_df = arcs_df[arcs_df["region"] == filter_state]

    # Draw arcs first so state markers remain visible above dense relationships.
    if show_arcs and not arcs_df.empty:
        if semantic_arc_count:
            semantic_arcs_df = arcs_df[
                arcs_df["id"].astype(str).str.startswith("semantic:")
            ]
            regular_arcs_df = arcs_df[
                ~arcs_df["id"].astype(str).str.startswith("semantic:")
            ]
        else:
            semantic_arcs_df = pd.DataFrame()
            regular_arcs_df = arcs_df
        if not regular_arcs_df.empty:
            layers.append(
                pdk.Layer(
                    "ArcLayer",
                    data=regular_arcs_df,
                    get_source_position="source_position",
                    get_target_position="target_position",
                    get_source_color="color",
                    get_target_color="color",
                    get_width=3,
                    pickable=True,
                    auto_highlight=True,
                )
            )
        if not semantic_arcs_df.empty:
            layers.append(
                pdk.Layer(
                    "ArcLayer",
                    data=semantic_arcs_df,
                    get_source_position="source_position",
                    get_target_position="target_position",
                    get_source_color=[255, 152, 0, 240],
                    get_target_color=[255, 152, 0, 240],
                    get_width=4,
                    pickable=True,
                    auto_highlight=True,
                )
            )

    # Region markers and graph entities use different visual treatments.
    if show_nodes and not nodes_df.empty:
        region_df = nodes_df[nodes_df["entity_type"] == "Region"]
        evidence_df = nodes_df[
            nodes_df["location_scope"] == "schematic regional association"
        ]
        semantic_df = nodes_df[
            nodes_df["location_scope"] == "semantic regional map context"
        ]
        if not region_df.empty:
            layers.append(
                pdk.Layer(
                    "ScatterplotLayer",
                    data=region_df,
                    get_position="coordinates",
                    get_color=[21, 101, 192, 230],
                    get_radius=26000,
                    pickable=True,
                    auto_highlight=True,
                    radius_min_pixels=8,
                    radius_max_pixels=17,
                )
            )
        if not evidence_df.empty:
            layers.append(
                pdk.Layer(
                    "ScatterplotLayer",
                    data=evidence_df,
                    get_position="coordinates",
                    get_color="color",
                    get_radius=10000,
                    pickable=True,
                    auto_highlight=True,
                    radius_min_pixels=5,
                    radius_max_pixels=12,
                )
            )
        if not semantic_df.empty:
            layers.append(
                pdk.Layer(
                    "ScatterplotLayer",
                    data=semantic_df,
                    get_position="coordinates",
                    get_color=[255, 152, 0, 240],
                    get_radius=14000,
                    pickable=True,
                    auto_highlight=True,
                    radius_min_pixels=7,
                    radius_max_pixels=15,
                )
            )

    # 3. Live EPA TRI Facilities Layer
    tri_records: list[dict] = []
    if show_epa:
        epa_target = _epa_target_state(filter_state)
        if epa_target is None:
            st.warning(
                f"EPA TRI does not support a state-code mapping for {filter_state}. "
                "Choose a supported U.S. state."
            )
        else:
            target_state_name, target_state_code = epa_target
            st.caption(
                f"EPA TRI live layer: {target_state_name}"
                + (
                    " (Tennessee pilot; choose a state above to change the query)."
                    if filter_state is None
                    else "."
                )
            )
            try:
                epa_client = EPAEnvirofactsClient()
                epa_obs = epa_client.fetch_tri_observations(target_state_code, limit=20)
                for obs in epa_obs:
                    if obs.latitude is not None and obs.longitude is not None:
                        period = (
                            " - ".join(
                                value
                                for value in (obs.period_start, obs.period_end)
                                if value
                            )
                            or "not returned"
                        )
                        tri_records.append(
                            {
                                "name": obs.reporting_area or "EPA TRI Facility",
                                "coordinates": [obs.longitude, obs.latitude],
                                "color": [245, 124, 0, 200],
                                "facility_id": obs.station_or_facility_id,
                                "notes": obs.quality_notes
                                or "Industrial Chemical Reporter",
                                "tooltip_text": (
                                    f"{obs.source}: {obs.station_or_facility_id}\n"
                                    f"{obs.reporting_area or 'Regional Facility'}\n"
                                    f"Chemical: {obs.pollutant_or_chemical or 'not specified'}\n"
                                    f"Reporting period: {period}\n"
                                    f"Unit: {obs.unit or 'not provided'}\n"
                                    "Facility report, not an ambient concentration or "
                                    "personal exposure measurement.\n"
                                    f"{obs.quality_notes or ''}"
                                ),
                            }
                        )
            except (requests.RequestException, ValueError, KeyError) as exc:
                logger.warning("EPA live query failed in map overlay: %s", exc)

        if tri_records:
            tri_df = pd.DataFrame(tri_records)
            layers.append(
                pdk.Layer(
                    "ScatterplotLayer",
                    data=tri_df,
                    get_position="coordinates",
                    get_color="color",
                    get_radius=5000,
                    pickable=True,
                    radius_min_pixels=5,
                    radius_max_pixels=15,
                )
            )

    # 4. Live NWS Weather Layer
    if show_weather:
        weather_regions = (filter_state,) if filter_state else tuple(available_regions)
        with st.spinner(
            f"Fetching NWS forecasts for {len(weather_regions)} mapped region(s)..."
        ):
            weather_records = _fetch_nws_weather_records(weather_regions)

        if weather_records:
            w_df = pd.DataFrame(weather_records)
            layers.append(
                pdk.Layer(
                    "ScatterplotLayer",
                    data=w_df,
                    get_position="coordinates",
                    get_color="color",
                    get_radius=12000,
                    pickable=True,
                    radius_min_pixels=8,
                    radius_max_pixels=20,
                )
            )
        else:
            st.caption("NWS returned no forecast data for the mapped region(s).")

    # Viewport centering
    focused_nodes = [
        node for node in geo_data["nodes"] if node["entity_type"] == "Region"
    ]
    if map_focus and focused_nodes:
        c_lat = sum(node["lat"] for node in focused_nodes) / len(focused_nodes)
        c_lon = sum(node["lon"] for node in focused_nodes) / len(focused_nodes)
        zoom = 5.2 if len(focused_nodes) == 1 else 4.5
        view_state = pdk.ViewState(latitude=c_lat, longitude=c_lon, zoom=zoom, pitch=20)
    elif filter_state and (coordinates := get_state_centroid(filter_state)):
        c_lat, c_lon = coordinates
        view_state = pdk.ViewState(latitude=c_lat, longitude=c_lon, zoom=5.8, pitch=20)
    else:
        view_state = pdk.ViewState(latitude=38.5, longitude=-96.0, zoom=3.2, pitch=0)

    deck = pdk.Deck(
        layers=layers,
        initial_view_state=view_state,
        tooltip={"text": "{tooltip_text}"},
        map_style="light",
    )

    map_col, graph_col = st.columns([1.7, 1], gap="medium")
    with map_col:
        st.pydeck_chart(deck, width="stretch", height=560)
        st.markdown("**Map legend**")
        legend = [
            "<span style='color:#1565c0;'>●</span> Region centroid",
            "<span style='color:#c62828;'>●</span> Evidence node (schematic offset)",
        ]
        if show_epa:
            legend.append("<span style='color:#f57c00;'>●</span> EPA TRI facility")
        if show_weather:
            legend.append(
                "<span style='color:#03a9f4;'>●</span> NWS forecast query point"
            )
        if show_arcs:
            legend.append(
                "<span style='color:#2e7d32;'>—</span> Regional evidence connection"
            )
        st.markdown(" &nbsp;&nbsp; ".join(legend), unsafe_allow_html=True)
    with graph_col:
        preferred_focus = map_focus if isinstance(map_focus, str) else filter_state
        _render_graph_inset(data, preferred_focus)

    # Entity Detail Inspector
    with st.expander(":material/search: Inspect a mapped entity", expanded=False):
        entity_options = {node.name: node for node in data.nodes}
        selected_node_name = st.selectbox(
            "Entity",
            options=sorted(entity_options.keys()),
            key="geo_entity_inspector",
        )

        if selected_node_name:
            node_record = entity_options[selected_node_name]
            entity = entity_from_record(node_record)
            icol1, icol2 = st.columns([1, 1])

            with icol1:
                st.markdown(f"### {entity.name}")
                st.caption(f"**Entity Type:** {entity.entity_type.label}")
                if entity.description:
                    st.write(entity.description)

                related_edges = [
                    edge
                    for edge in data.edges
                    if edge.source_id == node_record.id
                    or edge.target_id == node_record.id
                ]
                st.markdown(f"**Knowledge Graph Connections ({len(related_edges)}):**")
                for edge in related_edges[:6]:
                    other_id = (
                        edge.target_id
                        if edge.source_id == node_record.id
                        else edge.source_id
                    )
                    other_name = next(
                        (node.name for node in data.nodes if node.id == other_id),
                        str(other_id),
                    )
                    st.markdown(
                        f"- *{edge.relationship_label}* `{other_name}` "
                        f"([{edge.evidence_state.replace('_', ' ').capitalize()}])"
                    )
                    if edge.summary:
                        st.caption(f"  {edge.summary}")

            with icol2:
                st.markdown("### Live public API records")
                if st.button("Fetch entity records", key="fetch_geo_entity"):
                    fetch_res = entity.fetch(FetchContext(region=filter_state))
                    if fetch_res.status.value == "ok":
                        st.success(
                            f"Source: `{fetch_res.source}` "
                            f"({len(fetch_res.records)} record(s))"
                        )
                        for record in fetch_res.records[:3]:
                            if hasattr(record, "__dict__"):
                                st.json(
                                    {
                                        key: value
                                        for key, value in vars(record).items()
                                        if value is not None
                                    }
                                )
                            elif isinstance(record, dict):
                                st.json(
                                    {
                                        key: value
                                        for key, value in record.items()
                                        if value is not None
                                    }
                                )
                            else:
                                st.write(record)
                    else:
                        st.info(
                            f"Status: {fetch_res.status.value}. "
                            f"{fetch_res.message or ''}"
                        )

                if entity.entity_type.value in (
                    "condition",
                    "chemical",
                    "pollutant",
                    "mechanism",
                ) and st.button("Search Europe PMC", key="search_geo_entity_papers"):
                    papers = EuropePMCClient().search(f'"{entity.name}"', page_size=3)
                    if papers:
                        for paper in papers:
                            st.markdown(f"**{paper.get('title')}**")
                            st.caption(
                                f"{paper.get('authorString', '')} "
                                f"({paper.get('pubYear', '')}) - "
                                f"*{paper.get('journalTitle', '')}*"
                            )
                            if paper.get("pmid"):
                                st.markdown(
                                    f"[PubMed {paper.get('pmid')}]"
                                    f"(https://pubmed.ncbi.nlm.nih.gov/"
                                    f"{paper.get('pmid')})"
                                )
                    else:
                        st.caption(f"No indexed Europe PMC papers for '{entity.name}'.")
