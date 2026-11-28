"""Interactive US Map component overlaying the knowledge graph with live public API observations."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import pydeck as pdk
import requests
import streamlit as st

logger = logging.getLogger(__name__)

from utils.api.epa import EPAEnvirofactsClient
from utils.api.europe_pmc import EuropePMCClient
from utils.api.nws import NWSWeatherClient
from utils.entities import FetchContext, entity_from_record
from utils.geo import build_geospatial_graph_data, get_state_centroid
from utils.graph import KnowledgeGraphService

NWS_CACHE_TTL_SECONDS = 900
NWS_MAX_WORKERS = 8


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


def _fetch_nws_weather_records(region_names: tuple[str, ...]) -> list[dict[str, object]]:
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

    st.subheader("3D evidence map")
    st.caption("Explore regional evidence and optional live environmental layers.")

    data = service.load()
    available_regions = sorted(
        {
            node.name
            for node in data.nodes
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
        filter_state = None if selected_region == "All Mapped Regions" else selected_region
        ctx = FetchContext(region=filter_state)
        geo_data = build_geospatial_graph_data(data, context=ctx)
        st.metric("Mapped Graph Entities", len(geo_data["nodes"]))
    with col3:
        st.metric("Spatial Relationship Arcs", len(geo_data["arcs"]))

    with st.expander(":material/map: Map layers", expanded=False):
        st.caption("Live EPA and weather overlays are opt-in.")
        lcol1, lcol2, lcol3, lcol4 = st.columns(4)
        show_nodes = lcol1.checkbox("Graph Nodes", value=True)
        show_arcs = lcol2.checkbox("Relationship Arcs", value=False)
        show_epa = lcol3.checkbox("Live EPA TRI Facilities", value=False)
        show_weather = lcol4.checkbox("Live NWS Weather", value=False)

    layers: list[pdk.Layer] = []
    nodes_df = pd.DataFrame(geo_data["nodes"])
    arcs_df = pd.DataFrame(geo_data["arcs"])

    if filter_state and not nodes_df.empty:
        # Filter nodes linked directly to selected region or representing the region itself.
        linked_node_ids = {
            arc["source_id"]
            for arc in geo_data["arcs"]
            if arc["target_name"] == filter_state
        } | {
            arc["target_id"]
            for arc in geo_data["arcs"]
            if arc["source_name"] == filter_state
        }
        for n in geo_data["nodes"]:
            if n["name"] == filter_state:
                linked_node_ids.add(n["id"])
        if linked_node_ids:
            nodes_df = nodes_df[nodes_df["id"].isin(linked_node_ids)]
            if not arcs_df.empty:
                arcs_df = arcs_df[
                    (arcs_df["source_id"].isin(linked_node_ids))
                    & (arcs_df["target_id"].isin(linked_node_ids))
                ]

    # Draw arcs first so state markers remain visible above dense relationships.
    if show_arcs and not arcs_df.empty:
        layers.append(
            pdk.Layer(
                "ArcLayer",
                data=arcs_df,
                get_source_position="source_position",
                get_target_position="target_position",
                get_source_color="color",
                get_target_color="color",
                get_width=3,
                pickable=True,
                auto_highlight=True,
            )
        )

    # Draw regular entities before the more prominent state/territory markers.
    if show_nodes and not nodes_df.empty:
        entity_df = nodes_df[nodes_df["entity_type"] != "Region"]
        region_df = nodes_df[nodes_df["entity_type"] == "Region"]
        if not entity_df.empty:
            layers.append(
                pdk.Layer(
                    "ScatterplotLayer",
                    data=entity_df,
                    get_position="coordinates",
                    get_color="color",
                    get_radius="size * 2500",
                    pickable=True,
                    auto_highlight=True,
                    radius_min_pixels=5,
                    radius_max_pixels=20,
                )
            )
        if not region_df.empty:
            layers.append(
                pdk.Layer(
                    "ScatterplotLayer",
                    data=region_df,
                    get_position="coordinates",
                    get_color=[21, 101, 192, 240],
                    get_radius=30000,
                    pickable=True,
                    auto_highlight=True,
                    radius_min_pixels=8,
                    radius_max_pixels=15,
                )
            )

    # 3. Live EPA TRI Facilities Layer
    tri_records: list[dict] = []
    if show_epa:
        target_state = filter_state or "Tennessee"
        try:
            epa_client = EPAEnvirofactsClient()
            epa_obs = epa_client.fetch_tri_observations(target_state, limit=20)
            for obs in epa_obs:
                if obs.latitude is not None and obs.longitude is not None:
                    tri_records.append(
                        {
                            "name": obs.reporting_area or "EPA TRI Facility",
                            "coordinates": [obs.longitude, obs.latitude],
                            "color": [245, 124, 0, 200],
                            "facility_id": obs.station_or_facility_id,
                            "notes": obs.quality_notes or "Industrial Chemical Reporter",
                            "tooltip_text": (
                                f"EPA TRI: {obs.station_or_facility_id}\n"
                                f"{obs.reporting_area or 'Regional Facility'}\n"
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
    if filter_state and get_state_centroid(filter_state):
        c_lat, c_lon = get_state_centroid(filter_state)  # type: ignore[misc]
        view_state = pdk.ViewState(latitude=c_lat, longitude=c_lon, zoom=5.8, pitch=35)
    else:
        view_state = pdk.ViewState(latitude=38.5, longitude=-96.0, zoom=3.6, pitch=30)

    deck = pdk.Deck(
        layers=layers,
        initial_view_state=view_state,
        tooltip={"text": "{tooltip_text}"},
        map_style="light",
    )

    st.pydeck_chart(deck, width="stretch", height=600)

    # Map Legend
    st.markdown("**Map legend**")
    st.markdown(
        """
        <div style="display: flex; flex-wrap: wrap; gap: 14px; font-size: 13px; margin-top: 4px; margin-bottom: 16px;">
            <span><span style="color:#1565c0;">■</span> Region</span>
            <span><span style="color:#c62828;">●</span> Condition</span>
            <span><span style="color:#6a1b9a;">⬡</span> Pollutant</span>
            <span><span style="color:#8e24aa;">◆</span> Chemical</span>
            <span><span style="color:#00838f;">▲</span> Organism</span>
            <span><span style="color:#f57c00;">●</span> Live EPA TRI Facility</span>
            <span><span style="color:#03a9f4;">●</span> Live NWS Weather</span>
            <span><span style="color:#ef6c00;">—</span> Arc: Limited Evidence</span>
            <span><span style="color:#2e7d32;">—</span> Arc: Reviewed Support</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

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
                    if edge.source_id == node_record.id or edge.target_id == node_record.id
                ]
                st.markdown(f"**Knowledge Graph Connections ({len(related_edges)}):**")
                for edge in related_edges[:6]:
                    other_id = (
                        edge.target_id if edge.source_id == node_record.id else edge.source_id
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
                    fetch_res = entity.fetch(
                        FetchContext(region=filter_state or "Tennessee")
                    )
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
                    papers = EuropePMCClient().search(
                        f'"{entity.name}"', page_size=3
                    )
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
