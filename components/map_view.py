"""Interactive US Map component overlaying the knowledge graph with live public API observations."""

from __future__ import annotations

import logging

import pandas as pd
import pydeck as pdk
import requests
import streamlit as st

logger = logging.getLogger(__name__)

from utils.api.epa import EPAEnvirofactsClient
from utils.api.europe_pmc import EuropePMCClient
from utils.api.nws import NWSWeatherClient
from utils.entities import FetchContext, entity_from_record
from utils.geo import STATE_CENTROIDS, build_geospatial_graph_data, get_state_centroid
from utils.graph import KnowledgeGraphService


def render_map_overlay(
    service: KnowledgeGraphService,
    default_region: str = "Tennessee",
) -> None:
    st.markdown(
        """
        <style>
        div.deck-tooltip, .deck-tooltip {
            max-width: 290px !important;
            white-space: pre-wrap !important;
            overflow-wrap: anywhere !important;
            word-break: break-word !important;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.3) !important;
            border-radius: 6px !important;
            line-height: 1.35 !important;
            pointer-events: none !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Geospatial Knowledge Graph & Public API Overlay")
    st.caption(
        "Interactive geospatial projection of scientific knowledge graph entities and "
        "live observations from EPA Envirofacts, National Weather Service, and CDC."
    )

    data = service.load()
    available_regions = sorted(
        {node.name for node in data.nodes if node.entity_type.value == "region"}
    )
    if not available_regions:
        available_regions = ["Tennessee", "Alabama", "Georgia", "Texas", "California"]

    col1, col2, col3 = st.columns([1.5, 1.5, 2])
    with col1:
        selected_region = st.selectbox(
            "Filter Region / State",
            options=["All Mapped Regions"] + available_regions,
            index=1 if default_region in available_regions else 0,
            key="map_region_select",
        )
    with col2:
        filter_state = None if selected_region == "All Mapped Regions" else selected_region
        ctx = FetchContext(region=filter_state)
        geo_data = build_geospatial_graph_data(data, context=ctx)
        st.metric("Mapped Graph Entities", len(geo_data["nodes"]))
    with col3:
        st.metric("Spatial Relationship Arcs", len(geo_data["arcs"]))

    with st.expander(":material/map: Map Layer & Display Controls", expanded=True):
        lcol1, lcol2, lcol3, lcol4 = st.columns(4)
        show_nodes = lcol1.checkbox("Graph Nodes", value=True)
        show_arcs = lcol2.checkbox("Relationship Arcs", value=True)
        show_epa = lcol3.checkbox("Live EPA TRI Facilities", value=True)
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

    # 1. Knowledge Graph Nodes Layer
    if show_nodes and not nodes_df.empty:
        layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                data=nodes_df,
                get_position="coordinates",
                get_color="color",
                get_radius="size * 2500",
                pickable=True,
                auto_highlight=True,
                radius_min_pixels=6,
                radius_max_pixels=25,
            )
        )

    # 2. Knowledge Graph Relationship Arcs Layer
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
        weather_records: list[dict] = []
        center_target = filter_state or "Tennessee"
        coords = get_state_centroid(center_target) or STATE_CENTROIDS["tennessee"]
        try:
            nws_client = NWSWeatherClient()
            w_obs = nws_client.fetch_observations(coords[0], coords[1], region_name=center_target)
            for w in w_obs:
                weather_records.append(
                    {
                        "name": f"NWS: {w.reporting_area}",
                        "coordinates": [coords[1], coords[0]],
                        "color": [3, 169, 244, 220],
                        "notes": f"{w.value} {w.unit} - {w.quality_notes}",
                        "tooltip_text": (
                            f"NWS: {w.reporting_area}\n"
                            f"{w.value} {w.unit}\n"
                            f"{w.quality_notes or ''}"
                        ),
                    }
                )
        except (requests.RequestException, ValueError, KeyError) as exc:
            logger.warning("NWS live query failed in map overlay: %s", exc)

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

    st.pydeck_chart(deck, use_container_width=True)

    # Map Legend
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
    st.divider()
    st.subheader(":material/search: Geospatial Entity & Public API Inspector")
    entity_options = {node.name: node for node in data.nodes}
    selected_node_name = st.selectbox(
        "Select an entity to inspect live public API records & graph connections:",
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

            # Check connected edges in knowledge graph
            related_edges = [
                e
                for e in data.edges
                if e.source_id == node_record.id or e.target_id == node_record.id
            ]
            st.markdown(f"**Knowledge Graph Connections ({len(related_edges)}):**")
            for e in related_edges[:6]:
                other_id = e.target_id if e.source_id == node_record.id else e.source_id
                other_name = next(
                    (n.name for n in data.nodes if n.id == other_id), str(other_id)
                )
                st.markdown(
                    f"- *{e.relationship_label}* `{other_name}` "
                    f"([{e.evidence_state.replace('_', ' ').capitalize()}])"
                )
                if e.summary:
                    st.caption(f"  {e.summary}")

        with icol2:
            st.markdown("### Live Public API Records")
            fetch_res = entity.fetch(FetchContext(region=filter_state or "Tennessee"))

            if fetch_res.status.value == "ok":
                st.success(f"Source: `{fetch_res.source}` ({len(fetch_res.records)} record(s))")
                for rec in fetch_res.records[:3]:
                    if hasattr(rec, "__dict__"):
                        st.json({k: v for k, v in vars(rec).items() if v is not None})
                    elif isinstance(rec, dict):
                        st.json({k: v for k, v in rec.items() if v is not None})
                    else:
                        st.write(rec)
            else:
                st.info(f"Status: {fetch_res.status.value}. {fetch_res.message or ''}")

            # Also offer Europe PMC literature search for conditions and chemicals
            if entity.entity_type.value in ("condition", "chemical", "pollutant", "mechanism"):
                with st.expander(":material/menu_book: Live Europe PMC Scientific Literature"):
                    pmc = EuropePMCClient()
                    papers = pmc.search(f'"{entity.name}"', page_size=3)
                    if papers:
                        for p in papers:
                            st.markdown(f"**{p.get('title')}**")
                            st.caption(
                                f"{p.get('authorString', '')} ({p.get('pubYear', '')}) "
                                f"- *{p.get('journalTitle', '')}*"
                            )
                            if p.get("pmid"):
                                st.markdown(f"[PubMed {p.get('pmid')}](https://pubmed.ncbi.nlm.nih.gov/{p.get('pmid')})")
                    else:
                        st.caption(f"No indexed Europe PMC papers for '{entity.name}'.")
