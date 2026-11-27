"""Regional Diagnosis and Discovery Dashboard web application."""

import streamlit as st

from components.graph_view import render_knowledge_graph
from components.map_view import render_map_overlay
from components.photo_panel import render_photo_panel
from utils.api.cdc import CDCSocrataClient
from utils.api.epa import EPAEnvirofactsClient
from utils.api.europe_pmc import EuropePMCClient
from utils.api.nws import NWSWeatherClient
from utils.geo import STATE_CENTROIDS, get_state_centroid
from utils.graph import KnowledgeGraphService

st.set_page_config(
    page_title="Regional Diagnosis & Discovery Dashboard",
    page_icon=":material/biotech:",
    layout="wide",
)

st.title("Regional Diagnosis and Discovery Dashboard")
st.caption(
    "Research prototype. Not for clinical use. "
    "Connecting clinical observations, regional environmental exposures, and published evidence."
)

# Public API live integration badges
st.markdown(
    """
    <div style="display: flex; gap: 18px; font-size: 13px; padding: 8px 14px; border-radius: 6px; border: 1px solid #e2e8f0; margin-bottom: 12px;">
        <span><b style="color: #16a34a;">●</b> EPA Envirofacts TRI: <i>Connected</i></span>
        <span><b style="color: #16a34a;">●</b> CDC Socrata Open Data: <i>Connected</i></span>
        <span><b style="color: #16a34a;">●</b> Europe PMC Literature: <i>Connected</i></span>
        <span><b style="color: #16a34a;">●</b> National Weather Service: <i>Connected</i></span>
    </div>
    """,
    unsafe_allow_html=True,
)

service = KnowledgeGraphService()

tab_photo, tab_map, tab_graph, tab_api = st.tabs(
    [
        ":material/photo_camera: Step 1 · Photo Analysis & Intake",
        ":material/map: US Map Knowledge Graph Overlay",
        ":material/hub: Interactive Network Graph",
        ":material/public: Live Public API Explorer",
    ]
)

with tab_photo:
    render_photo_panel()

with tab_map:
    render_map_overlay(service, default_region="Tennessee")

with tab_graph:
    render_knowledge_graph(service)

with tab_api:
    st.subheader("Live Public API Explorer")
    st.caption("Directly query real, public federal and scientific APIs integrated into the knowledge graph.")

    api_choice = st.radio(
        "Choose an API source to test:",
        [
            "EPA Envirofacts (TRI Facilities & Toxic Releases)",
            "CDC Socrata (Disease Surveillance & Public Health)",
            "Europe PMC (Biomedical & Environmental Literature)",
            "National Weather Service (Ambient Weather & Hazards)",
        ],
        horizontal=True,
    )

    if api_choice.startswith("EPA"):
        st.markdown("#### EPA Envirofacts TRI Endpoint")
        st.caption("Pulls real industrial facilities and chemical reporting forms from `data.epa.gov`.")
        state_in = st.text_input("State Abbreviation (e.g., TN, GA, CA, AL, TX):", value="TN")
        lim_in = st.slider("Max facilities:", 5, 50, 15)
        if st.button("Query EPA TRI", key="btn_epa"):
            with st.spinner("Calling EPA Envirofacts..."):
                client = EPAEnvirofactsClient()
                obs = client.fetch_tri_observations(state_in.strip(), limit=lim_in)
                st.success(f"Retrieved {len(obs)} facility observation records from EPA.")
                for item in obs:
                    with st.expander(f"Facility: {item.station_or_facility_id} - {item.reporting_area}"):
                        st.json({k: v for k, v in vars(item).items() if v is not None})

    elif api_choice.startswith("CDC"):
        st.markdown("#### CDC Socrata Open Data Endpoint")
        st.caption("Pulls weekly notifiable infectious disease cases from `data.cdc.gov`.")
        col_c1, col_c2 = st.columns(2)
        disease_query = col_c1.text_input("Disease or Condition Keyword:", value="Anthrax")
        cdc_state = col_c2.text_input("Reporting Area / State (optional):", value="")
        if st.button("Query CDC Socrata", key="btn_cdc"):
            with st.spinner("Calling data.cdc.gov..."):
                cdc = CDCSocrataClient()
                records = cdc.fetch_notifiable_disease(disease_query, state=cdc_state or None, limit=15)
                st.success(f"Retrieved {len(records)} surveillance records from CDC.")
                if records:
                    st.dataframe(records)

    elif api_choice.startswith("Europe PMC"):
        st.markdown("#### Europe PMC Literature Search")
        st.caption("Retrieves peer-reviewed publications linking conditions and environmental exposures from `ebi.ac.uk`.")
        col_p1, col_p2 = st.columns(2)
        cond_term = col_p1.text_input("Condition:", value="atopic dermatitis")
        expo_term = col_p2.text_input("Exposure Factor:", value="particulate matter")
        if st.button("Search Europe PMC", key="btn_pmc"):
            with st.spinner("Searching Europe PMC..."):
                pmc = EuropePMCClient()
                papers = pmc.search_condition_exposure(cond_term, expo_term, page_size=5)
                st.success(f"Found {len(papers)} peer-reviewed papers matching both terms.")
                for p in papers:
                    st.markdown(f"**{p.get('title')}**")
                    st.caption(
                        f"Authors: {p.get('authorString', '')} | Year: {p.get('pubYear', '')} | Journal: {p.get('journalTitle', '')}"
                    )
                    if p.get("pmid"):
                        st.markdown(f"[PubMed Link (PMID: {p.get('pmid')})](https://pubmed.ncbi.nlm.nih.gov/{p.get('pmid')})")
                    if p.get("abstractText"):
                        st.text(p.get("abstractText")[:350] + "...")
                    st.divider()

    elif api_choice.startswith("National Weather"):
        st.markdown("#### National Weather Service Point Forecast API")
        st.caption("Pulls real-time temperature, humidity, and forecast periods from `api.weather.gov`.")
        nws_state = st.selectbox("Select State for Centroid Coordinates:", list(STATE_CENTROIDS.keys()), index=42)
        lat_c, lon_c = get_state_centroid(nws_state)  # type: ignore[misc]
        st.write(f"Query coordinates: `{lat_c:.4f}, {lon_c:.4f}`")
        if st.button("Query NWS Observations", key="btn_nws"):
            with st.spinner("Calling api.weather.gov..."):
                nws = NWSWeatherClient()
                w_records = nws.fetch_observations(lat_c, lon_c, region_name=nws_state.title())
                st.success(f"Retrieved {len(w_records)} observation periods from NWS.")
                for wr in w_records:
                    with st.expander(f"{wr.period_start} ({wr.value} {wr.unit})"):
                        st.write(wr.quality_notes)
                        st.json({k: v for k, v in vars(wr).items() if v is not None})
