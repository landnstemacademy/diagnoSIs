"""Compact live public API query panel."""

import requests
import streamlit as st

from utils.api.cdc import CDCSocrataClient
from utils.api.epa import EPAEnvirofactsClient
from utils.api.europe_pmc import EuropePMCClient
from utils.api.nws import NWSWeatherClient
from utils.geo import STATE_CENTROIDS, get_state_centroid


def render_api_explorer() -> None:
    """Render the on-demand query controls for integrated public data sources."""
    st.subheader("Live API explorer")
    st.caption("Query public health, environmental, weather, and literature sources.")

    api_choice = st.selectbox(
        "Data source",
        [
            "EPA Envirofacts (TRI facilities)",
            "CDC Socrata (disease surveillance)",
            "Europe PMC (scientific literature)",
            "National Weather Service (weather)",
        ],
    )

    if api_choice.startswith("EPA"):
        st.caption("Search industrial facilities and chemical reporting forms.")
        state = st.text_input("State abbreviation", value="TN", key="api_epa_state")
        limit = st.slider("Maximum facilities", 5, 50, 15, key="api_epa_limit")
        if st.button("Query EPA TRI", key="btn_epa"):
            with st.spinner("Calling EPA Envirofacts..."):
                observations = EPAEnvirofactsClient().fetch_tri_observations(
                    state.strip(), limit=limit
                )
            st.success(f"Retrieved {len(observations)} facility observation records.")
            for item in observations:
                with st.expander(
                    f"Facility: {item.station_or_facility_id} - {item.reporting_area}"
                ):
                    st.json({key: value for key, value in vars(item).items() if value is not None})

    elif api_choice.startswith("CDC"):
        st.caption("Search weekly notifiable infectious disease case data.")
        disease = st.text_input(
            "Disease or condition", value="Anthrax", key="api_cdc_disease"
        )
        state = st.text_input("Reporting area / state (optional)", key="api_cdc_state")
        if st.button("Query CDC Socrata", key="btn_cdc"):
            with st.spinner("Calling data.cdc.gov..."):
                records = CDCSocrataClient().fetch_notifiable_disease(
                    disease, state=state or None, limit=15
                )
            st.success(f"Retrieved {len(records)} surveillance records.")
            if records:
                st.dataframe(records, width="stretch")

    elif api_choice.startswith("Europe PMC"):
        st.caption("Find publications that discuss a condition and exposure together.")
        condition = st.text_input(
            "Condition", value="atopic dermatitis", key="api_pmc_condition"
        )
        exposure = st.text_input(
            "Exposure factor", value="particulate matter", key="api_pmc_exposure"
        )
        if st.button("Search Europe PMC", key="btn_pmc"):
            with st.spinner("Searching Europe PMC..."):
                try:
                    papers = EuropePMCClient().search_condition_exposure(
                        condition, exposure, page_size=5
                    )
                except (OSError, TypeError, ValueError, requests.RequestException) as error:
                    st.error(f"Europe PMC search failed: {error}")
                else:
                    st.success(f"Found {len(papers)} publication(s).")
                    for paper in papers:
                        st.markdown(f"**{paper.get('title')}**")
                        st.caption(
                            f"Authors: {paper.get('authorString', '')} | "
                            f"Year: {paper.get('pubYear', '')} | "
                            f"Journal: {paper.get('journalTitle', '')}"
                        )
                        if paper.get("pmid"):
                            st.markdown(
                                f"[PubMed Link (PMID: {paper.get('pmid')})]"
                                f"(https://pubmed.ncbi.nlm.nih.gov/{paper.get('pmid')})"
                            )
                        if paper.get("abstractText"):
                            st.text(paper.get("abstractText", "")[:350] + "...")
                        st.divider()

    else:
        st.caption("Retrieve forecast observations near a state's centroid.")
        state = st.selectbox(
            "State",
            list(STATE_CENTROIDS.keys()),
            index=42,
            key="api_nws_state",
        )
        latitude, longitude = get_state_centroid(state)  # type: ignore[misc]
        st.caption(f"Coordinates: {latitude:.4f}, {longitude:.4f}")
        if st.button("Query NWS observations", key="btn_nws"):
            with st.spinner("Calling api.weather.gov..."):
                records = NWSWeatherClient().fetch_observations(
                    latitude, longitude, region_name=state.title()
                )
            st.success(f"Retrieved {len(records)} observation periods.")
            for record in records:
                with st.expander(f"{record.period_start} ({record.value} {record.unit})"):
                    st.write(record.quality_notes)
                    st.json(
                        {
                            key: value
                            for key, value in vars(record).items()
                            if value is not None
                        }
                    )
