"""Regional Diagnosis and Discovery Dashboard web application."""

import streamlit as st

from components.graph_view import render_knowledge_graph
from components.map_view import render_map_overlay
from components.photo_panel import (
    render_case_results,
    render_case_review_status,
    render_photo_panel,
)
from utils.case_pipeline import CaseAnalysisService
from utils.graph import KnowledgeGraphService

st.set_page_config(
    page_title="Regional Case Evidence Dashboard",
    page_icon=":material/biotech:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    .block-container {
        max-width: 1680px;
        padding-top: 1.25rem;
        padding-bottom: 2rem;
    }
    div[data-testid="stVerticalBlockBorderWrapper"] {
        border: 1px solid #dfe6ee;
        border-radius: 14px;
        box-shadow: 0 8px 24px rgba(20, 42, 68, 0.07);
        padding: 1rem 1.1rem;
    }
    div[data-testid="stMetric"] {
        border: 1px solid #e8edf3;
        border-radius: 10px;
        padding: 0.55rem 0.75rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Regional Case Evidence")
st.caption(
    "A case-centered research workflow connecting optional context, broad regional "
    "records, skin-photo suggestions, and published evidence. It does not diagnose; "
    "case-level decision support requires clinician review."
)
service = KnowledgeGraphService()
case_pipeline = CaseAnalysisService(service)

intake_addon, review_addon, regional_addon, graph_addon = st.columns(4, gap="small")
with (
    intake_addon,
    st.popover(
        "Case intake",
        icon=":material/psychology:",
        width="stretch",
    ),
):
    render_photo_panel(case_pipeline)

with (
    review_addon,
    st.popover(
        "Case review",
        icon=":material/clinical_notes:",
        width="stretch",
    ),
):
    render_case_review_status()

with (
    regional_addon,
    st.popover(
        "Regional evidence",
        icon=":material/public:",
        width="stretch",
    ),
):
    st.caption(
        "Regional lookups run only after Analyze case and only for a selected "
        "state. EPA TRI represents facility reporting, not ambient concentrations "
        "or personal exposure. NWS records are forecast context, not exposure data."
    )
    st.caption(
        "The map below shows evidence-linked concepts at schematic regional "
        "offsets. Ambient-air monitor/AQS data is not configured in this build."
    )

with (
    graph_addon,
    st.popover(
        "Evidence network",
        icon=":material/hub:",
        width="stretch",
    ),
):
    render_knowledge_graph(service)

with st.container(border=True):
    render_case_results()

with st.container(border=True):
    selected_region = st.session_state.get("case_region")
    default_region = (
        selected_region
        if isinstance(selected_region, str) and selected_region != "Not specified"
        else None
    )
    render_map_overlay(service, default_region=default_region)
