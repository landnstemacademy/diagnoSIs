"""Regional Diagnosis and Discovery Dashboard web application."""

import streamlit as st

from components.ai_discovery import render_ai_discovery
from components.api_explorer import render_api_explorer
from components.graph_view import render_knowledge_graph
from components.map_view import render_map_overlay
from components.photo_panel import render_photo_panel
from utils.graph import KnowledgeGraphService

st.set_page_config(
    page_title="Regional Diagnosis & Discovery Dashboard",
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

st.title("Regional Diagnosis & Discovery")
st.caption(
    "A research workspace connecting clinical observations, regional environmental "
    "exposures, and published evidence. Not for clinical use."
)
service = KnowledgeGraphService()

ai_addon, intake_addon, api_addon, graph_addon = st.columns(4, gap="small")
with ai_addon, st.popover(
    "AI Discovery",
    icon=":material/psychology:",
    width="stretch",
):
    render_ai_discovery(service)

with intake_addon, st.popover(
    "Case intake",
    icon=":material/add_a_photo:",
    width="stretch",
):
    render_photo_panel()

with api_addon, st.popover(
    "Live APIs",
    icon=":material/public:",
    width="stretch",
):
    render_api_explorer()

with graph_addon, st.popover(
    "Evidence network",
    icon=":material/hub:",
    width="stretch",
):
    render_knowledge_graph(service)

with st.container(border=True):
    render_map_overlay(service, default_region="Tennessee")
