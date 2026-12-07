"""Regional Diagnosis and Discovery Dashboard web application."""

import streamlit as st

from components.ai_discovery import render_ai_discovery
from components.graph_view import render_knowledge_graph
from components.map_view import render_map_overlay
from components.photo_panel import (
    render_case_results,
    render_case_review_status,
    render_photo_panel,
)
from utils.case_pipeline import CaseAnalysisService
from utils.graph import KnowledgeGraphService
from utils.language import install_streamlit_text_simplifier

st.set_page_config(
    page_title="dAIgnosis",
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
    .brand-title {
        color: var(--text-color);
        font-size: 3.5rem;
        padding-bottom: 0.4em;
        white-space: nowrap;
    }
    .st-key-mode_selector {
        margin-top: 2rem;
    }
    .st-key-mode_selector [data-testid="stButton"] button {
        min-height: 1.2rem;
        padding: 0.2rem 0.8rem;
        font-size: 0.8rem;
    }
    .st-key-mode_selector [data-testid="stBaseButton-primary"] {
        background-color: #0b7132 !important;
        border-color: #0b7132 !important;
        color: #ffffff !important;
    }
    .st-key-mode_selector [data-testid="stBaseButton-primary"]:hover {
        background-color: #075f29 !important;
        border-color: #075f29 !important;
    }
    .brand-ai {
        display: inline-block;
        position: relative;
        color: #16ae4b;
        font-size: 0.9em;
        line-height: 1;
        margin: 0 0.15em;
        vertical-align: middle;
    }
    .brand-ai-a {
        display: inline-block;
        transform: rotate(90deg);
        transform-origin: center;
    }
    .brand-ai-i {
        position: absolute;
        top: calc(100% - 0.5em);
        left: 50%;
        line-height: 1;
        transform: translateX(-50%) rotate(90deg);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

title_column, mode_column, _ = st.columns(
    [2.2, 2.0, 2.8],
    vertical_alignment="top",
)
with title_column:
    st.markdown(
        '<h1 class="brand-title" aria-label="dAIgnosis">'
        'd<span class="brand-ai"><span class="brand-ai-a">A</span>'
        '<span class="brand-ai-i">I</span></span>'
        "gnosis</h1>",
        unsafe_allow_html=True,
    )

if "language_mode" not in st.session_state:
    st.session_state.language_mode = "expert"

with mode_column, st.container(key="mode_selector"):
    expert_column, simple_column = st.columns(2, gap="small")
    if expert_column.button(
        "Expert Mode",
        type="primary"
        if st.session_state.language_mode == "expert"
        else "secondary",
        width="stretch",
        key="expert_mode_toggle",
    ):
        st.session_state.language_mode = "expert"
        st.session_state.pop("language_mode_error", None)
    if simple_column.button(
        "Simple Mode",
        type="primary"
        if st.session_state.language_mode == "simple"
        else "secondary",
        width="stretch",
        key="simple_mode_toggle",
    ):
        st.session_state.language_mode = "simple"
        st.session_state.pop("language_mode_error", None)

font_import = (
    '@import url("https://fonts.googleapis.com/css2?family=Permanent+Marker&display=swap");'
    if st.session_state.language_mode == "simple"
    else ""
)
font_family = (
    '"Permanent Marker", cursive'
    if st.session_state.language_mode == "simple"
    else '"Times New Roman", Times, serif'
)
st.markdown(
    f"""
    <style>
    {font_import}
    [data-testid="stAppViewContainer"] *:not([data-testid="stIconMaterial"]):not([class*="material-icons"]):not([class*="material-symbols"]) {{
        font-family: {font_family} !important;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

install_streamlit_text_simplifier()

st.caption(
    "A case-centered research workflow connecting optional context, broad regional "
    "records, skin-photo suggestions, and published evidence. It does not diagnose. "
    "Case-level decision support requires clinician review."
)
if st.session_state.language_mode == "simple":
    st.caption(
        "Simple Mode uses Gemini to simplify public evidence and built-in text. "
        "Text matching user-entered values is left unchanged and is not sent."
    )
service = KnowledgeGraphService()
case_pipeline = CaseAnalysisService(service)

intake_addon, review_addon, discovery_addon, graph_addon = st.columns(4, gap="small")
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
    discovery_addon,
    st.popover(
        "AI discovery",
        icon=":material/auto_awesome:",
        width="stretch",
    ),
):
    render_ai_discovery(service)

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
