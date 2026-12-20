"""Regional Diagnosis and Discovery Dashboard web application."""

import sys

import streamlit as st

from components.graph_view import render_knowledge_graph
from components.photo_panel import (
    render_case_results,
    render_case_review_status,
    render_photo_panel,
)
from utils.case_pipeline import CaseAnalysisService
from utils.graph import KnowledgeGraphService

IS_BROWSER_RUNTIME = sys.platform == "emscripten"

if not IS_BROWSER_RUNTIME:
    from components.ai_discovery import render_ai_discovery
    from components.map_view import render_map_overlay
    from utils.language import install_streamlit_text_simplifier

st.set_page_config(
    page_title="diagnoSIs",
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
    .st-key-case_voice_capture {
        margin: 0;
        padding: 0 !important;
        border: 0 !important;
        border-radius: 0 !important;
        background: transparent !important;
        box-shadow: none !important;
    }
    .st-key-case_voice_capture iframe,
    iframe[title="case_voice_capture"] {
        display: block;
        border: 0 !important;
        background: transparent !important;
        box-shadow: none !important;
    }
    div[data-testid="stVerticalBlockBorderWrapper"]:has(.st-key-case_voice_capture) {
        padding: 0 !important;
        border: 0 !important;
        border-radius: 0 !important;
        background: transparent !important;
        box-shadow: none !important;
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
        '<h1 class="brand-title" aria-label="diagnoSIs">'
        'diagno<span style="color: #16ae4b;">SI</span>s</h1>',
        unsafe_allow_html=True,
    )

if IS_BROWSER_RUNTIME:
    st.session_state.language_mode = "expert"
else:
    if st.session_state.get("language_mode") not in {"expert", "simple"}:
        st.session_state.language_mode = "expert"

    def set_language_mode(mode: str) -> None:
        st.session_state.language_mode = mode
        st.session_state.pop("language_mode_error", None)

    with mode_column, st.container(key="mode_selector"):
        expert_column, simple_column = st.columns(2, gap="small")
        if expert_column.button(
            "Expert Mode",
            type=(
                "primary"
                if st.session_state.language_mode == "expert"
                else "secondary"
            ),
            width="stretch",
            key="expert_mode_toggle",
            on_click=set_language_mode,
            args=("expert",),
        ):
            pass
        if simple_column.button(
            "Simple Mode",
            type=(
                "primary"
                if st.session_state.language_mode == "simple"
                else "secondary"
            ),
            width="stretch",
            key="simple_mode_toggle",
            on_click=set_language_mode,
            args=("simple",),
        ):
            pass

if IS_BROWSER_RUNTIME:
    st.markdown(
        """
        <style>
        [data-testid="stAppViewContainer"] *:not([data-testid="stIconMaterial"]):not([class*="material-icons"]):not([class*="material-symbols"]) {
            font-family: sans-serif !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
else:
    font_import = (
        '@import url("https://fonts.googleapis.com/css2?family=Playfair+Display:wght@400;500;600;700&display=swap");'
        if st.session_state.language_mode == "simple"
        else '@import url("https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap");'
    )
    font_family = (
        '"Playfair Display", serif'
        if st.session_state.language_mode == "simple"
        else '"Poppins", sans-serif'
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
if IS_BROWSER_RUNTIME:
    st.caption(
        "Voice transcription and field extraction run locally in your browser. "
        "The photo classifier is bundled and runs in your browser when you add a "
        "photo. The knowledge graph is bundled."
    )
service = KnowledgeGraphService()
case_pipeline = CaseAnalysisService(service)

if IS_BROWSER_RUNTIME:
    intake_tab, review_tab, graph_tab = st.tabs(
        ["Case intake", "Case review", "Evidence network"]
    )
    with intake_tab:
        render_photo_panel(case_pipeline)
        if st.session_state.get("case_analysis_result"):
            with st.container(border=True):
                render_case_results()
    with review_tab:
        render_case_review_status()
    with graph_tab:
        render_knowledge_graph(service)
else:
    addons = st.columns(4, gap="small")
    intake_addon, review_addon, discovery_addon, graph_addon = addons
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

if not IS_BROWSER_RUNTIME:
    with st.container(border=True):
        render_case_results()

with st.container(border=True):
    if IS_BROWSER_RUNTIME:
        st.info("Live regional API layers are not part of the static browser demo.")
    else:
        selected_region = st.session_state.get("case_region")
        default_region = (
            selected_region
            if isinstance(selected_region, str)
            and selected_region != "Not specified"
            else None
        )
        render_map_overlay(service, default_region=default_region)
