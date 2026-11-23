"""Starts the dashboard web app."""

import streamlit as st

from components.graph_view import render_knowledge_graph
from components.photo_panel import render_photo_panel
from utils.graph import KnowledgeGraphService

st.set_page_config(page_title="Regional Diagnosis and Discovery", layout="wide")
st.title("Regional Diagnosis and Discovery Dashboard")
st.caption(
    "Research prototype. Not for clinical use. "
    "Every connection links to a supporting passage."
)
render_photo_panel()
st.divider()
render_knowledge_graph(KnowledgeGraphService())
