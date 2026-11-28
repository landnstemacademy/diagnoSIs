"""Reusable pieces of the dashboard interface."""

from components.ai_discovery import render_ai_discovery
from components.api_explorer import render_api_explorer
from components.graph_view import render_knowledge_graph
from components.map_view import render_map_overlay
from components.photo_panel import render_photo_panel

__all__ = [
    "render_ai_discovery",
    "render_api_explorer",
    "render_knowledge_graph",
    "render_map_overlay",
    "render_photo_panel",
]
