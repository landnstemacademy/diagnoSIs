"""Embeds the interactive graph and returns clicked node or edge events."""

from collections.abc import Mapping
from pathlib import Path

import streamlit.components.v1 as components

_COMPONENT = components.declare_component(
    "knowledge_graph_component",
    path=str(Path(__file__).with_name("graph_component")),
)


def graph_component(
    html: str,
    height: int = 660,
    key: str | None = None,
) -> Mapping[str, object] | None:
    value = _COMPONENT(
        html=html,
        height=height,
        default=None,
        key=key,
    )
    if isinstance(value, dict):
        return value
    return None
