"""Reusable pieces of the dashboard interface."""

from importlib import import_module

_EXPORTS = {
    "render_ai_discovery": "components.ai_discovery",
    "render_api_explorer": "components.api_explorer",
    "render_knowledge_graph": "components.graph_view",
    "render_map_overlay": "components.map_view",
    "render_photo_panel": "components.photo_panel",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name), name)
    globals()[name] = value
    return value
