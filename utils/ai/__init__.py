"""AI integrations for optional hosted and local inference features."""

from importlib import import_module

_EXPORTS = {
    "DEFAULT_GEMINI_MODEL": "utils.ai.config",
    "SUPPORTED_GEMINI_MODELS": "utils.ai.config",
    "get_gemini_api_key": "utils.ai.config",
    "validate_gemini_key": "utils.ai.config",
    "CrossSourcePattern": "utils.ai.pattern_engine",
    "GeminiPatternEngine": "utils.ai.pattern_engine",
    "HypothesisCard": "utils.ai.pattern_engine",
    "PatternDiscoveryContext": "utils.ai.pattern_engine",
    "PatternDiscoveryResult": "utils.ai.pattern_engine",
    "ProposedGraphEntity": "utils.ai.pattern_engine",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name), name)
    globals()[name] = value
    return value
