"""AI integration layer powering cross-source pattern discovery and research synthesis."""

from utils.ai.config import (
    DEFAULT_GEMINI_MODEL,
    SUPPORTED_GEMINI_MODELS,
    get_gemini_api_key,
    validate_gemini_key,
)
from utils.ai.pattern_engine import (
    CrossSourcePattern,
    GeminiPatternEngine,
    HypothesisCard,
    PatternDiscoveryContext,
    PatternDiscoveryResult,
    ProposedGraphEntity,
)

__all__ = [
    "DEFAULT_GEMINI_MODEL",
    "SUPPORTED_GEMINI_MODELS",
    "CrossSourcePattern",
    "GeminiPatternEngine",
    "HypothesisCard",
    "PatternDiscoveryContext",
    "PatternDiscoveryResult",
    "ProposedGraphEntity",
    "get_gemini_api_key",
    "validate_gemini_key",
]
