"""Unit tests for AI configuration and Gemini pattern engine."""

from unittest.mock import MagicMock, patch

import pytest
from google import genai

from utils.ai.config import validate_gemini_key
from utils.ai.pattern_engine import (
    GeminiPatternEngine,
    PatternDiscoveryContext,
    PatternDiscoveryResult,
)


def test_validate_gemini_key_empty() -> None:
    valid, msg = validate_gemini_key("")
    assert not valid
    assert "empty" in msg.lower()


def test_validate_gemini_key_success() -> None:
    with patch.object(genai, "Client") as mock_client_cls:
        mock_client = MagicMock()
        mock_client.models.get.return_value = MagicMock()
        mock_client_cls.return_value = mock_client

        valid, msg = validate_gemini_key("test-key-123", model="gemini-3.1-flash-lite")
        assert valid
        assert "Verified" in msg
        mock_client.models.get.assert_called_once_with(model="gemini-3.1-flash-lite")


def test_validate_gemini_key_failure() -> None:
    with patch.object(genai, "Client") as mock_client_cls:
        mock_client = MagicMock()
        mock_client.models.get.side_effect = RuntimeError("API key invalid")
        mock_client_cls.return_value = mock_client

        valid, msg = validate_gemini_key("bad-key")
        assert not valid
        assert "Validation failed" in msg


def test_discover_patterns_success() -> None:
    mock_payload = {
        "synthesis_overview": "Evidence points to synergistic impacts of sulfur dioxide and high humidity.",
        "patterns": [
            {
                "title": "SO2 and Impetigo Aggravation",
                "summary": "Elevated SO2 degrades stratum corneum integrity, enabling bacterial colonization.",
                "signals": {
                    "news": "Spill reported in regional valley",
                    "environmental": "SO2 levels exceeded 45 ppb",
                    "literature": "Kim et al. demonstrated tight junction loss",
                    "knowledge_graph": "SO2 linked to barrier disruption",
                },
                "plausibility": "high",
            }
        ],
        "hypotheses": [
            {
                "claim": "SO2 exposure increases S. aureus adherence by 40%.",
                "evidence_state": "hypothesis",
                "confidence": 0.82,
                "rationale": "Acid mantle disruption exposes fibronectin receptors.",
                "proposed_test": "In vitro explant assay measuring CFU adherence.",
            }
        ],
        "proposed_graph_entities": [
            {
                "source_name": "Sulfur Dioxide",
                "source_type": "pollutant",
                "relationship": "correlates_with",
                "target_name": "Impetigo",
                "target_type": "condition",
                "summary": "Correlative epidemiological link in humid valleys.",
                "citation": "Regional Public Health Bulletin 2024",
                "evidence_state": "proposed",
            }
        ],
    }

    with patch("utils.ai.pattern_engine.genai.Client") as mock_client_cls:
        mock_client = MagicMock()
        mock_resp = MagicMock()
        import json
        mock_resp.text = json.dumps(mock_payload)
        mock_client.models.generate_content.return_value = mock_resp
        mock_client_cls.return_value = mock_client

        engine = GeminiPatternEngine(api_key="valid-test-key")
        ctx = PatternDiscoveryContext(region="Tennessee")
        result = engine.discover_patterns(ctx)

        assert isinstance(result, PatternDiscoveryResult)
        assert len(result.patterns) == 1
        assert result.patterns[0].title == "SO2 and Impetigo Aggravation"
        assert result.patterns[0].plausibility == "high"
        assert len(result.hypotheses) == 1
        assert result.hypotheses[0].confidence == 0.82
        assert len(result.proposed_graph_entities) == 1
        assert result.proposed_graph_entities[0].source_name == "Sulfur Dioxide"


def test_discover_patterns_invalid_json() -> None:
    with patch("utils.ai.pattern_engine.genai.Client") as mock_client_cls:
        mock_client = MagicMock()
        mock_resp = MagicMock()
        mock_resp.text = "NOT JSON TEXT"
        mock_client.models.generate_content.return_value = mock_resp
        mock_client_cls.return_value = mock_client

        engine = GeminiPatternEngine(api_key="valid-test-key")
        ctx = PatternDiscoveryContext(region="Tennessee")
        with pytest.raises(RuntimeError, match="valid JSON"):
            engine.discover_patterns(ctx)


def test_chat_with_evidence() -> None:
    with patch("utils.ai.pattern_engine.genai.Client") as mock_client_cls:
        mock_client = MagicMock()
        mock_resp = MagicMock()
        mock_resp.text = "The evidence indicates significant barrier breakdown under elevated SO2."
        mock_client.models.generate_content.return_value = mock_resp
        mock_client_cls.return_value = mock_client

        engine = GeminiPatternEngine(api_key="valid-test-key")
        ctx = PatternDiscoveryContext(region="Tennessee")
        reply = engine.chat_with_evidence("What is the effect of SO2?", [], ctx)
        assert "barrier breakdown" in reply
