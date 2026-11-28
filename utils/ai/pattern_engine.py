"""Multi-source pattern discovery and hypothesis synthesis using Gemini."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any

from google import genai
from google.genai import types

from utils.ai.config import DEFAULT_GEMINI_MODEL
from utils.api.duckduckgo import NewsArticle

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class CrossSourcePattern:
    title: str
    summary: str
    signals: dict[str, str]
    plausibility: str


@dataclass(frozen=True, slots=True)
class HypothesisCard:
    claim: str
    evidence_state: str
    confidence: float
    rationale: str
    proposed_test: str


@dataclass(frozen=True, slots=True)
class ProposedGraphEntity:
    source_name: str
    source_type: str
    relationship: str
    target_name: str
    target_type: str
    summary: str
    citation: str | None = None
    evidence_state: str = "proposed"


@dataclass(frozen=True, slots=True)
class PatternDiscoveryContext:
    region: str
    condition: str | None = None
    pollutant: str | None = None
    research_question: str | None = None
    news_articles: tuple[NewsArticle, ...] = ()
    environmental_observations: tuple[Any, ...] = ()
    weather_observations: tuple[Any, ...] = ()
    literature_papers: tuple[dict[str, Any], ...] = ()
    graph_context_nodes: tuple[dict[str, Any], ...] = ()
    graph_context_edges: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True, slots=True)
class PatternDiscoveryResult:
    synthesis_overview: str
    patterns: tuple[CrossSourcePattern, ...]
    hypotheses: tuple[HypothesisCard, ...]
    proposed_graph_entities: tuple[ProposedGraphEntity, ...]


PATTERN_SYSTEM_INSTRUCTION = """
You are a senior epidemiological and environmental health intelligence agent.
Your task is to analyze four heterogeneous data streams:
1. Real-time news & field alerts (DuckDuckGo News)
2. Live environmental & weather observations (EPA TRI emissions, NWS weather, CDC surveillance)
3. Peer-reviewed scientific literature (Europe PMC studies)
4. Baseline Knowledge Graph relationships

You must identify latent patterns, evaluate cross-source correlations, formulate testable scientific hypotheses, and suggest candidate entities/edges to expand the knowledge graph.

Return valid JSON conforming to this schema:
{
  "synthesis_overview": "Comprehensive 2-3 paragraph synthesis explaining cross-stream findings.",
  "patterns": [
    {
      "title": "Short descriptive title",
      "summary": "Detailed explanation of the correlation or interaction.",
      "signals": {
        "news": "Key news observation or null",
        "environmental": "Key EPA/weather metric or null",
        "literature": "Key scientific study insight or null",
        "knowledge_graph": "Related baseline knowledge graph relation or null"
      },
      "plausibility": "high | moderate | speculative"
    }
  ],
  "hypotheses": [
    {
      "claim": "Specific testable scientific claim.",
      "evidence_state": "reviewed_support | limited | conflicting | hypothesis | proposed",
      "confidence": 0.85,
      "rationale": "Mechanistic or epidemiological reasoning.",
      "proposed_test": "Proposed field, in-vitro, or retrospective cohort study protocol."
    }
  ],
  "proposed_graph_entities": [
    {
      "source_name": "Entity Name A",
      "source_type": "condition | pollutant | chemical | organism | mechanism | environmental_factor | exposure_source | region | symptom",
      "relationship": "snake_case_predicate (e.g. triggers, downregulates, exacerbates, colonizes)",
      "target_name": "Entity Name B",
      "target_type": "condition | pollutant | chemical | organism | mechanism | environmental_factor | exposure_source | region | symptom",
      "summary": "One sentence explaining relationship.",
      "citation": "Source or DOI citation if known",
      "evidence_state": "hypothesis | proposed | limited"
    }
  ]
}
"""


def _format_context_prompt(context: PatternDiscoveryContext) -> str:
    sections = [
        f"TARGET REGION: {context.region}",
        f"CONDITION FOCUS: {context.condition or 'All relevant visible skin conditions'}",
        f"POLLUTANT / EXPOSURE FOCUS: {context.pollutant or 'All relevant environmental exposures'}",
    ]
    if context.research_question:
        sections.append(f"RESEARCH QUESTION / USER QUERY: {context.research_question}")

    news_text = []
    for art in context.news_articles[:8]:
        news_text.append(f"- [{art.source}] {art.title} ({art.date}): {art.snippet} (URL: {art.url})")
    sections.append("LIVE NEWS & FIELD REPORTS (DuckDuckGo):\n" + ("\n".join(news_text) if news_text else "No recent news retrieved."))

    env_text = []
    for obs in context.environmental_observations[:10]:
        fac = getattr(obs, "station_or_facility_id", "")
        area = getattr(obs, "reporting_area", "")
        env_text.append(f"- EPA Facility: {fac} in {area}")
    for w in context.weather_observations[:5]:
        env_text.append(f"- NWS Observation: {w}")
    sections.append("ENVIRONMENTAL & WEATHER METRICS (EPA / NWS):\n" + ("\n".join(env_text) if env_text else "No environmental observations retrieved."))

    lit_text = []
    for paper in context.literature_papers[:8]:
        title = paper.get("title", "Untitled")
        journal = paper.get("journalTitle", "")
        year = paper.get("pubYear", "")
        pmid = paper.get("pmid", "")
        lit_text.append(f"- {title} ({journal}, {year}) [PMID: {pmid}]")
    sections.append("SCIENTIFIC LITERATURE (Europe PMC):\n" + ("\n".join(lit_text) if lit_text else "No literature retrieved."))

    kg_nodes = [f"{n.get('name')} ({n.get('entity_type')})" for n in context.graph_context_nodes[:15]]
    kg_edges = [f"{e.get('source_id')} -> {e.get('relationship')} -> {e.get('target_id')}" for e in context.graph_context_edges[:15]]
    sections.append(
        "KNOWLEDGE GRAPH CONTEXT:\n"
        f"Active Nodes: {', '.join(kg_nodes) if kg_nodes else 'None'}\n"
        f"Active Edges: {', '.join(kg_edges) if kg_edges else 'None'}"
    )

    return "\n\n".join(sections)


class GeminiPatternEngine:
    def __init__(self, api_key: str, model: str = DEFAULT_GEMINI_MODEL) -> None:
        self.api_key = api_key
        self.model = model
        self.client = genai.Client(api_key=api_key)

    def discover_patterns(self, context: PatternDiscoveryContext) -> PatternDiscoveryResult:
        prompt_content = _format_context_prompt(context)
        try:
            # Temperature 0.2 keeps structured relationship extraction grounded without confabulated citations.
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt_content,
                config=types.GenerateContentConfig(
                    system_instruction=PATTERN_SYSTEM_INSTRUCTION,
                    response_mime_type="application/json",
                    temperature=0.2,
                ),
            )
        except Exception as exc:
            logger.error("Gemini pattern discovery call failed: %s", exc)
            raise RuntimeError(f"Gemini pattern discovery request failed: {exc}") from exc

        if not response.text:
            raise RuntimeError("Gemini returned an empty response.")

        try:
            data = json.loads(response.text)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Gemini did not return valid JSON: {exc}") from exc

        patterns = []
        for p in data.get("patterns", []):
            patterns.append(
                CrossSourcePattern(
                    title=str(p.get("title") or "Unnamed Pattern"),
                    summary=str(p.get("summary") or ""),
                    signals=p.get("signals") if isinstance(p.get("signals"), dict) else {},
                    plausibility=str(p.get("plausibility") or "moderate"),
                )
            )

        hypotheses = []
        for h in data.get("hypotheses", []):
            try:
                confidence = float(h.get("confidence", 0.5))
            except (ValueError, TypeError):
                confidence = 0.5
            hypotheses.append(
                HypothesisCard(
                    claim=str(h.get("claim") or ""),
                    evidence_state=str(h.get("evidence_state") or "hypothesis"),
                    confidence=confidence,
                    rationale=str(h.get("rationale") or ""),
                    proposed_test=str(h.get("proposed_test") or ""),
                )
            )

        proposed_entities = []
        for e in data.get("proposed_graph_entities", []):
            proposed_entities.append(
                ProposedGraphEntity(
                    source_name=str(e.get("source_name") or ""),
                    source_type=str(e.get("source_type") or "condition"),
                    relationship=str(e.get("relationship") or "associated_with"),
                    target_name=str(e.get("target_name") or ""),
                    target_type=str(e.get("target_type") or "pollutant"),
                    summary=str(e.get("summary") or ""),
                    citation=e.get("citation"),
                    evidence_state=str(e.get("evidence_state") or "proposed"),
                )
            )

        return PatternDiscoveryResult(
            synthesis_overview=str(data.get("synthesis_overview") or "No overview provided."),
            patterns=tuple(patterns),
            hypotheses=tuple(hypotheses),
            proposed_graph_entities=tuple(proposed_entities),
        )

    def chat_with_evidence(
        self,
        query: str,
        history: list[dict[str, str]],
        context: PatternDiscoveryContext,
    ) -> str:
        evidence_summary = _format_context_prompt(context)
        system_prompt = (
            "You are a clinical epidemiology research co-pilot. Ground your responses "
            "directly in the provided multi-stream evidence (news, environmental metrics, "
            "peer-reviewed literature, and knowledge graph). If evidence is lacking or inconclusive, "
            "explicitly state that.\n\nEVIDENCE DOSSIER:\n" + evidence_summary
        )

        chat_contents: list[types.Content] = []
        for msg in history[-6:]:
            role = "user" if msg.get("role") == "user" else "model"
            chat_contents.append(
                types.Content(
                    role=role,
                    parts=[types.Part.from_text(text=msg.get("content", ""))],
                )
            )
        chat_contents.append(
            types.Content(
                role="user",
                parts=[types.Part.from_text(text=query)],
            )
        )

        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=chat_contents,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=0.3,
                ),
            )
            return response.text or "No response generated."
        except Exception as exc:  # noqa: BLE001
            return f"Chat generation error: {exc}"
