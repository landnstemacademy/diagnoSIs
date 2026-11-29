"""Case-centered evidence retrieval and optional skin-photo suggestions."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import requests

from utils.api.epa import EPAEnvirofactsClient
from utils.api.europe_pmc import EuropePMCClient
from utils.api.nws import NWSWeatherClient
from utils.geo import get_state_centroid
from utils.graph import KnowledgeGraphService
from utils.image import ClassificationResult, classify, load_image
from utils.models import (
    ClaimFilters,
    FetchStatus,
    GraphEdgeRecord,
)
from utils.providers import STATE_ABBRS


@dataclass(frozen=True, slots=True)
class CaseContext:
    """Optional case details used to retrieve evidence, never a diagnosis."""

    body_site: str | None = None
    region: str | None = None
    location_role: str | None = None
    symptoms: tuple[str, ...] = ()
    onset_date: str | None = None
    onset_duration: str | None = None
    exposure_history: tuple[str, ...] = ()
    clinician_findings: str | None = None


@dataclass(frozen=True, slots=True)
class CaseEvidenceMatch:
    source_name: str
    relationship: str
    target_name: str
    edge: GraphEdgeRecord


@dataclass(frozen=True, slots=True)
class SourceResult:
    source: str
    status: FetchStatus
    records: tuple[Any, ...] = ()
    message: str | None = None


@dataclass(frozen=True, slots=True)
class CaseAnalysisResult:
    """Evidence returned by one explicit case-analysis request."""

    photo_result: ClassificationResult | None
    graph_matches: tuple[CaseEvidenceMatch, ...]
    literature: SourceResult
    regional_sources: tuple[SourceResult, ...]
    graph_message: str | None = None


class CaseAnalysisService:
    """Connects optional case context to existing, inspectable evidence sources."""

    def __init__(
        self,
        graph_service: KnowledgeGraphService,
        literature_client: EuropePMCClient | None = None,
        epa_client: EPAEnvirofactsClient | None = None,
        nws_client: NWSWeatherClient | None = None,
        image_classifier: Callable[[Any], ClassificationResult] = classify,
    ) -> None:
        self.graph_service = graph_service
        self.literature_client = literature_client or EuropePMCClient()
        self.epa_client = epa_client or EPAEnvirofactsClient()
        self.nws_client = nws_client or NWSWeatherClient()
        self.image_classifier = image_classifier

    def analyze(
        self, context: CaseContext, image_bytes: bytes | None = None
    ) -> CaseAnalysisResult:
        photo_result = self._classify_photo(image_bytes)
        search_terms = self._search_terms(context, photo_result)
        graph_matches, graph_message = self._find_graph_evidence(search_terms)
        literature = self._search_literature(search_terms)
        regional_sources = self._fetch_regional_sources(context.region)
        return CaseAnalysisResult(
            photo_result=photo_result,
            graph_matches=graph_matches,
            literature=literature,
            regional_sources=regional_sources,
            graph_message=graph_message,
        )

    def _classify_photo(self, image_bytes: bytes | None) -> ClassificationResult | None:
        if image_bytes is None:
            return None
        try:
            return self.image_classifier(load_image(image_bytes))
        except (OSError, ValueError) as error:
            return ClassificationResult(
                FetchStatus.UNAVAILABLE,
                message=f"Photo could not be read: {error}",
            )

    @staticmethod
    def _search_terms(
        context: CaseContext, photo_result: ClassificationResult | None
    ) -> tuple[str, ...]:
        terms = [
            term.strip()[:100]
            for term in (
                *context.symptoms,
                *context.exposure_history,
            )
            if term.strip()
        ]
        if context.body_site and context.body_site.strip():
            terms.append(context.body_site.strip()[:100])
        if (
            photo_result
            and photo_result.status is FetchStatus.OK
            and not photo_result.low_confidence
        ):
            suggestion = next(
                (
                    suggestion
                    for suggestion in photo_result.suggestions
                    if not suggestion.is_uncertain
                ),
                None,
            )
            if suggestion:
                terms.append(suggestion.condition)
        return tuple(dict.fromkeys(terms))[:6]

    def _find_graph_evidence(
        self, terms: tuple[str, ...]
    ) -> tuple[tuple[CaseEvidenceMatch, ...], str | None]:
        if not terms:
            return (
                (),
                "Add symptoms, exposure context, body site, or a photo to search evidence.",
            )
        try:
            data = self.graph_service.load()
        except (OSError, ValueError) as error:
            return (), f"Knowledge graph unavailable: {error}"

        node_names = {node.id: node.name for node in data.nodes}
        matches: dict[str, GraphEdgeRecord] = {}
        for term in terms:
            for edge in self.graph_service.filter_edges(
                data, ClaimFilters(search=term)
            ):
                matches[str(edge.id)] = edge
        result = tuple(
            CaseEvidenceMatch(
                source_name=node_names[edge.source_id],
                relationship=edge.relationship_label,
                target_name=node_names[edge.target_id],
                edge=edge,
            )
            for edge in matches.values()
        )
        return result[:20], None

    def _search_literature(self, terms: tuple[str, ...]) -> SourceResult:
        if not terms:
            return SourceResult(
                "Europe PMC",
                FetchStatus.UNAVAILABLE,
                message="Add relevant context or a supported photo suggestion to search publications.",
            )

        query_terms = (term.replace('"', "").strip() for term in terms[:3])
        query = " OR ".join(f'"{term}"' for term in query_terms if term)
        try:
            records = self.literature_client.search(query, page_size=8)
        except (OSError, ValueError, requests.RequestException) as error:
            return SourceResult(
                "Europe PMC",
                FetchStatus.UNAVAILABLE,
                message=f"Publication search failed: {error}",
            )
        if not records:
            return SourceResult(
                "Europe PMC",
                FetchStatus.EMPTY,
                message=(
                    "No publications were returned. The source client does not "
                    "distinguish an empty result from an upstream service failure."
                ),
            )
        return SourceResult("Europe PMC", FetchStatus.OK, tuple(records))

    def _fetch_regional_sources(self, region: str | None) -> tuple[SourceResult, ...]:
        region_name = (region or "").strip()
        if not region_name:
            message = "Choose a broad state/region to query this source."
            return (
                SourceResult(
                    "EPA Envirofacts TRI", FetchStatus.UNAVAILABLE, message=message
                ),
                SourceResult(
                    "National Weather Service", FetchStatus.UNAVAILABLE, message=message
                ),
            )

        state_code = STATE_ABBRS.get(region_name.casefold())
        if state_code is None:
            message = (
                "This source requires a supported U.S. state; no region was assumed."
            )
            return (
                SourceResult(
                    "EPA Envirofacts TRI", FetchStatus.UNAVAILABLE, message=message
                ),
                SourceResult(
                    "National Weather Service", FetchStatus.UNAVAILABLE, message=message
                ),
            )

        results: list[SourceResult] = []
        try:
            facilities = self.epa_client.fetch_tri_observations(state_code, limit=20)
        except (OSError, ValueError, requests.RequestException) as error:
            results.append(
                SourceResult(
                    "EPA Envirofacts TRI",
                    FetchStatus.UNAVAILABLE,
                    message=f"Regional lookup failed: {error}",
                )
            )
        else:
            results.append(
                SourceResult(
                    "EPA Envirofacts TRI",
                    FetchStatus.OK if facilities else FetchStatus.EMPTY,
                    tuple(facilities),
                    None
                    if facilities
                    else "No records returned; this may reflect no coverage or an upstream issue.",
                )
            )

        centroid = get_state_centroid(region_name)
        if centroid is None:
            results.append(
                SourceResult(
                    "National Weather Service",
                    FetchStatus.UNAVAILABLE,
                    message="No supported regional centroid is available.",
                )
            )
        else:
            try:
                weather = self.nws_client.fetch_observations(
                    *centroid, region_name=region_name
                )
            except (OSError, ValueError, requests.RequestException) as error:
                results.append(
                    SourceResult(
                        "National Weather Service",
                        FetchStatus.UNAVAILABLE,
                        message=f"Regional lookup failed: {error}",
                    )
                )
            else:
                results.append(
                    SourceResult(
                        "National Weather Service",
                        FetchStatus.OK if weather else FetchStatus.EMPTY,
                        tuple(weather),
                        None
                        if weather
                        else "No records returned; this may reflect no coverage or an upstream issue.",
                    )
                )
        return tuple(results)
