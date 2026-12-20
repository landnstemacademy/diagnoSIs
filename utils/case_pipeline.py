"""Case-centered evidence retrieval and optional skin-photo suggestions."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import requests

from utils.api.epa import EPAEnvirofactsClient
from utils.api.europe_pmc import EuropePMCClient
from utils.api.nws import NWSWeatherClient
from utils.api.wikimedia_commons import WikimediaCommonsClient
from utils.geo import get_state_centroid
from utils.graph import KnowledgeGraphService
from utils.image import (
    CONDITION_NAMES,
    ClassificationResult,
    Suggestion,
    classify,
    condition_graph_terms,
    load_image,
)
from utils.models import (
    ClaimFilters,
    EntityType,
    EvidenceState,
    FetchStatus,
    GraphEdgeRecord,
    NodeId,
)
from utils.providers import STATE_ABBRS

logger = logging.getLogger(__name__)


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
    regional_surveillance: tuple[CaseEvidenceMatch, ...] = ()
    regional_climate_matches: tuple[CaseEvidenceMatch, ...] = ()
    related_images: SourceResult | None = None


class CaseAnalysisService:
    """Connects optional case context to existing, inspectable evidence sources."""

    def __init__(
        self,
        graph_service: KnowledgeGraphService,
        literature_client: EuropePMCClient | None = None,
        epa_client: EPAEnvirofactsClient | None = None,
        nws_client: NWSWeatherClient | None = None,
        image_classifier: Callable[[Any], ClassificationResult] = classify,
        wikimedia_client: WikimediaCommonsClient | None = None,
    ) -> None:
        self.graph_service = graph_service
        self.literature_client = literature_client or EuropePMCClient()
        self.epa_client = epa_client or EPAEnvirofactsClient()
        self.nws_client = nws_client or NWSWeatherClient()
        self.image_classifier = image_classifier
        self.wikimedia_client = wikimedia_client or WikimediaCommonsClient()

    def analyze(
        self,
        context: CaseContext,
        image_bytes: bytes | None = None,
        *,
        manual_test_condition: str | None = None,
        precomputed_photo_result: ClassificationResult | None = None,
        include_live_sources: bool = True,
    ) -> CaseAnalysisResult:
        if manual_test_condition is not None:
            if manual_test_condition not in CONDITION_NAMES.values():
                raise ValueError(
                    f"Unsupported manual test condition: {manual_test_condition}"
                )
            photo_result = ClassificationResult(
                status=FetchStatus.OK,
                suggestions=(
                    Suggestion(
                        condition=manual_test_condition,
                        confidence=None,
                        evidence_state=EvidenceState.HYPOTHESIS,
                        model_version="Manual test selection",
                    ),
                ),
                model_version="Manual test selection",
                is_manual_test=True,
            )
        elif precomputed_photo_result is not None:
            photo_result = precomputed_photo_result
        else:
            photo_result = self._classify_photo(image_bytes)
        search_terms = self._search_terms(context, photo_result)
        graph_matches, regional_surveillance, graph_message = self._find_graph_evidence(
            search_terms
        )
        if include_live_sources:
            related_images = self._search_related_images(photo_result)
            literature = self._search_literature(search_terms)
            regional_sources = self._fetch_regional_sources(context.region)
        else:
            unavailable_message = (
                "Not queried in the static GitHub Pages demo; live external "
                "sources are unavailable there."
            )
            related_images = (
                SourceResult(
                    "Wikimedia Commons",
                    FetchStatus.UNAVAILABLE,
                    message=unavailable_message,
                )
                if photo_result
                and photo_result.status is FetchStatus.OK
                and not photo_result.low_confidence
                and any(
                    not suggestion.is_uncertain
                    for suggestion in photo_result.suggestions
                )
                else None
            )
            literature = SourceResult(
                "Europe PMC",
                FetchStatus.UNAVAILABLE,
                message=unavailable_message,
            )
            regional_sources = tuple(
                SourceResult(source, FetchStatus.UNAVAILABLE, message=unavailable_message)
                for source in ("EPA Envirofacts TRI", "National Weather Service")
            )
        regional_climate_matches = self._find_regional_climate_evidence(context.region)
        return CaseAnalysisResult(
            photo_result=photo_result,
            graph_matches=graph_matches,
            literature=literature,
            regional_sources=regional_sources,
            graph_message=graph_message,
            regional_surveillance=regional_surveillance,
            regional_climate_matches=regional_climate_matches,
            related_images=related_images,
        )

    def _search_related_images(
        self, photo_result: ClassificationResult | None
    ) -> SourceResult | None:
        if (
            photo_result is None
            or photo_result.status is not FetchStatus.OK
            or photo_result.low_confidence
        ):
            return None
        suggestion = next(
            (item for item in photo_result.suggestions if not item.is_uncertain),
            None,
        )
        if suggestion is None:
            return None
        search_terms = condition_graph_terms(suggestion.condition)
        try:
            images = self.wikimedia_client.search(search_terms)
        except (requests.RequestException, TypeError, ValueError) as error:
            logger.warning("Wikimedia Commons reference lookup failed: %s", error)
            return SourceResult(
                source="Wikimedia Commons",
                status=FetchStatus.UNAVAILABLE,
                message=f"Reference image lookup failed: {error}",
            )
        return SourceResult(
            source="Wikimedia Commons",
            status=FetchStatus.OK if images else FetchStatus.EMPTY,
            records=images,
            message=None if images else "No reusable images matched this condition.",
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
        context_terms = [
            term.strip()[:100]
            for term in (
                *context.symptoms,
                *context.exposure_history,
            )
            if term.strip()
        ]
        if context.body_site and context.body_site.strip():
            context_terms.append(context.body_site.strip()[:100])
        condition_terms: tuple[str, ...] = ()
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
                condition_terms = condition_graph_terms(suggestion.condition)
        return tuple(dict.fromkeys((*condition_terms, *context_terms)))[:6]

    def _find_graph_evidence(
        self, terms: tuple[str, ...]
    ) -> tuple[
        tuple[CaseEvidenceMatch, ...],
        tuple[CaseEvidenceMatch, ...],
        str | None,
    ]:
        if not terms:
            return (
                (),
                (),
                "Add symptoms, exposure context, body site, or a photo to search evidence.",
            )
        try:
            data = self.graph_service.load()
        except (OSError, ValueError) as error:
            return (), (), f"Knowledge graph unavailable: {error}"

        node_names = {node.id: node.name for node in data.nodes}
        node_types = {node.id: node.entity_type for node in data.nodes}
        matches: dict[str, GraphEdgeRecord] = {}
        matched_node_ids: set[NodeId] = set()
        for term in terms:
            normalized_term = _normalize_entity_label(term)
            matching_node_ids = {
                node.id
                for node in data.nodes
                if normalized_term
                in {
                    _normalize_entity_label(node.name),
                    *(_normalize_entity_label(alias) for alias in node.aliases),
                }
            }
            matched_node_ids.update(matching_node_ids)
            for edge in data.edges:
                if (
                    edge.source_id in matching_node_ids
                    or edge.target_id in matching_node_ids
                ):
                    matches[str(edge.id)] = edge
            for edge in self.graph_service.filter_edges(
                data, ClaimFilters(search=term)
            ):
                matches[str(edge.id)] = edge
        surveillance_node_ids = {
            edge.target_id
            for edge in matches.values()
            if edge.source_id in matched_node_ids
            and edge.relationship == "tracked_by"
            and node_names.get(edge.target_id) == "Varicella disease"
        }
        regional_surveillance = tuple(
            CaseEvidenceMatch(
                source_name=node_names[edge.source_id],
                relationship=edge.relationship_label,
                target_name=node_names[edge.target_id],
                edge=edge,
            )
            for edge in data.edges
            if edge.study_type == "Public health surveillance"
            and (
                (
                    edge.source_id in surveillance_node_ids
                    and node_types.get(edge.target_id) is EntityType.REGION
                )
                or (
                    edge.target_id in surveillance_node_ids
                    and node_types.get(edge.source_id) is EntityType.REGION
                )
            )
        )
        result = tuple(
            CaseEvidenceMatch(
                source_name=node_names[edge.source_id],
                relationship=edge.relationship_label,
                target_name=node_names[edge.target_id],
                edge=edge,
            )
            for edge in matches.values()
        )
        return result[:20], regional_surveillance, None

    def _find_regional_climate_evidence(
        self, region: str | None
    ) -> tuple[CaseEvidenceMatch, ...]:
        if not region or not region.strip():
            return ()
        try:
            data = self.graph_service.load()
        except (OSError, ValueError) as error:
            logger.warning("Regional climate graph lookup failed: %s", error)
            return ()

        normalized_region = _normalize_entity_label(region)
        region_ids = {
            node.id
            for node in data.nodes
            if node.entity_type is EntityType.REGION
            and normalized_region
            in {
                _normalize_entity_label(node.name),
                *(_normalize_entity_label(alias) for alias in node.aliases),
            }
        }
        climate_factor_ids = {
            node.id
            for node in data.nodes
            if node.entity_type is EntityType.ENVIRONMENTAL_FACTOR
        }
        node_names = {node.id: node.name for node in data.nodes}
        return tuple(
            CaseEvidenceMatch(
                source_name=node_names[edge.source_id],
                relationship=edge.relationship_label,
                target_name=node_names[edge.target_id],
                edge=edge,
            )
            for edge in data.edges
            if (edge.source_id in region_ids and edge.target_id in climate_factor_ids)
            or (edge.target_id in region_ids and edge.source_id in climate_factor_ids)
        )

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
        except (OSError, TypeError, ValueError, requests.RequestException) as error:
            return SourceResult(
                "Europe PMC",
                FetchStatus.UNAVAILABLE,
                message=f"Publication search failed: {error}",
            )
        if not records:
            return SourceResult(
                "Europe PMC",
                FetchStatus.EMPTY,
                message="No publications matched this Europe PMC query.",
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


def _normalize_entity_label(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.casefold()).strip()
