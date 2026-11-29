"""Tests for the case-centered evidence retrieval pipeline."""

import io
from unittest.mock import MagicMock

from PIL import Image

from utils.case_pipeline import CaseAnalysisService, CaseContext
from utils.graph import KnowledgeGraphService
from utils.image import ClassificationResult, Suggestion
from utils.models import (
    EdgeId,
    EntityType,
    EnvironmentalObservation,
    EvidenceState,
    FetchStatus,
    GraphEdgeRecord,
    GraphNodeRecord,
    KnowledgeGraphData,
    NodeId,
)


def _graph() -> KnowledgeGraphData:
    nodes = (
        GraphNodeRecord(
            id=NodeId("condition_dermatitis"),
            name="Dermatitis",
            entity_type=EntityType.CONDITION,
        ),
        GraphNodeRecord(
            id=NodeId("exposure_floodwater"),
            name="Floodwater",
            entity_type=EntityType.EXPOSURE_SOURCE,
        ),
        GraphNodeRecord(
            id=NodeId("region_tennessee"),
            name="Tennessee",
            entity_type=EntityType.REGION,
        ),
    )
    edge = GraphEdgeRecord(
        id=EdgeId("floodwater_dermatitis"),
        source_id=NodeId("exposure_floodwater"),
        target_id=NodeId("condition_dermatitis"),
        relationship="associated_with",
        evidence_state=EvidenceState.LIMITED,
        summary="A source-backed evidence summary.",
        source_title="Regional study",
        source_url="https://example.org/study",
        supporting_text="Supporting passage.",
    )
    return KnowledgeGraphData(
        title="Test graph",
        description=None,
        generated_at="",
        model="",
        nodes=nodes,
        edges=(edge,),
    )


def _service():
    graph_service = MagicMock(spec=KnowledgeGraphService)
    graph_service.load.return_value = _graph()
    graph_service.filter_edges.side_effect = KnowledgeGraphService.filter_edges
    literature = MagicMock()
    literature.search.return_value = [{"title": "Related study", "pmid": "123"}]
    epa = MagicMock()
    epa.fetch_tri_observations.return_value = [
        EnvironmentalObservation(
            id="tri_1",
            source="EPA Envirofacts TRI",
            reporting_area="Tennessee",
            unit="reported facility release",
        )
    ]
    nws = MagicMock()
    nws.fetch_observations.return_value = []
    image_classifier = MagicMock()
    service = CaseAnalysisService(
        graph_service,
        literature_client=literature,
        epa_client=epa,
        nws_client=nws,
        image_classifier=image_classifier,
    )
    return service, graph_service, literature, epa, nws, image_classifier


def test_context_only_analysis_matches_graph_and_searches_publications() -> None:
    service, _, literature, epa, nws, image_classifier = _service()

    result = service.analyze(
        CaseContext(
            symptoms=("Dermatitis",),
            region="Tennessee",
            clinician_findings="private note that must stay local",
        )
    )

    assert result.photo_result is None
    assert result.graph_matches[0].source_name == "Floodwater"
    assert result.graph_matches[0].target_name == "Dermatitis"
    assert result.literature.status is FetchStatus.OK
    query = literature.search.call_args.args[0]
    assert "Dermatitis" in query
    assert "private note" not in query
    epa.fetch_tri_observations.assert_called_once_with("TN", limit=20)
    nws.fetch_observations.assert_called_once()
    image_classifier.assert_not_called()


def test_regional_sources_do_not_assume_a_state() -> None:
    service, _, _, epa, nws, _ = _service()

    result = service.analyze(CaseContext(symptoms=("Dermatitis",)))

    assert all(
        source.status is FetchStatus.UNAVAILABLE for source in result.regional_sources
    )
    epa.fetch_tri_observations.assert_not_called()
    nws.fetch_observations.assert_not_called()


def test_image_is_optional_and_invalid_photo_is_reported() -> None:
    service, _, _, _, _, image_classifier = _service()

    result = service.analyze(CaseContext(), image_bytes=b"not an image")

    assert result.photo_result is not None
    assert result.photo_result.status is FetchStatus.UNAVAILABLE
    assert "could not be read" in (result.photo_result.message or "")
    assert result.literature.status is FetchStatus.UNAVAILABLE
    image_classifier.assert_not_called()


def test_low_confidence_photo_is_not_used_to_retrieve_case_evidence() -> None:
    service, _, literature, _, _, image_classifier = _service()
    image_classifier.return_value = ClassificationResult(
        status=FetchStatus.OK,
        suggestions=(
            Suggestion(
                condition="Dermatitis",
                confidence=0.4,
                evidence_state=EvidenceState.HYPOTHESIS,
                model_version="test",
            ),
        ),
        model_version="test",
        low_confidence=True,
    )
    image_bytes = io.BytesIO()
    Image.new("RGB", (8, 8), color="blue").save(image_bytes, format="PNG")

    result = service.analyze(CaseContext(), image_bytes.getvalue())

    assert result.photo_result is not None
    assert result.photo_result.low_confidence is True
    assert not result.graph_matches
    assert result.literature.status is FetchStatus.UNAVAILABLE
    literature.search.assert_not_called()
