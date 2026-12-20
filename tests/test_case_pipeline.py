"""Tests for the case-centered evidence retrieval pipeline."""

import io
from unittest.mock import MagicMock

import pytest
from PIL import Image

from generate_graph import generate_local_graph
from utils.case_pipeline import CaseAnalysisService, CaseContext
from utils.graph import KnowledgeGraphService, load_knowledge_graph
from utils.image import (
    CONDITION_NAMES,
    ClassificationResult,
    Suggestion,
    condition_graph_terms,
)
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
    wikimedia_client = MagicMock()
    wikimedia_client.search.return_value = ()
    service = CaseAnalysisService(
        graph_service,
        literature_client=literature,
        epa_client=epa,
        nws_client=nws,
        image_classifier=image_classifier,
        wikimedia_client=wikimedia_client,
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


def test_static_demo_skips_live_sources_and_keeps_bundled_graph_evidence() -> None:
    service, _, literature, epa, nws, _ = _service()
    photo_result = ClassificationResult(
        status=FetchStatus.OK,
        suggestions=(
            Suggestion(
                condition="Dermatitis",
                confidence=0.91,
                evidence_state=EvidenceState.HYPOTHESIS,
                model_version="browser ONNX",
            ),
        ),
        model_version="browser ONNX",
    )

    result = service.analyze(
        CaseContext(symptoms=("Dermatitis",), region="Tennessee"),
        precomputed_photo_result=photo_result,
        include_live_sources=False,
    )

    assert result.graph_matches
    assert result.literature.status is FetchStatus.UNAVAILABLE
    assert "Not queried" in (result.literature.message or "")
    assert all(
        source.status is FetchStatus.UNAVAILABLE for source in result.regional_sources
    )
    assert result.related_images is not None
    assert result.related_images.status is FetchStatus.UNAVAILABLE
    assert "Not queried" in (result.related_images.message or "")
    literature.search.assert_not_called()
    epa.fetch_tri_observations.assert_not_called()
    nws.fetch_observations.assert_not_called()
    service.wikimedia_client.search.assert_not_called()


def test_case_analysis_uses_precomputed_browser_photo_result() -> None:
    service, _, _, _, _, image_classifier = _service()
    precomputed = ClassificationResult(
        status=FetchStatus.OK,
        suggestions=(
            Suggestion(
                condition="Dermatitis",
                confidence=0.91,
                evidence_state=EvidenceState.HYPOTHESIS,
                model_version="browser ONNX",
            ),
        ),
        model_version="browser ONNX",
    )

    result = service.analyze(
        CaseContext(),
        image_bytes=b"already classified in the browser",
        precomputed_photo_result=precomputed,
    )

    assert result.photo_result is precomputed
    image_classifier.assert_not_called()


def test_case_analysis_returns_selected_regions_curated_climate_links() -> None:
    service, graph_service, *_ = _service()
    graph_data = _graph()
    extreme_heat = GraphNodeRecord(
        id=NodeId("extreme_heat"),
        name="Extreme Ambient Heat",
        entity_type=EntityType.ENVIRONMENTAL_FACTOR,
    )
    climate_edge = GraphEdgeRecord(
        id=EdgeId("tennessee-experiences-heat"),
        source_id=NodeId("region_tennessee"),
        target_id=NodeId("extreme_heat"),
        relationship="experiences",
        evidence_state=EvidenceState.LIMITED,
        summary="The selected region has documented summer heat context.",
        source_title="Regional climate summary",
        source_url="https://example.org/climate",
    )
    graph_service.load.return_value = KnowledgeGraphData(
        title=graph_data.title,
        description=graph_data.description,
        generated_at=graph_data.generated_at,
        model=graph_data.model,
        nodes=(*graph_data.nodes, extreme_heat),
        edges=(*graph_data.edges, climate_edge),
    )

    result = service.analyze(CaseContext(symptoms=("Dermatitis",), region="Tennessee"))

    assert len(result.regional_climate_matches) == 1
    climate_match = result.regional_climate_matches[0]
    assert climate_match.source_name == "Tennessee"
    assert climate_match.target_name == "Extreme Ambient Heat"
    assert climate_match.edge.id == EdgeId("tennessee-experiences-heat")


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
    service.wikimedia_client.search.assert_not_called()


def test_manual_condition_test_retrieves_evidence_without_classifying() -> None:
    service, graph_service, literature, _, _, image_classifier = _service()
    from utils.graph import GRAPH_PATH

    graph_service.load.return_value = load_knowledge_graph(GRAPH_PATH)
    condition = CONDITION_NAMES["chickenpox"]

    result = service.analyze(CaseContext(), manual_test_condition=condition)

    assert result.photo_result is not None
    assert result.photo_result.is_manual_test is True
    assert result.photo_result.suggestions[0].condition == condition
    assert result.graph_matches
    assert result.regional_surveillance
    assert result.related_images is not None
    assert result.related_images.status is FetchStatus.EMPTY
    assert "Chickenpox" in literature.search.call_args.args[0]
    service.wikimedia_client.search.assert_called_once_with(("Chickenpox", "Varicella"))
    image_classifier.assert_not_called()


def test_manual_condition_test_rejects_unsupported_condition() -> None:
    service, _, _, _, _, image_classifier = _service()

    with pytest.raises(ValueError, match="Unsupported manual test condition"):
        service.analyze(CaseContext(), manual_test_condition="Unsupported")

    image_classifier.assert_not_called()


def test_combined_photo_label_retrieves_cellulitis_and_impetigo_edges() -> None:
    service, graph_service, literature, _, _, image_classifier = _service()
    cellulitis = GraphNodeRecord(
        NodeId("cellulitis"),
        "Cellulitis",
        EntityType.CONDITION,
        aliases=("Bacterial Dermal Infection",),
    )
    impetigo = GraphNodeRecord(
        NodeId("impetigo"),
        "Impetigo",
        EntityType.CONDITION,
        aliases=("Contagious Impetigo",),
    )
    strep = GraphNodeRecord(
        NodeId("strep"),
        "Streptococcus pyogenes",
        EntityType.ORGANISM,
        aliases=("Group A Streptococcus",),
    )
    staph = GraphNodeRecord(
        NodeId("staph"),
        "Staphylococcus aureus",
        EntityType.ORGANISM,
        aliases=("S. aureus",),
    )
    graph_service.load.return_value = KnowledgeGraphData(
        title="Skin test graph",
        description=None,
        generated_at="",
        model="",
        nodes=(cellulitis, impetigo, strep, staph),
        edges=(
            GraphEdgeRecord(
                EdgeId("strep-cellulitis"),
                NodeId("strep"),
                NodeId("cellulitis"),
                "associated_with",
                EvidenceState.LIMITED,
                summary="A sourced cellulitis claim.",
                source_title="Clinical guideline",
                source_url="https://example.org/cellulitis",
            ),
            GraphEdgeRecord(
                EdgeId("staph-impetigo"),
                NodeId("staph"),
                NodeId("impetigo"),
                "causes",
                EvidenceState.PROPOSED,
                summary="A sourced impetigo claim.",
                source_title="Public health guidance",
                source_url="https://example.org/impetigo",
            ),
        ),
    )
    image_classifier.return_value = ClassificationResult(
        FetchStatus.OK,
        (
            Suggestion(
                "Cellulitis / impetigo (bacterial)",
                0.87,
                EvidenceState.HYPOTHESIS,
                "test",
            ),
        ),
        model_version="test",
    )
    image_bytes = io.BytesIO()
    Image.new("RGB", (8, 8), color="blue").save(image_bytes, format="PNG")

    result = service.analyze(
        CaseContext(symptoms=("one", "two", "three", "four", "five", "six")),
        image_bytes.getvalue(),
    )

    assert {match.target_name for match in result.graph_matches} == {
        "Cellulitis",
        "Impetigo",
    }
    assert {match.edge.evidence_state for match in result.graph_matches} == {
        EvidenceState.LIMITED,
        EvidenceState.PROPOSED,
    }
    literature_query = literature.search.call_args.args[0]
    assert '"Cellulitis"' in literature_query
    assert '"Impetigo"' in literature_query


def test_graph_alias_search_retrieves_direct_edge_and_source_metadata() -> None:
    service, graph_service, _, _, _, _ = _service()
    impetigo = GraphNodeRecord(
        NodeId("impetigo"),
        "Impetigo",
        EntityType.CONDITION,
        aliases=("Contagious Impetigo",),
    )
    organism = GraphNodeRecord(
        NodeId("staph"),
        "Staphylococcus aureus",
        EntityType.ORGANISM,
    )
    source_edge = GraphEdgeRecord(
        EdgeId("impetigo-source"),
        NodeId("staph"),
        NodeId("impetigo"),
        "causes",
        EvidenceState.PROPOSED,
        summary="The statement does not repeat the condition alias.",
        source_title="CDC impetigo guidance",
        source_url="https://www.cdc.gov/group-a-strep/about/impetigo.html",
    )
    graph_service.load.return_value = KnowledgeGraphData(
        "Alias graph",
        None,
        "",
        "",
        (impetigo, organism),
        (source_edge,),
    )

    result = service.analyze(CaseContext(symptoms=("Contagious Impetigo",)))

    assert len(result.graph_matches) == 1
    assert result.graph_matches[0].edge.id == EdgeId("impetigo-source")
    assert result.graph_matches[0].edge.source_url == source_edge.source_url


@pytest.mark.parametrize("condition_label", tuple(CONDITION_NAMES.values()))
def test_each_photo_class_returns_direct_cited_graph_connections(
    condition_label: str,
) -> None:
    service, graph_service, _, _, _, image_classifier = _service()
    from utils.graph import GRAPH_PATH

    graph_service.load.return_value = load_knowledge_graph(GRAPH_PATH)
    image_classifier.return_value = ClassificationResult(
        FetchStatus.OK,
        (
            Suggestion(
                condition_label,
                0.9,
                EvidenceState.HYPOTHESIS,
                "test",
            ),
        ),
        model_version="test",
    )
    image_bytes = io.BytesIO()
    Image.new("RGB", (8, 8), color="blue").save(image_bytes, format="PNG")

    result = service.analyze(CaseContext(), image_bytes.getvalue())

    graph = graph_service.load.return_value
    terms = {term.casefold() for term in condition_graph_terms(condition_label)}
    matched_node_ids = {
        node.id
        for node in graph.nodes
        if terms.intersection(
            {node.name.casefold(), *(alias.casefold() for alias in node.aliases)}
        )
    }
    direct_matches = [
        match
        for match in result.graph_matches
        if match.edge.source_id in matched_node_ids
        or match.edge.target_id in matched_node_ids
    ]

    assert direct_matches
    assert all(
        match.edge.summary
        and (match.edge.source_title or match.edge.source_citation)
        and match.edge.evidence_state in {EvidenceState.PROPOSED, EvidenceState.LIMITED}
        for match in direct_matches
    )


def test_chickenpox_photo_returns_cited_regional_surveillance(
    tmp_path,
) -> None:
    graph_path = tmp_path / "knowledge_graph.json"
    generate_local_graph(graph_path)
    service, graph_service, _, _, _, image_classifier = _service()
    graph_service.load.return_value = load_knowledge_graph(graph_path)
    image_classifier.return_value = ClassificationResult(
        FetchStatus.OK,
        (
            Suggestion(
                "Chickenpox (viral)",
                0.9,
                EvidenceState.HYPOTHESIS,
                "test",
            ),
        ),
        model_version="test",
    )
    image_bytes = io.BytesIO()
    Image.new("RGB", (8, 8), color="blue").save(image_bytes, format="PNG")

    result = service.analyze(CaseContext(), image_bytes.getvalue())

    assert len(result.regional_surveillance) >= 30
    assert {match.source_name for match in result.regional_surveillance} == {
        "Varicella disease"
    }
    assert all(
        match.edge.evidence_state is EvidenceState.LIMITED
        and "cumulative year-to-date" in (match.edge.summary or "")
        and match.edge.source_url
        and match.edge.time_period
        for match in result.regional_surveillance
    )
