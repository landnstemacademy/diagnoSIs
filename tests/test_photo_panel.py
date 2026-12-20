import io
from pathlib import Path

from PIL import Image
from streamlit.testing.v1 import AppTest

from components.photo_panel import (
    RegionalContextItem,
    _build_case_network,
    _infer_regional_climate_similarities,
    _regional_context_items,
)
from utils.api.wikimedia_commons import CommonsImage
from utils.case_pipeline import (
    CaseAnalysisResult,
    CaseAnalysisService,
    CaseContext,
    CaseEvidenceMatch,
    SourceResult,
)
from utils.image import ClassificationResult, Suggestion
from utils.models import (
    EdgeId,
    EnvironmentalObservation,
    EvidenceState,
    FetchStatus,
    GraphEdgeRecord,
    NodeId,
)


def _sample_case_match() -> CaseEvidenceMatch:
    return CaseEvidenceMatch(
        source_name="Chickenpox",
        relationship="tracked by",
        target_name="Varicella disease",
        edge=GraphEdgeRecord(
            id=EdgeId("chickenpox-tracked-by"),
            source_id=NodeId("chickenpox"),
            target_id=NodeId("varicella-disease"),
            relationship="tracked_by",
            evidence_state=EvidenceState.LIMITED,
            summary="CDC surveillance reports varicella cases.",
            source_title="CDC NNDSS",
        ),
    )


def test_case_evidence_network_shows_relationship_and_click_behavior() -> None:
    match = _sample_case_match()

    html = _build_case_network((match,))

    assert "Chickenpox" in html
    assert "Varicella disease" in html
    assert "tracked by" in html
    assert "graph:edge-click" in html


def test_case_network_themes_region_environment_and_external_image_nodes() -> None:
    region_match = CaseEvidenceMatch(
        source_name="Varicella disease",
        relationship="reported in",
        target_name="Tennessee",
        edge=GraphEdgeRecord(
            id=EdgeId("varicella-tennessee"),
            source_id=NodeId("varicella-disease"),
            target_id=NodeId("region_tennessee"),
            relationship="reported_in",
            evidence_state=EvidenceState.LIMITED,
            summary="A provisional reported count.",
        ),
    )
    image = CommonsImage(
        page_id=42,
        title="Chickenpox reference image",
        thumbnail_url="https://upload.wikimedia.org/reference.jpg",
        page_url="https://commons.wikimedia.org/wiki/File:Reference",
        creator="A. Photographer",
        license_name="CC BY 4.0",
        license_url="https://creativecommons.org/licenses/by/4.0/",
    )

    html = _build_case_network(
        (region_match,),
        regional_contexts=(
            RegionalContextItem(
                node_id="regional-context:epa:0",
                label="EPA TRI · reported releases",
                details="Source: EPA TRI · Region: Tennessee",
            ),
        ),
        related_images=(image,),
        selected_condition="Chickenpox (viral)",
        selected_region="Tennessee",
    )

    assert "region_tennessee" in html
    assert '"shape": "box"' in html
    assert "regional-context:epa:0" in html
    assert "upload.wikimedia.org/reference.jpg" in html
    assert '"shape": "image"' in html
    assert "external-image:42" in html
    assert "Poppins,SegoeUI,sans-serif" in html
    assert "#2a2a2a" in html
    assert "border: 1px solid lightgray;" not in html
    assert "margin: 0 !important" in html
    assert ".card-body" in html
    assert 'network.on("selectNode"' in html
    assert 'network.on("selectEdge"' in html


def test_case_network_links_weather_context_to_documented_factor_edge() -> None:
    heat_match = CaseEvidenceMatch(
        source_name="Extreme Ambient Heat",
        relationship="promotes proliferation of",
        target_name="Candida albicans",
        edge=GraphEdgeRecord(
            id=EdgeId("edge_heat_candida"),
            source_id=NodeId("extreme_heat"),
            target_id=NodeId("candida_albicans"),
            relationship="promotes_proliferation_of",
            evidence_state=EvidenceState.REVIEWED_SUPPORT,
            summary="Heat and skin-fold maceration create favorable conditions.",
        ),
    )
    weather_context = RegionalContextItem(
        node_id="regional-context:nws:0",
        label="NWS · 90°F forecast",
        details="Source: NWS · Region: Tennessee · Temperature: 90°F",
        environmental_factor_ids=("extreme_heat",),
    )

    html = _build_case_network(
        (heat_match,),
        regional_contexts=(weather_context,),
        selected_region="Tennessee",
    )

    assert "regional-context:nws:0" in html
    assert "extreme_heat" in html
    assert "candida_albicans" in html
    assert "forecast context" in html
    assert "promotes proliferation of" in html


def test_regional_heat_and_humidity_similar_to_hot_humid_climate() -> None:
    region_matches = (
        CaseEvidenceMatch(
            source_name="Tennessee",
            relationship="experiences",
            target_name="Extreme Ambient Heat",
            edge=GraphEdgeRecord(
                id=EdgeId("tennessee-heat"),
                source_id=NodeId("region_tennessee"),
                target_id=NodeId("extreme_heat"),
                relationship="experiences",
                evidence_state=EvidenceState.LIMITED,
            ),
        ),
        CaseEvidenceMatch(
            source_name="Tennessee",
            relationship="experiences",
            target_name="High Relative Humidity",
            edge=GraphEdgeRecord(
                id=EdgeId("tennessee-humidity"),
                source_id=NodeId("region_tennessee"),
                target_id=NodeId("high_humidity"),
                relationship="experiences",
                evidence_state=EvidenceState.LIMITED,
            ),
        ),
    )
    impetigo_match = CaseEvidenceMatch(
        source_name="Impetigo",
        relationship="more common in",
        target_name="Hot, humid climate",
        edge=GraphEdgeRecord(
            id=EdgeId("impetigo-hot-humid"),
            source_id=NodeId("impetigo"),
            target_id=NodeId("hot_humid_climate"),
            relationship="more_common_in",
            evidence_state=EvidenceState.LIMITED,
            summary="CDC describes population-level hot, humid climate context.",
        ),
    )
    graph_matches = (*region_matches, impetigo_match)

    similarities = _infer_regional_climate_similarities(
        graph_matches,
        region_matches,
        (),
        "Tennessee",
    )
    html = _build_case_network(
        graph_matches,
        selected_region="Tennessee",
        climate_similarities=similarities,
    )

    assert len(similarities) == 1
    assert similarities[0].climate_node_id == "hot_humid_climate"
    assert similarities[0].matched_features == ("heat", "humidity")
    assert "regional-climate-similarity:hot_humid_climate" in html
    assert "similar climate" in html
    assert "impetigo" in html
    assert not _infer_regional_climate_similarities(
        (region_matches[0], impetigo_match),
        (region_matches[0],),
        (),
        "Tennessee",
    )


def test_regional_weather_records_link_to_broad_environmental_factors_only() -> None:
    sources = (
        SourceResult(
            "National Weather Service",
            FetchStatus.OK,
            records=(
                EnvironmentalObservation(
                    id="nws-1",
                    source="National Weather Service",
                    reporting_area="Tennessee",
                    pollutant_or_chemical="Meteorological Condition (Temp / Humidity)",
                    value=33,
                    unit="degrees C",
                    quality_notes="Today: sunny. RH: 82.0%",
                ),
            ),
        ),
        SourceResult(
            "EPA Envirofacts TRI",
            FetchStatus.OK,
            records=(
                EnvironmentalObservation(
                    id="tri-1",
                    source="EPA Envirofacts TRI",
                    reporting_area="Nashville, TN",
                    pollutant_or_chemical="Toxic Chemical Release (TRI)",
                ),
            ),
        ),
    )

    items = _regional_context_items(sources, "Tennessee")

    assert items[0].environmental_factor_ids == (
        "extreme_heat",
        "high_humidity",
    )
    assert items[1].environmental_factor_ids == ()


def test_browser_photo_suggestions_render_before_case_analysis(monkeypatch) -> None:
    monkeypatch.setattr(
        "components.photo_panel.is_browser_runtime",
        lambda: True,
    )
    monkeypatch.setattr(
        "components.photo_panel.model_status",
        lambda: (True, None),
    )

    def classify(_image_base64, request_id, *, key):
        assert key == "browser_photo_classifier"
        return {
            "kind": "classification",
            "requestId": request_id,
            "scores": [0.02, 0.01, 0.03, 0.04, 0.10, 0.02, 0.73, 0.05],
        }

    monkeypatch.setattr(
        "components.photo_panel.classify_image_in_browser",
        classify,
    )
    app = AppTest.from_string(
        "import streamlit as st\n"
        "from types import SimpleNamespace\n"
        "from components.photo_panel import render_photo_panel\n"
        "class Service:\n"
        "    def analyze(self, *args, **kwargs):\n"
        "        st.session_state['include_live_sources'] = kwargs['include_live_sources']\n"
        "        return SimpleNamespace(photo_result=None)\n"
        "render_photo_panel(Service())\n"
    ).run()
    photo = io.BytesIO()
    Image.new("RGB", (16, 16), color="blue").save(photo, format="PNG")

    next(widget for widget in app.file_uploader).set_value(
        ("photo.png", photo.getvalue(), "image/png")
    ).run()

    assert not app.exception
    assert any("Tinea / ringworm (fungal)" in item.value for item in app.markdown)
    assert any("not probabilities" in item.value for item in app.caption)
    analyze_button = next(button for button in app.button if button.label == "Analyze case")
    assert not analyze_button.disabled

    analyze_button.click().run()

    assert not app.exception
    assert app.session_state["include_live_sources"] is False


def test_context_only_analysis_without_photo_sets_graph_focus(monkeypatch) -> None:
    symptom = "Erythema (redness)"

    def analyze(
        _service: CaseAnalysisService,
        context: CaseContext,
        image_bytes: bytes | None = None,
        *,
        manual_test_condition: str | None = None,
        precomputed_photo_result: ClassificationResult | None = None,
        include_live_sources: bool = True,
    ) -> CaseAnalysisResult:
        assert context.symptoms == (symptom,)
        assert image_bytes is None
        assert manual_test_condition is None
        assert precomputed_photo_result is None
        assert include_live_sources
        return CaseAnalysisResult(
            photo_result=None,
            graph_matches=(),
            literature=SourceResult("Europe PMC", FetchStatus.EMPTY),
            regional_sources=(),
        )

    monkeypatch.setattr(CaseAnalysisService, "analyze", analyze)
    app = AppTest.from_file(
        str(Path(__file__).parents[1] / "streamlit_app.py"), default_timeout=30
    ).run()
    app.multiselect[0].set_value([symptom])
    analyze_button = next(button for button in app.button if button.label == "Analyze case")
    analyze_button.click().run()

    assert not app.exception
    assert app.session_state["graph_search_input"] == symptom
    assert any(
        element.value == "Case analysis complete. Review the results below."
        for element in app.success
    )


def test_manual_condition_selection_runs_downstream_test_flow(monkeypatch) -> None:
    condition = "Chickenpox (viral)"
    monkeypatch.setattr(
        "components.photo_panel.model_status",
        lambda: (False, "test model unavailable"),
    )

    def analyze(
        _service: CaseAnalysisService,
        _context: CaseContext,
        image_bytes: bytes | None = None,
        *,
        manual_test_condition: str | None = None,
        precomputed_photo_result: ClassificationResult | None = None,
        include_live_sources: bool = True,
    ) -> CaseAnalysisResult:
        assert image_bytes is None
        assert manual_test_condition == condition
        assert precomputed_photo_result is None
        assert include_live_sources
        return CaseAnalysisResult(
            photo_result=ClassificationResult(
                status=FetchStatus.OK,
                suggestions=(
                    Suggestion(
                        condition=condition,
                        confidence=None,
                        evidence_state=EvidenceState.HYPOTHESIS,
                        model_version="Manual test selection",
                    ),
                ),
                model_version="Manual test selection",
                is_manual_test=True,
            ),
            graph_matches=(_sample_case_match(),),
            literature=SourceResult("Europe PMC", FetchStatus.EMPTY),
            regional_sources=(),
        )

    monkeypatch.setattr(CaseAnalysisService, "analyze", analyze)
    app = AppTest.from_file(
        str(Path(__file__).parents[1] / "streamlit_app.py"), default_timeout=30
    ).run()
    selector = next(
        widget
        for widget in app.selectbox
        if widget.label == "Manual condition (test only)"
    )
    selector.set_value(condition)
    analyze_button = next(button for button in app.button if button.label == "Analyze case")
    analyze_button.click().run()

    assert not app.exception
    assert not app.file_uploader
    assert app.session_state["graph_search_input"] == "Chickenpox"


def test_manual_condition_selector_is_hidden_when_photo_model_is_available(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        "components.photo_panel.model_status",
        lambda: (True, None),
    )
    app = AppTest.from_file(
        str(Path(__file__).parents[1] / "streamlit_app.py"), default_timeout=30
    ).run()

    assert not app.exception
    assert not any(
        widget.label == "Manual condition (test only)" for widget in app.selectbox
    )
    assert any(
        widget.label == "Skin photo (optional; close-up)"
        for widget in app.file_uploader
    )


def test_graph_clicks_update_regional_and_image_details(monkeypatch) -> None:
    click = {"value": None}

    def graph_component(_html, *, height=660, key=None):
        if key == "case_evidence_network":
            return click["value"]
        return None

    monkeypatch.setattr("components.photo_panel.graph_component", graph_component)
    monkeypatch.setattr(
        "components.photo_panel.model_status",
        lambda: (False, "test model unavailable"),
    )
    app = AppTest.from_file(
        str(Path(__file__).parents[1] / "streamlit_app.py"), default_timeout=30
    ).run()
    app.session_state["case_region"] = "Tennessee"
    app.run()

    image = CommonsImage(
        page_id=42,
        title="Impetigo reference image",
        thumbnail_url="https://upload.wikimedia.org/reference.jpg",
        page_url="https://commons.wikimedia.org/wiki/File:Reference",
        creator="A. Photographer",
        license_name="CC BY 4.0",
        license_url="https://creativecommons.org/licenses/by/4.0/",
    )
    app.session_state["case_analysis_result"] = {
        "signature": app.session_state["case_input_signature"],
        "result": CaseAnalysisResult(
            photo_result=ClassificationResult(
                status=FetchStatus.OK,
                suggestions=(
                    Suggestion(
                        condition="Impetigo",
                        confidence=0.9,
                        evidence_state=EvidenceState.LIMITED,
                        model_version="test",
                    ),
                ),
                model_version="test",
            ),
            graph_matches=(
                CaseEvidenceMatch(
                    source_name="Impetigo",
                    relationship="more common in",
                    target_name="Hot, humid climate",
                    edge=GraphEdgeRecord(
                        id=EdgeId("impetigo-hot-humid"),
                        source_id=NodeId("impetigo"),
                        target_id=NodeId("hot_humid_climate"),
                        relationship="more_common_in",
                        evidence_state=EvidenceState.LIMITED,
                        summary="CDC describes population-level climate context.",
                        source_title="About Impetigo",
                        source_url="https://example.org/impetigo",
                    ),
                ),
            ),
            literature=SourceResult("Europe PMC", FetchStatus.EMPTY),
            regional_sources=(
                SourceResult(
                    "EPA Envirofacts TRI",
                    FetchStatus.OK,
                    records=(
                        EnvironmentalObservation(
                            id="tri-test",
                            source="EPA Envirofacts TRI",
                            reporting_area="Nashville, TN",
                            pollutant_or_chemical="Toxic Chemical Release (TRI)",
                            unit="reported facility release",
                        ),
                    ),
                ),
            ),
            regional_climate_matches=(
                CaseEvidenceMatch(
                    source_name="Tennessee",
                    relationship="experiences",
                    target_name="Extreme Ambient Heat",
                    edge=GraphEdgeRecord(
                        id=EdgeId("tennessee-experiences-heat"),
                        source_id=NodeId("region_tennessee"),
                        target_id=NodeId("extreme_heat"),
                        relationship="experiences",
                        evidence_state=EvidenceState.LIMITED,
                        summary="Documented regional summer heat context.",
                        source_title="Regional climate summary",
                        source_url="https://example.org/climate",
                    ),
                ),
                CaseEvidenceMatch(
                    source_name="Tennessee",
                    relationship="experiences",
                    target_name="High Relative Humidity",
                    edge=GraphEdgeRecord(
                        id=EdgeId("tennessee-experiences-humidity"),
                        source_id=NodeId("region_tennessee"),
                        target_id=NodeId("high_humidity"),
                        relationship="experiences",
                        evidence_state=EvidenceState.LIMITED,
                        summary="Documented regional humidity context.",
                        source_title="Regional climate summary",
                        source_url="https://example.org/climate",
                    ),
                ),
            ),
            related_images=SourceResult(
                "Wikimedia Commons", FetchStatus.OK, records=(image,)
            ),
        ),
    }

    click["value"] = {
        "nodeId": "region_tennessee",
        "clickedAt": 1,
    }
    app.run()
    region_details = " ".join(
        element.value for element in (*app.markdown, *app.caption, *app.text)
    )
    assert not app.exception
    assert "Tennessee" in region_details
    assert "linked to this place" in region_details

    click["value"] = {
        "edgeId": "regional-climate-similarity:hot_humid_climate",
        "clickedAt": 2,
    }
    app.run()
    climate_details = " ".join(
        element.value for element in (*app.markdown, *app.caption, *app.text)
    )
    assert not app.exception
    assert "hot, humid climate" in climate_details.casefold()
    assert "shared regional features: heat, humidity" in climate_details
    assert "not a measured climate classification" in climate_details

    click["value"] = {
        "edgeId": "regional-context:0:0:region",
        "clickedAt": 3,
    }
    app.run()
    regional_details = " ".join(
        element.value for element in (*app.markdown, *app.caption, *app.text)
    )
    assert not app.exception
    assert "EPA Envirofacts TRI" in regional_details
    assert "personal exposure" in regional_details

    click["value"] = {"nodeId": "commons-image:42", "clickedAt": 4}
    app.run()
    image_details = " ".join(
        element.value for element in (*app.markdown, *app.caption, *app.text)
    )
    assert not app.exception
    assert "Impetigo reference image" in image_details
    assert "A. Photographer" in image_details
