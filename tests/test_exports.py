import csv
import io
import json

from utils.exports import evidence_csv, evidence_markdown, graph_json
from utils.graph import parse_knowledge_graph
from utils.models import (
    EdgeId,
    EntityType,
    EvidenceState,
    GraphEdgeRecord,
    GraphNodeRecord,
    KnowledgeGraphData,
    NodeId,
)


def _graph() -> KnowledgeGraphData:
    return KnowledgeGraphData(
        title="Evidence",
        description=None,
        generated_at="2026-11-28",
        model="test",
        nodes=(
            GraphNodeRecord(
                id=NodeId("condition"),
                name="Dermatitis",
                entity_type=EntityType.CONDITION,
            ),
            GraphNodeRecord(
                id=NodeId("exposure"),
                name="Particulate matter",
                entity_type=EntityType.POLLUTANT,
            ),
        ),
        edges=(
            GraphEdgeRecord(
                id=EdgeId("claim"),
                source_id=NodeId("condition"),
                target_id=NodeId("exposure"),
                relationship="associated_with",
                evidence_state=EvidenceState.LIMITED,
                summary="An observational association was reported.",
                source_title="Study title",
                source_url="https://example.test/study",
                source_citation="Author et al., 2026",
                supporting_text="Supporting passage.",
                limitations="Residual confounding.",
            ),
        ),
    )


def test_graph_json_round_trips_graph_schema() -> None:
    graph = _graph()

    exported = json.loads(graph_json(graph))
    restored = parse_knowledge_graph(exported)

    assert restored == graph


def test_evidence_csv_includes_claim_and_provenance_fields() -> None:
    graph = _graph()

    rows = list(csv.DictReader(io.StringIO(evidence_csv(graph, graph.edges))))

    assert rows == [
        {
            "source": "Dermatitis",
            "relationship": "associated_with",
            "target": "Particulate matter",
            "evidence_state": "limited",
            "summary": "An observational association was reported.",
            "source_title": "Study title",
            "source_url": "https://example.test/study",
            "source_citation": "Author et al., 2026",
            "supporting_text": "Supporting passage.",
            "study_type": "",
            "population": "",
            "region": "",
            "time_period": "",
            "exposure_route": "",
            "result_direction": "",
            "limitations": "Residual confounding.",
            "reviewer": "",
            "review_date": "",
            "review_notes": "",
        }
    ]


def test_evidence_markdown_includes_citation_and_limitations() -> None:
    graph = _graph()

    exported = evidence_markdown(graph, graph.edges)

    assert "# Evidence — evidence summary" in exported
    assert "[Author et al., 2026](https://example.test/study)" in exported
    assert "> Supporting passage." in exported
    assert "**Limitations:** Residual confounding." in exported
