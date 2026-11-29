import pytest

from components.manual_evidence import build_manual_claim
from utils.models import (
    EntityType,
    EvidenceState,
    GraphNodeRecord,
    KnowledgeGraphData,
    NodeId,
)


def _graph() -> KnowledgeGraphData:
    return KnowledgeGraphData(
        title="Test graph",
        description=None,
        generated_at="",
        model="",
        nodes=(
            GraphNodeRecord(
                NodeId("staphylococcus_aureus"),
                "Staphylococcus aureus",
                EntityType.ORGANISM,
                aliases=("S. aureus",),
            ),
            GraphNodeRecord(
                NodeId("impetigo"),
                "Impetigo",
                EntityType.CONDITION,
                aliases=("Contagious Impetigo",),
            ),
        ),
        edges=(),
    )


def _paper() -> dict[str, str]:
    return {
        "title": "About Impetigo",
        "authorString": "Centers for Disease Control and Prevention",
        "journalTitle": "CDC",
        "pubYear": "2025",
        "pmid": "12345",
        "doi": "10.1234/example",
    }


def test_manual_claim_resolves_aliases_and_stays_proposed() -> None:
    new_nodes, edge = build_manual_claim(
        _graph(),
        _paper(),
        "S aureus",
        EntityType.ORGANISM,
        "Contagious Impetigo",
        EntityType.CONDITION,
        "causes",
        "The source identifies S. aureus as a cause of impetigo.",
        "Verify the full source before review.",
    )

    assert new_nodes == ()
    assert edge.source_id == NodeId("staphylococcus_aureus")
    assert edge.target_id == NodeId("impetigo")
    assert edge.evidence_state is EvidenceState.PROPOSED
    assert edge.source_url == "https://doi.org/10.1234/example"
    assert "PMID: 12345" in (edge.source_citation or "")
    assert edge.reviewer is None
    assert "unreviewed" in (edge.review_notes or "")


def test_manual_claim_creates_missing_nodes_and_requires_citable_source() -> None:
    new_nodes, edge = build_manual_claim(
        _graph(),
        _paper(),
        "Warm humid climate",
        EntityType.ENVIRONMENTAL_FACTOR,
        "Impetigo",
        EntityType.CONDITION,
        "more_common_in",
        "The source reports higher prevalence in warm humid regions.",
        "",
    )

    assert len(new_nodes) == 1
    assert new_nodes[0].name == "Warm humid climate"
    assert new_nodes[0].entity_type is EntityType.ENVIRONMENTAL_FACTOR
    assert edge.limitations
    assert edge.evidence_state is EvidenceState.PROPOSED

    uncitable_paper = {"title": "No identifier"}
    with pytest.raises(ValueError, match="must have a title and DOI, PMID, or PMCID"):
        build_manual_claim(
            _graph(),
            uncitable_paper,
            "Climate",
            EntityType.ENVIRONMENTAL_FACTOR,
            "Impetigo",
            EntityType.CONDITION,
            "associated_with",
            "A claim.",
            "",
        )
