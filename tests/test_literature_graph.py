from unittest.mock import MagicMock, patch

import pytest

from augment_graph_from_papers import (
    _drop_unresolved_edges,
    _extract_claims,
    _filter_case_relevant_edges,
    _is_obviously_nonhuman_paper,
    _is_out_of_scope_claim,
    _is_out_of_scope_paper,
    _paper_publication_year,
    _study_period_is_in_range,
    _year_scoped_queries,
    deduplicate_papers,
    merge_paper_claims,
)
from utils.api.pubmed import PubMedClient
from utils.graph import parse_knowledge_graph

PUBMED_XML = """\
<PubmedArticleSet>
  <PubmedArticle>
    <MedlineCitation>
      <PMID>12345</PMID>
      <Article>
        <ArticleTitle>Flood exposure and bacterial illness</ArticleTitle>
        <AuthorList>
          <Author><LastName>Rivera</LastName><Initials>J</Initials></Author>
        </AuthorList>
        <Journal><Title>Public Health Reports</Title><JournalIssue>
          <PubDate><MedlineDate>2024 Jan-Feb</MedlineDate></PubDate>
        </JournalIssue></Journal>
        <Abstract><AbstractText Label="BACKGROUND">Flooding can increase exposure.</AbstractText>
          <AbstractText Label="RESULTS">&lt;i&gt;Reported infections&lt;/i&gt; increased.</AbstractText>
        </Abstract>
      </Article>
    </MedlineCitation>
    <PubmedData><ArticleIdList><ArticleId IdType="doi">10.1234/example</ArticleId></ArticleIdList></PubmedData>
  </PubmedArticle>
</PubmedArticleSet>
"""


def test_pubmed_search_parses_abstract_metadata() -> None:
    client = PubMedClient()
    search_response = MagicMock()
    search_response.json.return_value = {"esearchresult": {"idlist": ["12345"]}}
    search_response.raise_for_status.return_value = None
    fetch_response = MagicMock()
    fetch_response.text = PUBMED_XML
    fetch_response.raise_for_status.return_value = None

    with patch.object(
        client._session, "get", side_effect=[search_response, fetch_response]
    ) as mock_get:
        papers = client.search("flooding bacterial infection", page_size=5)

    assert len(papers) == 1
    assert papers[0]["pmid"] == "12345"
    assert papers[0]["doi"] == "10.1234/example"
    assert papers[0]["pubYear"] == "2024"
    assert papers[0]["authorString"] == "Rivera J"
    assert "Flooding can increase exposure." in papers[0]["abstractText"]
    assert "Reported infections increased." in papers[0]["abstractText"]
    assert "<i>" not in papers[0]["abstractText"]
    assert mock_get.call_count == 2


def test_deduplicate_papers_by_pmid_and_doi() -> None:
    papers = deduplicate_papers(
        [
            {
                "title": "Study",
                "pmid": "12345",
                "doi": "10.1234/study",
                "abstractText": "",
            },
            {
                "title": "Study",
                "pmid": "12345",
                "doi": "https://doi.org/10.1234/study",
                "abstractText": "Abstract text",
                "source": "PubMed",
            },
        ]
    )

    assert len(papers) == 1
    assert papers[0]["abstractText"] == "Abstract text"
    assert papers[0]["source"] == "PubMed"


def test_merge_paper_claims_is_proposed_cited_and_idempotent() -> None:
    graph = {
        "title": "Test graph",
        "description": "Test",
        "generated_at": "",
        "model": "test",
        "nodes": [
            {
                "id": "flooding",
                "name": "Floodwaters & Standing Water",
                "entity_type": "environmental_factor",
                "aliases": ["flooding"],
                "description": None,
            },
            {
                "id": "vibrio",
                "name": "Vibrio vulnificus",
                "entity_type": "organism",
                "aliases": [],
                "description": None,
            },
        ],
        "edges": [
            {
                "id": "reviewed_edge",
                "source": "flooding",
                "target": "vibrio",
                "relationship": "associated_with",
                "evidence_state": "reviewed_support",
            }
        ],
    }
    paper = {
        "title": "Flooding and infection",
        "authorString": "Rivera J",
        "journalTitle": "Public Health Reports",
        "pubYear": "2024",
        "pmid": "12345",
        "doi": "10.1234/example",
    }
    extraction = {
        "nodes": [
            {
                "name": "Bacterial infection",
                "entity_type": "condition",
                "aliases": ["infection"],
                "description": "Bacterial disease.",
            }
        ],
        "edges": [
            {
                "source": "flooding",
                "target": "Bacterial infection",
                "relationship": "associated_with",
                "summary": "Flood exposure was associated with more reported infections.",
                "supporting_text": "The abstract reports increased infections.",
                "study_type": "observational study",
                "limitations": "Association does not establish causation.",
            }
        ],
    }

    added_nodes, added_edges = merge_paper_claims(graph, paper, extraction)
    parsed = parse_knowledge_graph(graph)
    literature_edge = next(edge for edge in parsed.edges if edge.id.startswith("paper_edge_"))
    assert (added_nodes, added_edges) == (1, 1)
    assert literature_edge.evidence_state.value == "proposed"
    assert literature_edge.source_title == paper["title"]
    assert literature_edge.source_url == "https://pubmed.ncbi.nlm.nih.gov/12345/"
    assert "PMID: 12345" in literature_edge.source_citation
    assert "doi:10.1234/example" in literature_edge.source_citation
    assert "not human reviewed" in literature_edge.review_notes
    assert graph["edges"][0]["evidence_state"] == "reviewed_support"

    assert merge_paper_claims(graph, paper, extraction) == (0, 0)
    assert len(graph["nodes"]) == 3
    assert len(graph["edges"]) == 2


def test_merge_rejects_unresolved_claim_endpoints() -> None:
    graph = {
        "nodes": [
            {
                "id": "node",
                "name": "Known node",
                "entity_type": "condition",
                "aliases": [],
            }
        ],
        "edges": [],
    }

    with pytest.raises(ValueError, match="endpoints must resolve"):
        merge_paper_claims(
            graph,
            {"pmid": "1", "title": "Paper"},
            {
                "nodes": [],
                "edges": [
                    {
                        "source": "Known node",
                        "target": "Unknown node",
                        "relationship": "associated_with",
                        "summary": "A claim.",
                    }
                ],
            },
        )


def test_extraction_cleans_html_and_returns_concise_claim_summaries() -> None:
    client = MagicMock()
    client.models.generate_content.return_value.text = (
        '{"nodes":[{"name":"<i>Dermatitis</i>","entity_type":"condition",'
        '"aliases":[],"description":"<p>Skin inflammation.</p>"}],'
        '"edges":[{"source":"<i>Dermatitis</i>","target":"Heat",'
        '"relationship":"associated_with",'
        '"summary":"<p>Heat was associated with dermatitis.</p>",'
        '"supporting_text":"A short paraphrase."}]}'
    )

    extracted = _extract_claims(
        client,
        "test-model",
        [],
        {
            "title": "Environmental <i>study</i>",
            "abstractText": "<p>Heat was associated with dermatitis.</p>",
        },
    )

    prompt = client.models.generate_content.call_args.kwargs["contents"]
    assert "<i>" not in prompt
    assert extracted["nodes"][0]["name"] == "Dermatitis"
    assert extracted["nodes"][0]["description"] == "Skin inflammation."
    assert extracted["edges"][0]["source"] == "Dermatitis"
    assert extracted["edges"][0]["summary"] == "Heat was associated with dermatitis."


def test_unreferenced_extracted_nodes_are_pruned() -> None:
    extraction = _drop_unresolved_edges(
        [{"id": "dermatitis", "name": "Dermatitis", "aliases": []}],
        {
            "nodes": [
                {"name": "Eczema", "aliases": []},
                {"name": "Unrelated finding", "aliases": []},
            ],
            "edges": [
                {
                    "source": "Eczema",
                    "target": "Dermatitis",
                    "relationship": "associated_with",
                    "summary": "A relevant claim.",
                }
            ],
        },
    )

    assert [node["name"] for node in extraction["nodes"]] == ["Eczema"]
    assert len(extraction["edges"]) == 1


def test_extraction_filters_claims_unrelated_to_case_context() -> None:
    extraction = _filter_case_relevant_edges(
        [],
        {
            "nodes": [
                {"name": "Dermatitis", "entity_type": "condition"},
                {"name": "PM2.5", "entity_type": "pollutant"},
                {"name": "Asthma", "entity_type": "condition"},
                {"name": "Cardiovascular event", "entity_type": "condition"},
                {"name": "Pruritus", "entity_type": "symptom"},
                {"name": "NAMPT", "entity_type": "mechanism"},
                {"name": "Temperature", "entity_type": "environmental_factor"},
                {"name": "Lupus", "entity_type": "condition"},
            ],
            "edges": [
                {
                    "source": "PM2.5",
                    "target": "Dermatitis",
                    "relationship": "associated_with",
                    "summary": "Air pollution was associated with dermatitis.",
                    "supporting_text": "The study reported an association with dermatitis.",
                },
                {
                    "source": "Dermatitis",
                    "target": "Asthma",
                    "relationship": "increases_risk_of",
                    "summary": "A systemic comorbidity claim.",
                    "supporting_text": "The study reported a comorbidity.",
                },
                {
                    "source": "Dermatitis",
                    "target": "Pruritus",
                    "relationship": "manifests_as",
                    "summary": "Pruritus is a dermatitis symptom.",
                    "supporting_text": "Pruritus was reported as a symptom.",
                },
                {
                    "source": "Dermatitis",
                    "target": "NAMPT",
                    "relationship": "associated_with",
                    "summary": "Dermatitis was associated with NAMPT.",
                    "supporting_text": "The study reported a NAMPT mechanism.",
                },
                {
                    "source": "Dermatitis",
                    "target": "Temperature",
                    "relationship": "associated_with_exposure",
                    "summary": "Temperature acts as a primary driver for dermatitis.",
                    "supporting_text": "The study associated temperature with dermatitis.",
                },
                {
                    "source": "Dermatitis",
                    "target": "Temperature",
                    "relationship": "associated_with_prevention_trials",
                    "summary": "Temperature was examined in prevention trials.",
                    "supporting_text": "The abstract describes a prevention trial.",
                },
                {
                    "source": "Dermatitis",
                    "target": "Lupus",
                    "relationship": "co_occurring_condition",
                    "summary": "Dermatitis co-occurred with lupus in one patient.",
                    "supporting_text": "A patient had both conditions.",
                },
            ],
        },
    )

    assert [edge["target"] for edge in extraction["edges"]] == [
        "Dermatitis",
        "Pruritus",
    ]


def test_extraction_drops_self_loops_unanchored_and_nonhuman_claims() -> None:
    extraction = _filter_case_relevant_edges(
        [],
        {
            "nodes": [
                {"id": "dermatitis", "name": "Dermatitis", "entity_type": "condition"},
                {"id": "heat", "name": "Heat", "entity_type": "environmental_factor"},
            ],
            "edges": [
                {
                    "source": "Dermatitis",
                    "target": "Dermatitis",
                    "relationship": "is_a",
                    "summary": "Dermatitis is dermatitis.",
                    "supporting_text": "The abstract discusses dermatitis.",
                },
                {
                    "source": "Dermatitis",
                    "target": "Heat",
                    "relationship": "associated_with",
                    "summary": "Heat was associated with dermatitis.",
                },
                {
                    "source": "Dermatitis",
                    "target": "Heat",
                    "relationship": "associated_with",
                    "summary": "Heat was associated with dermatitis.",
                    "supporting_text": "The association was reported in a mouse model.",
                    "population": "mouse model",
                },
            ],
        },
    )

    assert extraction["edges"] == []


def test_augmentor_identifies_obviously_nonhuman_titles() -> None:
    assert _is_obviously_nonhuman_paper({"title": "Dermatitis in pets"})
    assert _is_obviously_nonhuman_paper({"title": "Murine models of infection"})
    assert not _is_obviously_nonhuman_paper({"title": "Dermatitis in adults"})
    assert _is_out_of_scope_paper(
        {"title": "Cardiac implant device-related hypersensitivity"}
    )
    assert _is_out_of_scope_paper(
        {"title": "Formulation development of a topical medicine"}
    )
    assert _is_out_of_scope_claim(
        {"summary": "A device is used as a non-invasive biomarker for asthma."}
    )
    assert not _is_out_of_scope_claim(
        {"summary": "Heat exposure was associated with increased itch severity."}
    )


def test_augmentor_restricts_publication_and_study_period_years() -> None:
    assert _paper_publication_year({"pubYear": "2025"}) == 2025
    assert _paper_publication_year({"firstPublicationDate": "2026-08-03"}) == 2026
    assert _paper_publication_year({"pubYear": "2024"}) == 2024
    assert _paper_publication_year({"title": "No date"}) is None

    assert _study_period_is_in_range("2025-2026")
    assert _study_period_is_in_range(None)
    assert not _study_period_is_in_range("2012-2017")
    assert not _study_period_is_in_range("inception through November 26, 2025")

    europe_query, pubmed_query = _year_scoped_queries("eczema AND climate")
    assert "FIRST_PDATE:[2025-01-01 TO 2026-12-31]" in europe_query
    assert "(2025:2026[dp])" in pubmed_query
    assert not _is_out_of_scope_paper(
        {"title": "Medical devices and allergic contact dermatitis"}
    )
