from unittest.mock import MagicMock, patch

import pytest

from augment_graph_from_papers import deduplicate_papers, merge_paper_claims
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
          <AbstractText Label="RESULTS">Reported infections increased.</AbstractText>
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
