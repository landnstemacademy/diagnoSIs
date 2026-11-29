"""Manual literature lookup and source-backed graph claim entry."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from typing import Any
from urllib.parse import quote

import requests
import streamlit as st

from utils.api.europe_pmc import EuropePMCClient
from utils.api.pubmed import PubMedClient
from utils.graph import KnowledgeGraphService
from utils.models import (
    EdgeId,
    EntityType,
    EvidenceState,
    GraphEdgeRecord,
    GraphNodeRecord,
    KnowledgeGraphData,
    NodeId,
)
from utils.text import plain_text

_RESULTS_KEY = "manual_literature_results"
_SEARCH_KEY = "manual_literature_search"


def _paper_url(paper: Mapping[str, Any]) -> str | None:
    doi = str(paper.get("doi") or "").strip()
    doi = re.sub(r"^https?://doi\.org/", "", doi, flags=re.IGNORECASE)
    if re.fullmatch(r"10\.\d{4,9}/[^\s<>]+", doi):
        return f"https://doi.org/{quote(doi, safe='/()')}"
    pmcid = str(paper.get("pmcid") or "").strip()
    if re.fullmatch(r"PMC\d+", pmcid, flags=re.IGNORECASE):
        return f"https://europepmc.org/articles/{pmcid}"
    pmid = str(paper.get("pmid") or "").strip()
    if pmid.isdigit():
        return f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
    return None


def _paper_citation(paper: Mapping[str, Any]) -> str:
    parts = [
        str(paper.get(key) or "").strip()
        for key in ("authorString", "journalTitle", "pubYear")
    ]
    citation = ", ".join(part for part in parts if part)
    identifiers = []
    if paper.get("pmid"):
        identifiers.append(f"PMID: {paper['pmid']}")
    if paper.get("doi"):
        identifiers.append(f"DOI: {paper['doi']}")
    if identifiers:
        citation = f"{citation}; {'; '.join(identifiers)}".lstrip("; ")
    return citation


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.casefold()).strip("_")


def _normalize_node_label(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.casefold()).strip()


def _resolve_node(
    data: KnowledgeGraphData,
    name: str,
    entity_type: EntityType,
) -> tuple[GraphNodeRecord, bool]:
    cleaned_name = plain_text(name.strip())
    if not cleaned_name:
        raise ValueError("Both concept names are required.")

    normalized_name = _normalize_node_label(cleaned_name)
    matches = [
        node
        for node in data.nodes
        if normalized_name
        in {
            _normalize_node_label(node.name),
            *(_normalize_node_label(alias) for alias in node.aliases),
        }
    ]
    if len(matches) > 1:
        raise ValueError(f"Concept '{cleaned_name}' matches multiple graph nodes.")
    if matches:
        return matches[0], False

    slug = _slug(cleaned_name)
    if not slug:
        raise ValueError(f"Concept '{cleaned_name}' cannot be used as a graph node.")
    node_id = NodeId(f"manual_{slug}")
    if any(node.id == node_id for node in data.nodes):
        raise ValueError(
            f"Concept '{cleaned_name}' conflicts with an existing graph node id."
        )
    return GraphNodeRecord(node_id, cleaned_name, entity_type), True


def build_manual_claim(
    data: KnowledgeGraphData,
    paper: Mapping[str, Any],
    source_name: str,
    source_type: EntityType,
    target_name: str,
    target_type: EntityType,
    relationship: str,
    summary: str,
    limitations: str,
) -> tuple[tuple[GraphNodeRecord, ...], GraphEdgeRecord]:
    """Build an unreviewed, cited claim from a manually verified paper record."""
    title = plain_text(str(paper.get("title") or "").strip())
    source_url = _paper_url(paper)
    if not title or not source_url:
        raise ValueError(
            "The selected paper must have a title and DOI, PMID, or PMCID."
        )

    clean_relationship = _slug(relationship)
    if not clean_relationship:
        raise ValueError("A relationship is required.")
    clean_summary = plain_text(summary.strip())
    if not clean_summary:
        raise ValueError("A concise, source-grounded claim summary is required.")

    source_node, new_source = _resolve_node(data, source_name, source_type)
    target_node, new_target = _resolve_node(data, target_name, target_type)
    if source_node.id == target_node.id:
        raise ValueError("A claim must connect two different concepts.")

    digest_input = "|".join(
        (
            str(source_node.id),
            clean_relationship,
            str(target_node.id),
            source_url,
            clean_summary,
        )
    )
    digest = hashlib.sha256(digest_input.encode()).hexdigest()[:16]
    edge = GraphEdgeRecord(
        id=EdgeId(f"manual_{digest}"),
        source_id=source_node.id,
        target_id=target_node.id,
        relationship=clean_relationship,
        evidence_state=EvidenceState.PROPOSED,
        summary=clean_summary,
        source_title=title,
        source_url=source_url,
        source_citation=_paper_citation(paper) or title,
        study_type="Manual literature candidate",
        limitations=plain_text(limitations.strip())
        or "Inspect the full source; an API search result alone does not establish this claim.",
        reviewer=None,
        review_date=None,
        review_notes=(
            "Added manually from a public literature API record; "
            "the claim remains proposed and unreviewed."
        ),
    )
    new_nodes = tuple(
        node
        for node, is_new in (
            (source_node, new_source),
            (target_node, new_target),
        )
        if is_new
    )
    return new_nodes, edge


def render_manual_literature_evidence(service: KnowledgeGraphService) -> None:
    """Render explicit API search and manual graph-claim controls."""
    with st.expander("Manually fetch and add literature evidence", expanded=False):
        st.caption(
            "Search runs only when submitted. API results are literature leads, "
            "not verified claims. You write the relationship and summary; additions "
            "remain proposed and are kept in this session until exported."
        )
        with st.form("manual_literature_search_form"):
            source = st.selectbox(
                "Literature source",
                ("Europe PMC", "PubMed"),
                key="manual_literature_source",
            )
            query = st.text_input(
                "Search query",
                placeholder='"impetigo" AND "hot humid climate"',
                key="manual_literature_query",
            )
            limit = st.number_input(
                "Maximum results",
                min_value=1,
                max_value=25,
                value=10,
                key="manual_literature_limit",
            )
            search_submitted = st.form_submit_button("Fetch publications")

        if search_submitted:
            try:
                if source == "PubMed":
                    papers = PubMedClient().search(query, page_size=int(limit))
                else:
                    papers = EuropePMCClient().search(query, page_size=int(limit))
            except (OSError, TypeError, ValueError, requests.RequestException) as error:
                st.session_state[_RESULTS_KEY] = []
                st.session_state[_SEARCH_KEY] = {
                    "source": source,
                    "query": query,
                    "error": str(error),
                }
            else:
                st.session_state[_RESULTS_KEY] = papers
                st.session_state[_SEARCH_KEY] = {
                    "source": source,
                    "query": query,
                    "error": None,
                }

        search_info = st.session_state.get(_SEARCH_KEY)
        if isinstance(search_info, dict) and search_info.get("error"):
            st.error(f"{search_info['source']} search failed: {search_info['error']}")
        papers = st.session_state.get(_RESULTS_KEY, [])
        if not isinstance(papers, list):
            st.error("Stored literature results are invalid. Search again.")
            return
        if not papers:
            if isinstance(search_info, dict) and not search_info.get("error"):
                st.info("No publications were returned for this search.")
            return

        paper_index = st.selectbox(
            "Select a publication",
            options=range(len(papers)),
            format_func=lambda index: str(
                papers[index].get("title") or "Untitled publication"
            ),
            key="manual_literature_selected_index",
        )
        paper = papers[paper_index]
        source_url = _paper_url(paper)
        title = plain_text(str(paper.get("title") or "Untitled publication"))
        st.markdown(f"**{title}**")
        citation = _paper_citation(paper)
        if citation:
            st.caption(citation)
        if source_url:
            st.markdown(f"[Open publication record]({source_url})")
        abstract = plain_text(str(paper.get("abstractText") or ""))
        if abstract:
            with st.expander("Abstract preview", expanded=False):
                st.write(abstract[:1800])

        st.caption(
            "Review the publication itself before entering a claim. Use a "
            "non-causal relationship unless the source specifically supports causation."
        )
        with st.form("manual_literature_claim_form"):
            source_col, target_col = st.columns(2)
            with source_col:
                source_name = st.text_input("Source concept")
                source_type = st.selectbox(
                    "Source concept type",
                    tuple(EntityType),
                    format_func=lambda value: value.label,
                )
            with target_col:
                target_name = st.text_input("Target concept")
                target_type = st.selectbox(
                    "Target concept type",
                    tuple(EntityType),
                    format_func=lambda value: value.label,
                )
            relationship = st.text_input(
                "Relationship",
                placeholder="associated_with",
            )
            summary = st.text_area(
                "Source-grounded summary",
                placeholder="Paraphrase the specific finding; do not infer beyond the paper.",
            )
            limitations = st.text_input(
                "Limitations",
                value="API metadata is not evidence verification; inspect the full source.",
            )
            add_submitted = st.form_submit_button("Add proposed graph claim")

        if add_submitted:
            try:
                data = service.load()
                new_nodes, edge = build_manual_claim(
                    data,
                    paper,
                    source_name,
                    source_type,
                    target_name,
                    target_type,
                    relationship,
                    summary,
                    limitations,
                )
                if any(existing.id == edge.id for existing in data.edges):
                    raise ValueError(
                        "This source-backed claim is already in the graph."
                    )
                service.add_nodes_and_edges(list(new_nodes), [edge], persist=False)
            except (OSError, ValueError) as error:
                st.error(f"Could not add the proposed claim: {error}")
            else:
                st.success(
                    "Added as proposed evidence in this session. Export Graph JSON "
                    "to keep a copy."
                )
                st.rerun()
