"""Queries PubMed through the NCBI E-utilities API."""

from __future__ import annotations

import logging
import re
import xml.etree.ElementTree as ET
from typing import Any

from utils.api._http import literature_session
from utils.text import plain_text

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT = 15


class PubMedClient:
    """Fetches PubMed citation metadata and abstracts without downloading full text."""

    BASE_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

    def __init__(self, timeout: int = DEFAULT_TIMEOUT) -> None:
        self.timeout = timeout
        self._session = literature_session("RegionalDiagnosisResearchDashboard/1.0")

    def search(self, query: str, page_size: int = 10) -> list[dict[str, Any]]:
        """Search PubMed and return normalized paper metadata and abstracts."""
        if not query.strip():
            raise ValueError("PubMed query must not be empty.")
        if not 1 <= page_size <= 100:
            raise ValueError("PubMed page_size must be between 1 and 100.")

        search_response = self._session.get(
            f"{self.BASE_URL}/esearch.fcgi",
            params={
                "db": "pubmed",
                "term": query,
                "retmax": page_size,
                "retmode": "json",
            },
            timeout=self.timeout,
        )
        search_response.raise_for_status()
        try:
            payload = search_response.json()
            ids = payload["esearchresult"]["idlist"]
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError("PubMed returned an invalid search response.") from exc

        if not isinstance(ids, list):
            raise TypeError("PubMed returned an invalid article identifier list.")
        if not ids:
            return []
        if not all(
            isinstance(item, (str, int))
            and not isinstance(item, bool)
            and str(item).isdigit()
            for item in ids
        ):
            raise ValueError("PubMed returned invalid article identifiers.")

        fetch_response = self._session.get(
            f"{self.BASE_URL}/efetch.fcgi",
            params={
                "db": "pubmed",
                "id": ",".join(str(item) for item in ids),
                "rettype": "abstract",
                "retmode": "xml",
            },
            timeout=self.timeout,
        )
        fetch_response.raise_for_status()
        try:
            root = ET.fromstring(fetch_response.text)
        except ET.ParseError as exc:
            raise ValueError("PubMed returned malformed article XML.") from exc

        papers = [
            paper
            for article in root.findall(".//PubmedArticle")
            if (paper := _parse_article(article)) is not None
        ]
        if not papers:
            raise ValueError("PubMed returned no valid article records.")
        return papers


def _element_text(element: ET.Element | None) -> str:
    if element is None:
        return ""
    return plain_text(" ".join("".join(element.itertext()).split()))


def _parse_article(article: ET.Element) -> dict[str, Any] | None:
    medline = article.find("./MedlineCitation")
    pubmed_article = medline.find("./Article") if medline is not None else None
    if medline is None or pubmed_article is None:
        return None

    pmid = _element_text(medline.find("./PMID"))
    title = _element_text(pubmed_article.find("./ArticleTitle"))
    if not pmid or not title:
        logger.warning("Skipping PubMed article without a PMID or title.")
        return None

    authors = []
    for author in pubmed_article.findall("./AuthorList/Author"):
        last_name = _element_text(author.find("./LastName"))
        initials = _element_text(author.find("./Initials"))
        collective_name = _element_text(author.find("./CollectiveName"))
        name = " ".join(part for part in (last_name, initials) if part)
        if name or collective_name:
            authors.append(name or collective_name)

    abstract_parts = [
        _element_text(part)
        for part in pubmed_article.findall("./Abstract/AbstractText")
    ]
    abstract = " ".join(part for part in abstract_parts if part)
    year = _publication_year(pubmed_article)
    journal = _element_text(pubmed_article.find("./Journal/Title"))
    doi = next(
        (
            _element_text(article_id)
            for article_id in article.findall(".//ArticleId")
            if article_id.get("IdType") == "doi"
        ),
        "",
    )

    return {
        "title": title,
        "authorString": ", ".join(authors),
        "journalTitle": journal,
        "pubYear": year,
        "pmid": pmid,
        "doi": doi,
        "abstractText": abstract,
        "source": "PubMed",
    }


def _publication_year(article: ET.Element) -> str:
    year = _element_text(article.find("./Journal/JournalIssue/PubDate/Year"))
    if year:
        return year
    date_text = _element_text(article.find("./Journal/JournalIssue/PubDate/MedlineDate"))
    match = re.search(r"\b\d{4}\b", date_text)
    if match:
        return match.group()
    return _element_text(article.find("./ArticleDate/Year"))
