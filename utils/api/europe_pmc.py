"""Queries Europe PMC for peer-reviewed literature linking environmental factors and conditions."""

from __future__ import annotations

import logging
from typing import Any

import requests

from utils.text import plain_text

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT = 10


class EuropePMCClient:
    """Fetches publication metadata, citations, and abstracts from the Europe PMC REST API."""

    BASE_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"

    def __init__(self, timeout: int = DEFAULT_TIMEOUT) -> None:
        self.timeout = timeout
        self._session = requests.Session()
        self._session.headers.update(
            {"User-Agent": "RegionalDiagnosisResearchDashboard/1.0 (academic public-health research)"}
        )

    def search(
        self, query: str, page_size: int = 10, open_access_only: bool = False
    ) -> list[dict[str, Any]]:
        search_query = query
        if open_access_only:
            search_query += " OPEN_ACCESS:y"

        params = {
            "query": search_query,
            "format": "json",
            "pageSize": page_size,
            "resultType": "core",
        }

        try:
            resp = self._session.get(self.BASE_URL, params=params, timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()
            result_list = data.get("resultList", {}).get("result", [])
            if isinstance(result_list, list):
                cleaned = []
                for record in result_list:
                    if not isinstance(record, dict):
                        continue
                    paper = dict(record)
                    for field in (
                        "title",
                        "authorString",
                        "journalTitle",
                        "abstractText",
                    ):
                        value = paper.get(field)
                        if isinstance(value, str):
                            paper[field] = plain_text(value)
                    cleaned.append(paper)
                return cleaned
            return []
        except (requests.RequestException, ValueError) as exc:
            logger.warning("Europe PMC query failed for '%s': %s", query, exc)
            return []

    def search_condition_exposure(
        self, condition: str, exposure: str, page_size: int = 5
    ) -> list[dict[str, Any]]:
        # Quoting terms prevents excessive recall on broad medical taxonomy matches.
        query = f'"{condition}" AND "{exposure}"'
        return self.search(query, page_size=page_size)
