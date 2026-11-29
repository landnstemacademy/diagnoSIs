"""Queries Europe PMC for peer-reviewed literature linking environmental factors and conditions."""

from __future__ import annotations

import logging
from typing import Any

from utils.api._http import literature_session
from utils.text import plain_text

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT = 10


class EuropePMCClient:
    """Fetches publication metadata, citations, and abstracts from the Europe PMC REST API."""

    BASE_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"

    def __init__(self, timeout: int = DEFAULT_TIMEOUT) -> None:
        self.timeout = timeout
        self._session = literature_session(
            "RegionalDiagnosisResearchDashboard/1.0 (academic public-health research)"
        )

    def search(
        self, query: str, page_size: int = 10, open_access_only: bool = False
    ) -> list[dict[str, Any]]:
        if not query.strip():
            raise ValueError("Europe PMC query must not be empty.")
        if not 1 <= page_size <= 100:
            raise ValueError("Europe PMC page_size must be between 1 and 100.")

        search_query = query.strip()
        if open_access_only:
            search_query += " OPEN_ACCESS:y"

        params = {
            "query": search_query,
            "format": "json",
            "pageSize": page_size,
            "resultType": "core",
        }

        resp = self._session.get(self.BASE_URL, params=params, timeout=self.timeout)
        resp.raise_for_status()
        try:
            data = resp.json()
        except ValueError as exc:
            raise ValueError("Europe PMC returned invalid JSON.") from exc
        if not isinstance(data, dict):
            raise TypeError("Europe PMC returned an invalid response object.")

        result_list_data = data.get("resultList")
        if not isinstance(result_list_data, dict):
            raise TypeError("Europe PMC response is missing its result list.")
        result_list = result_list_data.get("result")
        if not isinstance(result_list, list):
            raise TypeError("Europe PMC response contains an invalid result list.")

        cleaned = []
        for record in result_list:
            if not isinstance(record, dict):
                logger.warning("Skipping malformed Europe PMC result.")
                continue
            paper = dict(record)
            for field in ("title", "authorString", "journalTitle", "abstractText"):
                value = paper.get(field)
                if isinstance(value, str):
                    paper[field] = plain_text(value)
            if not paper.get("title"):
                logger.warning("Skipping Europe PMC result without a title.")
                continue
            cleaned.append(paper)
        if result_list and not cleaned:
            raise ValueError("Europe PMC returned no valid publication records.")
        return cleaned

    def search_condition_exposure(
        self, condition: str, exposure: str, page_size: int = 5
    ) -> list[dict[str, Any]]:
        # Quoting terms prevents excessive recall on broad medical taxonomy matches.
        query = f'"{condition}" AND "{exposure}"'
        return self.search(query, page_size=page_size)
