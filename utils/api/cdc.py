"""Queries CDC Socrata open data endpoints for disease and public health surveillance."""

from __future__ import annotations

import logging
from typing import Any

import requests

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT = 10


class CDCSocrataClient:
    """Interacts with data.cdc.gov public endpoints without mandatory API credentials."""

    BASE_URL = "https://data.cdc.gov/resource"

    # NNDSS weekly notifiable disease cases and PLACES local measures.
    NNDSS_RESOURCE = "x9gk-5huc.json"
    PLACES_RESOURCE = "eav7-hnsx.json"

    def __init__(self, timeout: int = DEFAULT_TIMEOUT) -> None:
        self.timeout = timeout
        self._session = requests.Session()
        self._session.headers.update(
            {"User-Agent": "RegionalDiagnosisResearchDashboard/1.0 (academic public-health research)"}
        )

    def fetch_records(
        self,
        resource_id: str,
        params: dict[str, Any] | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        url = f"{self.BASE_URL}/{resource_id}"
        query_params: dict[str, Any] = {"$limit": limit}
        if params:
            query_params.update(params)

        try:
            resp = self._session.get(url, params=query_params, timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, list):
                return data
            return []
        except (requests.RequestException, ValueError) as exc:
            logger.warning("CDC Socrata query failed for resource %s: %s", resource_id, exc)
            return []

    def fetch_notifiable_disease(
        self, label: str, state: str | None = None, limit: int = 30
    ) -> list[dict[str, Any]]:
        # Socrata soql text query matches case-insensitively across reported condition columns.
        params: dict[str, Any] = {
            "$where": f"lower(label) like '%{label.lower()}%'",
        }
        if state:
            params["$where"] += f" and lower(reporting_area) like '%{state.lower()}%'"

        return self.fetch_records(self.NNDSS_RESOURCE, params=params, limit=limit)
