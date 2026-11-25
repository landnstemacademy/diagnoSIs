"""Queries EPA Envirofacts REST endpoints for TRI facilities and toxic chemical releases."""

from __future__ import annotations

import logging
from typing import Any

import requests

from utils.models import EnvironmentalObservation

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT = 10


class EPAEnvirofactsClient:
    """Fetches Toxic Release Inventory (TRI) data without requiring an API key."""

    BASE_URL = "https://data.epa.gov/efservice"

    def __init__(self, timeout: int = DEFAULT_TIMEOUT) -> None:
        self.timeout = timeout
        self._session = requests.Session()
        # EPA blocks default requests User-Agent headers intermittently.
        self._session.headers.update(
            {"User-Agent": "RegionalDiagnosisResearchDashboard/1.0 (academic public-health research)"}
        )

    def fetch_tri_facilities(self, state: str, limit: int = 50) -> list[dict[str, Any]]:
        clean_state = state.strip().upper()
        # Single-slice indexing format required by EPA Envirofacts service syntax.
        url = f"{self.BASE_URL}/TRI_FACILITY/STATE_ABBR/{clean_state}/JSON/1:{limit}"
        try:
            resp = self._session.get(url, timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, list):
                return data
            return []
        except (requests.RequestException, ValueError) as exc:
            logger.warning("EPA TRI facility query failed for state %s: %s", state, exc)
            return []

    def fetch_tri_observations(
        self, state: str, chemical_or_pollutant: str | None = None, limit: int = 25
    ) -> list[EnvironmentalObservation]:
        raw_facilities = self.fetch_tri_facilities(state, limit=limit)
        observations: list[EnvironmentalObservation] = []

        for fac in raw_facilities:
            fac_id = str(fac.get("TRI_FACILITY_ID") or fac.get("FACILITY_NAME") or "TRI")
            fac_name = fac.get("FACILITY_NAME", "Industrial Facility")
            lat_str = fac.get("PREF_LATITUDE")
            lon_str = fac.get("PREF_LONGITUDE")

            try:
                lat = float(lat_str) if lat_str is not None else None
                lon = float(lon_str) if lon_str is not None else None
            except (ValueError, TypeError):
                lat = lon = None

            observations.append(
                EnvironmentalObservation(
                    id=f"tri_{fac_id}",
                    source="EPA Envirofacts TRI",
                    station_or_facility_id=fac_id,
                    latitude=lat,
                    longitude=lon,
                    reporting_area=f"{fac.get('CITY_NAME', '')}, {fac.get('STATE_ABBR', state)}".strip(", "),
                    period_start=None,
                    period_end=None,
                    pollutant_or_chemical=chemical_or_pollutant or "Toxic Chemical Release (TRI)",
                    value=None,
                    unit="reported facility release",
                    quality_notes=f"Facility: {fac_name}. Industry: {fac.get('PRIMARY_SIC_DESC') or fac.get('INDUSTRY_SECTOR') or 'Manufacturing'}",
                )
            )

        return observations
