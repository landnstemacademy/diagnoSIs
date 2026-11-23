"""Live data providers that query public APIs and adapt responses to dashboard models."""

from __future__ import annotations

import logging
from typing import Any

import requests

from utils.api.epa import EPAEnvirofactsClient
from utils.api.europe_pmc import EuropePMCClient
from utils.api.nws import NWSWeatherClient
from utils.models import EnvironmentalObservation, FetchStatus

logger = logging.getLogger(__name__)

# State code mapping for EPA Envirofacts query formatting.
STATE_ABBRS: dict[str, str] = {
    "alabama": "AL",
    "alaska": "AK",
    "arizona": "AZ",
    "arkansas": "AR",
    "california": "CA",
    "colorado": "CO",
    "connecticut": "CT",
    "delaware": "DE",
    "florida": "FL",
    "georgia": "GA",
    "hawaii": "HI",
    "idaho": "ID",
    "illinois": "IL",
    "indiana": "IN",
    "iowa": "IA",
    "kansas": "KS",
    "kentucky": "KY",
    "louisiana": "LA",
    "maine": "ME",
    "maryland": "MD",
    "massachusetts": "MA",
    "michigan": "MI",
    "minnesota": "MN",
    "mississippi": "MS",
    "missouri": "MO",
    "montana": "MT",
    "nebraska": "NE",
    "nevada": "NV",
    "new hampshire": "NH",
    "new jersey": "NJ",
    "new mexico": "NM",
    "new york": "NY",
    "north carolina": "NC",
    "north dakota": "ND",
    "ohio": "OH",
    "oklahoma": "OK",
    "oregon": "OR",
    "pennsylvania": "PA",
    "rhode island": "RI",
    "south carolina": "SC",
    "south dakota": "SD",
    "tennessee": "TN",
    "texas": "TX",
    "utah": "UT",
    "vermont": "VT",
    "virginia": "VA",
    "washington": "WA",
    "west virginia": "WV",
    "wisconsin": "WI",
    "wyoming": "WY",
}


class LiveEnvironmentalDataProvider:
    """Adapts EPA Envirofacts and NWS API calls into EnvironmentalObservation records."""

    def __init__(
        self,
        epa_client: EPAEnvirofactsClient | None = None,
        nws_client: NWSWeatherClient | None = None,
    ) -> None:
        self.epa = epa_client or EPAEnvirofactsClient()
        self.nws = nws_client or NWSWeatherClient()
        self._cache: dict[str, tuple[EnvironmentalObservation, ...]] = {}

    def fetch_for(
        self, entity: Any, context: Any
    ) -> Any:
        from utils.entities import FetchResult

        region_str = str(context.region or "Tennessee").strip().lower()
        state_abbr = STATE_ABBRS.get(region_str, "TN")
        cache_key = f"{entity.id}_{state_abbr}_{entity.name.lower()}"

        if cache_key in self._cache:
            records = self._cache[cache_key]
            return FetchResult(
                FetchStatus.OK if records else FetchStatus.EMPTY,
                "EPA Envirofacts TRI (cached)",
                records,
            )

        observations: list[EnvironmentalObservation] = []
        try:
            # Query EPA TRI for industrial facilities in the state reporting relevant releases.
            observations.extend(
                self.epa.fetch_tri_observations(
                    state=state_abbr,
                    chemical_or_pollutant=entity.name,
                    limit=15,
                )
            )
        except (requests.RequestException, ValueError, KeyError) as exc:
            logger.warning("EPA live provider failed for %s: %s", entity.name, exc)

        records_tuple = tuple(observations)
        self._cache[cache_key] = records_tuple

        if not records_tuple:
            return FetchResult(
                FetchStatus.EMPTY,
                "EPA Envirofacts TRI",
                (),
                f"No TRI release records located for {entity.name} in {state_abbr}.",
            )

        return FetchResult(
            FetchStatus.OK,
            "EPA Envirofacts TRI",
            records_tuple,
        )


class LiveLiteratureDataProvider:
    """Fetches literature records from Europe PMC for scientific claim verification."""

    def __init__(self, client: EuropePMCClient | None = None) -> None:
        self.client = client or EuropePMCClient()
        self._cache: dict[str, tuple[dict[str, Any], ...]] = {}

    def fetch_for_entity(self, entity_name: str, exposure: str = "") -> tuple[dict[str, Any], ...]:
        query = f'"{entity_name}"'
        if exposure:
            query += f' AND "{exposure}"'

        if query in self._cache:
            return self._cache[query]

        results = self.client.search(query, page_size=5)
        parsed: list[dict[str, Any]] = []
        for r in results:
            parsed.append(
                {
                    "title": r.get("title"),
                    "author": r.get("authorString"),
                    "journal": r.get("journalTitle"),
                    "year": r.get("pubYear"),
                    "pmid": r.get("pmid"),
                    "doi": r.get("doi"),
                    "citation_count": r.get("citedByCount", 0),
                    "abstract": r.get("abstractText"),
                }
            )

        res_tuple = tuple(parsed)
        self._cache[query] = res_tuple
        return res_tuple
