"""Live data providers that query public APIs and adapt responses to dashboard models."""

from __future__ import annotations

import logging
from typing import Any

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
    "district of columbia": "DC",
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
        self._state_cache: dict[str, tuple[EnvironmentalObservation, ...]] = {}

    def fetch_for(
        self, entity: Any, context: Any
    ) -> Any:
        from utils.entities import FetchResult

        region_str = str(context.region or "").strip().lower()
        state_abbr = STATE_ABBRS.get(region_str)
        if state_abbr is None:
            return FetchResult.unavailable(
                "Choose a supported U.S. state for EPA TRI records; no state "
                "will be assumed.",
                "EPA Envirofacts TRI",
            )
        cache_key = f"{entity.id}_{state_abbr}_{entity.name.lower()}"

        if cache_key in self._cache:
            records = self._cache[cache_key]
            return FetchResult(
                FetchStatus.OK if records else FetchStatus.EMPTY,
                "EPA Envirofacts TRI (cached)",
                records,
            )

        if state_abbr not in self._state_cache:
            try:
                self._state_cache[state_abbr] = tuple(
                    self.epa.fetch_tri_observations(state=state_abbr, limit=20)
                )
            except Exception as exc:  # noqa: BLE001
                logger.debug("State TRI fetch failed for %s: %s", state_abbr, exc)
                self._state_cache[state_abbr] = ()

        state_records = self._state_cache[state_abbr]
        entity_name_lower = entity.name.lower()
        filtered = tuple(
            r for r in state_records
            if entity_name_lower in (r.pollutant_or_chemical or "").lower()
            or entity_name_lower in (r.station_or_facility_id or "").lower()
        )
        self._cache[cache_key] = filtered

        if not filtered:
            return FetchResult(
                FetchStatus.EMPTY,
                "EPA Envirofacts TRI",
                (),
                f"No TRI facility records matched {entity.name} in {state_abbr}.",
            )

        return FetchResult(
            FetchStatus.OK,
            "EPA Envirofacts TRI",
            filtered,
        )


class LiveLiteratureDataProvider:
    """Fetches literature records from Europe PMC for scientific claim verification."""

    def __init__(self, client: EuropePMCClient | None = None) -> None:
        self.client = client or EuropePMCClient()
        self._cache: dict[str, tuple[dict[str, Any], ...]] = {}
        self._failed_queries: set[str] = set()

    def fetch_for_entity(self, entity_name: str, exposure: str = "") -> tuple[dict[str, Any], ...]:
        query = f'"{entity_name}"'
        if exposure:
            query += f' AND "{exposure}"'

        if query in self._cache:
            return self._cache[query]

        if query in self._failed_queries:
            return ()

        try:
            results = self.client.search(query, page_size=5)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Europe PMC query failed for '%s': %s", query, exc)
            self._failed_queries.add(query)
            self._cache[query] = ()
            return ()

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
