"""Queries the National Weather Service (NWS) API for local weather and meteorological observations."""

from __future__ import annotations

import logging
from typing import Any

import requests

from utils.models import EnvironmentalObservation

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT = 10


class NWSWeatherClient:
    """Pulls ambient temperature, relative humidity, and active hazards from weather.gov."""

    BASE_URL = "https://api.weather.gov"

    def __init__(self, timeout: int = DEFAULT_TIMEOUT) -> None:
        self.timeout = timeout
        self._session = requests.Session()
        # NWS RFC requires a unique User-Agent with contact or domain, rejecting generic Python requests.
        self._session.headers.update(
            {"User-Agent": "(regional-diagnosis-dashboard.example.org, contact@regionaldiagnosis.org)"}
        )

    def fetch_point_metadata(self, lat: float, lon: float) -> dict[str, Any] | None:
        url = f"{self.BASE_URL}/points/{round(lat, 4)},{round(lon, 4)}"
        try:
            resp = self._session.get(url, timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()
            return data.get("properties") if isinstance(data, dict) else None
        except (requests.RequestException, ValueError) as exc:
            logger.warning("NWS point lookup failed for (%s, %s): %s", lat, lon, exc)
            return None

    def fetch_observations(
        self, lat: float, lon: float, region_name: str | None = None
    ) -> list[EnvironmentalObservation]:
        point_props = self.fetch_point_metadata(lat, lon)
        if not point_props:
            return []

        forecast_url = point_props.get("forecast")
        if not forecast_url:
            return []

        try:
            resp = self._session.get(forecast_url, timeout=self.timeout)
            resp.raise_for_status()
            periods = resp.json().get("properties", {}).get("periods", [])
        except (requests.RequestException, ValueError) as exc:
            logger.warning("NWS forecast fetch failed from %s: %s", forecast_url, exc)
            return []

        observations: list[EnvironmentalObservation] = []
        for period in periods[:3]:
            period_name = period.get("name", "Current")
            temp = period.get("temperature")
            unit = period.get("temperatureUnit", "F")
            short_forecast = period.get("shortForecast", "")
            relative_humidity = period.get("relativeHumidity", {}).get("value")

            observations.append(
                EnvironmentalObservation(
                    id=f"nws_{round(lat, 2)}_{round(lon, 2)}_{period.get('number', 0)}",
                    source="National Weather Service",
                    station_or_facility_id=f"NWS-GRID-{point_props.get('gridId')}",
                    latitude=lat,
                    longitude=lon,
                    reporting_area=region_name or point_props.get("relativeLocation", {}).get("properties", {}).get("city", "Regional Area"),
                    period_start=period.get("startTime"),
                    period_end=period.get("endTime"),
                    pollutant_or_chemical="Meteorological Condition (Temp / Humidity)",
                    value=float(temp) if temp is not None else None,
                    unit=f"degrees {unit}",
                    quality_notes=f"{period_name}: {short_forecast}. RH: {relative_humidity}%",
                )
            )

        return observations
