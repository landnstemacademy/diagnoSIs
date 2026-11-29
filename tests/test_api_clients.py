"""Unit tests for public API client wrappers with mocked responses."""

from unittest.mock import MagicMock, patch

import requests

from utils.api.cdc import CDCSocrataClient
from utils.api.epa import EPAEnvirofactsClient
from utils.api.europe_pmc import EuropePMCClient
from utils.api.nws import NWSWeatherClient


def test_epa_fetch_tri_facilities_success() -> None:
    client = EPAEnvirofactsClient()
    mock_payload = [
        {
            "TRI_FACILITY_ID": "37209SMTHB100MA",
            "FACILITY_NAME": "CHEM CO",
            "STATE_ABBR": "TN",
            "CITY_NAME": "NASHVILLE",
            "PREF_LATITUDE": "36.16",
            "PREF_LONGITUDE": "-86.78",
            "PRIMARY_SIC_DESC": "Industrial Gases",
        }
    ]
    with patch.object(client._session, "get") as mock_get:
        mock_resp = MagicMock()
        mock_resp.json.return_value = mock_payload
        mock_resp.raise_for_status.return_value = None
        mock_get.return_value = mock_resp

        results = client.fetch_tri_facilities("TN", limit=5)
        assert len(results) == 1
        assert results[0]["FACILITY_NAME"] == "CHEM CO"

        obs = client.fetch_tri_observations("TN", limit=5)
        assert len(obs) == 1
        assert obs[0].station_or_facility_id == "37209SMTHB100MA"
        assert obs[0].latitude == 36.16
        assert obs[0].longitude == -86.78


def test_epa_fetch_tri_facilities_error_handling() -> None:
    client = EPAEnvirofactsClient()
    with patch.object(client._session, "get", side_effect=requests.RequestException("Timeout")):
        results = client.fetch_tri_facilities("TN")
        assert results == []
        obs = client.fetch_tri_observations("TN")
        assert obs == []


def test_cdc_socrata_fetch() -> None:
    client = CDCSocrataClient()
    mock_payload = [{"label": "Anthrax", "reporting_area": "Tennessee", "mmwr_week": "42"}]
    with patch.object(client._session, "get") as mock_get:
        mock_resp = MagicMock()
        mock_resp.json.return_value = mock_payload
        mock_resp.raise_for_status.return_value = None
        mock_get.return_value = mock_resp

        res = client.fetch_notifiable_disease("Anthrax", state="Tennessee")
        assert len(res) == 1
        assert res[0]["label"] == "Anthrax"


def test_europe_pmc_search() -> None:
    client = EuropePMCClient()
    mock_payload = {
        "resultList": {
            "result": [
                {
                    "title": "Air pollution and <i>atopic eczema</i>",
                    "authorString": "Doe J, et al.",
                    "journalTitle": "Br J Dermatol",
                    "pubYear": "2024",
                    "pmid": "12345678",
                    "citedByCount": 15,
                    "abstractText": "<p>Air pollution was associated with <i>eczema</i>.</p>",
                }
            ]
        }
    }
    with patch.object(client._session, "get") as mock_get:
        mock_resp = MagicMock()
        mock_resp.json.return_value = mock_payload
        mock_resp.raise_for_status.return_value = None
        mock_get.return_value = mock_resp

        papers = client.search_condition_exposure("eczema", "particulate matter")
        assert len(papers) == 1
        assert papers[0]["pmid"] == "12345678"
        assert papers[0]["title"] == "Air pollution and atopic eczema"
        assert papers[0]["abstractText"] == "Air pollution was associated with eczema."


def test_nws_weather_observations() -> None:
    client = NWSWeatherClient()
    mock_point = {
        "properties": {
            "forecast": "https://api.weather.gov/gridpoints/OHX/50,50/forecast",
            "gridId": "OHX",
            "relativeLocation": {"properties": {"city": "Nashville"}},
        }
    }
    mock_forecast = {
        "properties": {
            "periods": [
                {
                    "number": 1,
                    "name": "Today",
                    "temperature": 72,
                    "temperatureUnit": "F",
                    "shortForecast": "Sunny",
                    "relativeHumidity": {"value": 45},
                }
            ]
        }
    }
    with patch.object(client._session, "get") as mock_get:
        mock_resp1 = MagicMock()
        mock_resp1.json.return_value = mock_point
        mock_resp1.raise_for_status.return_value = None

        mock_resp2 = MagicMock()
        mock_resp2.json.return_value = mock_forecast
        mock_resp2.raise_for_status.return_value = None

        mock_get.side_effect = [mock_resp1, mock_resp2]

        obs = client.fetch_observations(36.16, -86.78, region_name="Tennessee")
        assert len(obs) == 1
        assert obs[0].value == 72.0
        assert "Sunny" in (obs[0].quality_notes or "")
