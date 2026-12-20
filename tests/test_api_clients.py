"""Unit tests for public API client wrappers with mocked responses."""

from unittest.mock import MagicMock, patch

import pytest
import requests

from utils.api.cdc import CDCSocrataClient
from utils.api.epa import EPAEnvirofactsClient
from utils.api.europe_pmc import EuropePMCClient
from utils.api.nws import NWSWeatherClient
from utils.api.pubmed import PubMedClient
from utils.api.wikimedia_commons import WikimediaCommonsClient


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


def test_wikimedia_commons_filters_license_and_validates_image_urls() -> None:
    client = WikimediaCommonsClient()
    payload = {
        "query": {
            "pages": [
                {
                    "pageid": 1,
                    "title": "File:Chickenpox public domain.jpg",
                    "imageinfo": [
                        {
                            "mime": "image/jpeg",
                            "thumburl": "https://upload.wikimedia.org/thumb1.jpg",
                            "descriptionurl": "https://commons.wikimedia.org/wiki/File:Chickenpox1",
                            "extmetadata": {
                                "LicenseShortName": {"value": "Public domain"},
                            },
                        }
                    ],
                },
                {
                    "pageid": 2,
                    "title": "File:Varicella licensed photo.jpg",
                    "imageinfo": [
                        {
                            "mime": "image/jpeg",
                            "thumburl": "https://upload.wikimedia.org/thumb2.jpg",
                            "descriptionurl": "https://commons.wikimedia.org/wiki/File:Varicella2",
                            "extmetadata": {
                                "LicenseShortName": {"value": "CC BY-SA 4.0"},
                                "LicenseUrl": {
                                    "value": "https://creativecommons.org/licenses/by-sa/4.0/"
                                },
                                "Artist": {"value": "<a>Jane Doe</a>"},
                            },
                        }
                    ],
                },
                {
                    "pageid": 3,
                    "title": "File:Noncommercial image.jpg",
                    "imageinfo": [
                        {
                            "mime": "image/jpeg",
                            "thumburl": "https://upload.wikimedia.org/thumb3.jpg",
                            "descriptionurl": "https://commons.wikimedia.org/wiki/File:Noncommercial",
                            "extmetadata": {
                                "LicenseShortName": {"value": "CC BY-NC 4.0"},
                            },
                        }
                    ],
                },
                {
                    "pageid": 4,
                    "title": "File:Invalid thumbnail.jpg",
                    "imageinfo": [
                        {
                            "mime": "image/jpeg",
                            "thumburl": "https://example.org/image.jpg",
                            "descriptionurl": "https://commons.wikimedia.org/wiki/File:Invalid",
                            "extmetadata": {
                                "LicenseShortName": {"value": "CC BY 4.0"},
                            },
                        }
                    ],
                },
            ]
        }
    }
    response = MagicMock()
    response.json.return_value = payload
    response.raise_for_status.return_value = None

    with patch.object(client._session, "get", return_value=response) as mock_get:
        images = client.search(("Chickenpox", "Varicella"))

    assert [image.page_id for image in images] == [1, 2]
    assert images[1].creator == "Jane Doe"
    assert images[1].license_name == "CC BY-SA 4.0"
    assert images[1].license_url == "https://creativecommons.org/licenses/by-sa/4.0/"
    params = mock_get.call_args.kwargs["params"]
    assert params["gsrnamespace"] == 6
    assert params["gsrsearch"] == '"Chickenpox" OR "Varicella"'


def test_wikimedia_commons_rejects_invalid_search_parameters() -> None:
    client = WikimediaCommonsClient()
    with pytest.raises(ValueError, match="search terms"):
        client.search(())
    with pytest.raises(ValueError, match="limit"):
        client.search(("Chickenpox",), limit=0)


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


@pytest.mark.parametrize(
    ("query", "page_size"),
    [("", 1), ("condition", 0), ("condition", 101)],
)
def test_europe_pmc_rejects_invalid_search_parameters(
    query: str, page_size: int
) -> None:
    client = EuropePMCClient()
    with pytest.raises(ValueError):
        client.search(query, page_size=page_size)


def test_europe_pmc_surfaces_request_and_response_errors() -> None:
    client = EuropePMCClient()
    with (
        patch.object(client._session, "get", side_effect=requests.Timeout("timed out")),
        pytest.raises(requests.Timeout, match="timed out"),
    ):
        client.search("impetigo")

    response = MagicMock()
    response.raise_for_status.return_value = None
    response.json.return_value = {"resultList": []}
    with (
        patch.object(client._session, "get", return_value=response),
        pytest.raises(TypeError, match="missing its result list"),
    ):
        client.search("impetigo")


def test_europe_pmc_rejects_nonempty_results_without_valid_records() -> None:
    client = EuropePMCClient()
    response = MagicMock()
    response.raise_for_status.return_value = None
    response.json.return_value = {
        "resultList": {"result": [{"authorString": "Missing title"}]},
    }

    with (
        patch.object(client._session, "get", return_value=response),
        pytest.raises(ValueError, match="no valid publication records"),
    ):
        client.search("impetigo")


@pytest.mark.parametrize("client_type", [EuropePMCClient, PubMedClient])
def test_literature_clients_retry_rate_limits_and_transient_server_errors(
    client_type: type[EuropePMCClient | PubMedClient],
) -> None:
    client = client_type()
    retry = client._session.get_adapter(client.BASE_URL).max_retries
    response = MagicMock()
    response.headers = {"Retry-After": "10"}

    assert retry.total == 2
    assert {429, 500, 502, 503, 504}.issubset(retry.status_forcelist)
    assert retry.respect_retry_after_header is True
    assert retry.get_retry_after(response) == 3


def test_pubmed_rejects_malformed_article_ids() -> None:
    client = PubMedClient()
    response = MagicMock()
    response.raise_for_status.return_value = None
    response.json.return_value = {
        "esearchresult": {"idlist": ["not-a-pmid"]},
    }

    with (
        patch.object(client._session, "get", return_value=response),
        pytest.raises(ValueError, match="invalid article identifiers"),
    ):
        client.search("impetigo")


def test_pubmed_parses_search_results_and_rejects_malformed_article_xml() -> None:
    client = PubMedClient()
    search_response = MagicMock()
    search_response.raise_for_status.return_value = None
    search_response.json.return_value = {"esearchresult": {"idlist": ["12345678"]}}
    article_xml = """\
    <PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>12345678</PMID>
    <Article><ArticleTitle>Impetigo evidence</ArticleTitle>
    <Journal><Title>Clinical Journal</Title><JournalIssue><PubDate><Year>2026</Year>
    </PubDate></JournalIssue></Journal><Abstract><AbstractText>Study abstract.</AbstractText>
    </Abstract></Article></MedlineCitation><PubmedData><ArticleIdList>
    <ArticleId IdType="doi">10.1234/example</ArticleId>
    </ArticleIdList></PubmedData></PubmedArticle></PubmedArticleSet>
    """
    fetch_response = MagicMock()
    fetch_response.raise_for_status.return_value = None
    fetch_response.text = article_xml

    with patch.object(
        client._session,
        "get",
        side_effect=(search_response, fetch_response),
    ):
        papers = client.search("impetigo")
    assert papers[0]["title"] == "Impetigo evidence"
    assert papers[0]["pmid"] == "12345678"
    assert papers[0]["doi"] == "10.1234/example"

    fetch_response.text = "<malformed"
    with (
        patch.object(
            client._session,
            "get",
            side_effect=(search_response, fetch_response),
        ),
        pytest.raises(ValueError, match="malformed article XML"),
    ):
        client.search("impetigo")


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
