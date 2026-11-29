"""Unit tests for live providers and entity fetch integration."""

from unittest.mock import MagicMock

import pytest
import requests

from utils.entities import (
    FetchContext,
    PollutantEntity,
    ProviderRegistry,
)
from utils.models import EnvironmentalObservation, FetchStatus, NodeId
from utils.providers import LiveEnvironmentalDataProvider, LiveLiteratureDataProvider


def test_live_environmental_provider_fetches_records() -> None:
    mock_epa = MagicMock()
    mock_obs = EnvironmentalObservation(
        id="tri_123",
        source="EPA Envirofacts TRI",
        station_or_facility_id="FAC-1",
        latitude=35.5,
        longitude=-86.5,
        reporting_area="Nashville, TN",
        pollutant_or_chemical="Benzene",
        value=None,
        unit="facility release",
    )
    mock_epa.fetch_tri_observations.return_value = [mock_obs]

    provider = LiveEnvironmentalDataProvider(epa_client=mock_epa)
    entity = PollutantEntity(id=NodeId("pollutant_1"), name="Benzene")
    ctx = FetchContext(region="Tennessee")

    res = provider.fetch_for(entity, ctx)
    assert res.status == FetchStatus.OK
    assert len(res.records) == 1
    assert res.records[0].station_or_facility_id == "FAC-1"


def test_live_environmental_provider_does_not_assume_tennessee() -> None:
    mock_epa = MagicMock()
    provider = LiveEnvironmentalDataProvider(epa_client=mock_epa)
    entity = PollutantEntity(id=NodeId("pollutant_1"), name="Benzene")

    results = (
        provider.fetch_for(entity, FetchContext()),
        provider.fetch_for(entity, FetchContext(region="Texas Gulf Coast")),
    )

    assert all(result.status == FetchStatus.UNAVAILABLE for result in results)
    assert all(
        "no state will be assumed" in (result.message or "") for result in results
    )
    mock_epa.fetch_tri_observations.assert_not_called()


def test_live_environmental_provider_does_not_attach_unmatched_facilities() -> None:
    mock_epa = MagicMock()
    mock_epa.fetch_tri_observations.return_value = [
        EnvironmentalObservation(
            id="tri_unrelated",
            source="EPA Envirofacts TRI",
            station_or_facility_id="FAC-1",
            pollutant_or_chemical="Toxic Chemical Release (TRI)",
        )
    ]
    provider = LiveEnvironmentalDataProvider(epa_client=mock_epa)
    entity = PollutantEntity(id=NodeId("pollutant_1"), name="Benzene")

    result = provider.fetch_for(entity, FetchContext(region="Tennessee"))

    assert result.status == FetchStatus.EMPTY
    assert result.records == ()
    assert "No TRI facility records matched" in (result.message or "")


def test_live_literature_provider_caching() -> None:
    mock_pmc = MagicMock()
    mock_pmc.search.return_value = [{"title": "Study A", "pmid": "999"}]

    provider = LiveLiteratureDataProvider(client=mock_pmc)
    res1 = provider.fetch_for_entity("Dermatitis")
    assert len(res1) == 1
    assert res1[0]["pmid"] == "999"

    # Second fetch should hit internal cache without calling API again.
    res2 = provider.fetch_for_entity("Dermatitis")
    assert res2 == res1
    assert mock_pmc.search.call_count == 1


def test_live_literature_provider_does_not_cache_api_failures_as_empty() -> None:
    mock_pmc = MagicMock()
    mock_pmc.search.side_effect = requests.Timeout("timed out")
    provider = LiveLiteratureDataProvider(client=mock_pmc)

    with pytest.raises(requests.Timeout, match="timed out"):
        provider.fetch_for_entity("Impetigo")

    mock_pmc.search.side_effect = None
    mock_pmc.search.return_value = [{"title": "Guideline", "pmid": "123"}]
    assert provider.fetch_for_entity("Impetigo")[0]["title"] == "Guideline"
    assert mock_pmc.search.call_count == 2


def test_pollutant_entity_fetch_with_provider() -> None:
    mock_provider = MagicMock()
    mock_provider.fetch_for.return_value = MagicMock(
        status=FetchStatus.OK, records=(1, 2)
    )

    registry = ProviderRegistry(environmental=mock_provider)
    ctx = FetchContext(providers=registry, region="Tennessee")
    entity = PollutantEntity(id=NodeId("p1"), name="Particulate Matter")

    result = entity.fetch(ctx)
    assert result.status == FetchStatus.OK
    mock_provider.fetch_for.assert_called_once_with(entity, ctx)
