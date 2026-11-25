"""Unit tests for live providers and entity fetch integration."""

from unittest.mock import MagicMock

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


def test_pollutant_entity_fetch_with_provider() -> None:
    mock_provider = MagicMock()
    mock_provider.fetch_for.return_value = MagicMock(status=FetchStatus.OK, records=(1, 2))

    registry = ProviderRegistry(environmental=mock_provider)
    ctx = FetchContext(providers=registry, region="Tennessee")
    entity = PollutantEntity(id=NodeId("p1"), name="Particulate Matter")

    result = entity.fetch(ctx)
    assert result.status == FetchStatus.OK
    mock_provider.fetch_for.assert_called_once_with(entity, ctx)
