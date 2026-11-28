from unittest.mock import patch

from components.map_view import (
    _cached_nws_region_record,
    _fetch_nws_weather_records,
)
from utils.models import EnvironmentalObservation


def test_nws_map_fetches_each_region_and_caches_results() -> None:
    _cached_nws_region_record.clear()
    observation = EnvironmentalObservation(
        id="nws_test",
        source="National Weather Service",
        latitude=35.0,
        longitude=-86.0,
        reporting_area="Test Region",
        value=72.0,
        unit="degrees F",
        quality_notes="Today: Sunny. RH: 45%",
    )

    try:
        with patch(
            "components.map_view.NWSWeatherClient.fetch_observations",
            return_value=[observation],
        ) as fetch_observations:
            records = _fetch_nws_weather_records(("Alabama", "Alaska"))
            repeated_records = _fetch_nws_weather_records(("Alabama", "Alaska"))

        assert fetch_observations.call_count == 2
        assert len(records) == 2
        assert {tuple(record["coordinates"]) for record in records} == {
            tuple(record["coordinates"]) for record in repeated_records
        }
        assert {
            call.kwargs["region_name"]
            for call in fetch_observations.call_args_list
        } == {"Alabama", "Alaska"}
    finally:
        _cached_nws_region_record.clear()
