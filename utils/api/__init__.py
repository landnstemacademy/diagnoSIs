"""Public API clients for environmental, epidemiological, and literature data."""

from utils.api.cdc import CDCSocrataClient
from utils.api.duckduckgo import DuckDuckGoClient, NewsArticle
from utils.api.epa import EPAEnvirofactsClient
from utils.api.europe_pmc import EuropePMCClient
from utils.api.nws import NWSWeatherClient
from utils.api.pubmed import PubMedClient

__all__ = [
    "CDCSocrataClient",
    "DuckDuckGoClient",
    "EPAEnvirofactsClient",
    "EuropePMCClient",
    "NWSWeatherClient",
    "NewsArticle",
    "PubMedClient",
]
