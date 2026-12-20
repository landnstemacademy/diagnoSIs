"""Public clients for environmental, epidemiological, and literature APIs."""

from importlib import import_module

_EXPORTS = {
    "CDCSocrataClient": "utils.api.cdc",
    "DuckDuckGoClient": "utils.api.duckduckgo",
    "EPAEnvirofactsClient": "utils.api.epa",
    "EuropePMCClient": "utils.api.europe_pmc",
    "NWSWeatherClient": "utils.api.nws",
    "NewsArticle": "utils.api.duckduckgo",
    "PubMedClient": "utils.api.pubmed",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name), name)
    globals()[name] = value
    return value
