"""Unit tests for DuckDuckGo news and alert client."""

from unittest.mock import MagicMock, patch

from utils.api.duckduckgo import DuckDuckGoClient, NewsArticle


def test_duckduckgo_empty_query() -> None:
    client = DuckDuckGoClient()
    assert client.search_news("") == []
    assert client.search_news("   ") == []


def test_duckduckgo_search_news_success() -> None:
    mock_results = [
        {
            "title": "Industrial chemical spill reported in Tennessee River",
            "url": "https://example.com/news/1",
            "body": "State environmental officials are investigating a spill...",
            "date": "2026-11-20T12:00:00Z",
            "source": "Tennessee News",
        },
        {
            "title": "",  # Empty title should be skipped
            "url": "https://example.com/empty",
            "body": "No title",
        },
    ]

    with patch("utils.api.duckduckgo.DDGS") as mock_ddgs_cls:
        mock_instance = MagicMock()
        mock_instance.news.return_value = mock_results
        mock_ddgs_cls.return_value = mock_instance

        client = DuckDuckGoClient()
        articles = client.search_news("Tennessee contamination", limit=5)

        assert len(articles) == 1
        assert isinstance(articles[0], NewsArticle)
        assert articles[0].title == "Industrial chemical spill reported in Tennessee River"
        assert articles[0].url == "https://example.com/news/1"
        assert articles[0].source == "Tennessee News"
        mock_instance.news.assert_called_once_with(keywords="Tennessee contamination", max_results=5)


def test_duckduckgo_search_news_exception_resilience() -> None:
    with patch("utils.api.duckduckgo.DDGS") as mock_ddgs_cls:
        mock_instance = MagicMock()
        mock_instance.news.side_effect = RuntimeError("Rate limited or network timeout")
        mock_ddgs_cls.return_value = mock_instance

        client = DuckDuckGoClient()
        articles = client.search_news("chemical release")
        assert articles == []


def test_duckduckgo_search_environmental_alerts() -> None:
    with patch.object(DuckDuckGoClient, "search_news", return_value=[]) as mock_search:
        client = DuckDuckGoClient()
        client.search_environmental_alerts("Tennessee", terms=["sulfur dioxide", "impetigo"], limit=4)
        mock_search.assert_called_once()
        query_arg = mock_search.call_args[1]["query"]
        assert "Tennessee" in query_arg
        assert '"sulfur dioxide"' in query_arg
        assert '"impetigo"' in query_arg
