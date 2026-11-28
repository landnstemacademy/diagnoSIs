from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from duckduckgo_search import DDGS

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class NewsArticle:
    title: str
    url: str
    snippet: str
    date: str
    source: str


class DuckDuckGoClient:
    def __init__(self, timeout: int = 8) -> None:
        self.timeout = timeout

    def search_news(self, query: str, limit: int = 8) -> list[NewsArticle]:
        clean_query = query.strip()
        if not clean_query:
            return []

        try:
            # DDGS raises unpredictable exceptions on upstream rate limits.
            results: list[dict[str, Any]] = DDGS(timeout=self.timeout).news(
                keywords=clean_query,
                max_results=limit,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("DuckDuckGo news lookup failed for '%s': %s", clean_query, exc)
            return []

        articles: list[NewsArticle] = []
        for item in results:
            title = str(item.get("title") or "").strip()
            url = str(item.get("url") or "").strip()
            if not title or not url:
                continue

            articles.append(
                NewsArticle(
                    title=title,
                    url=url,
                    snippet=str(item.get("body") or "").strip(),
                    date=str(item.get("date") or "").strip(),
                    source=str(item.get("source") or "Web News").strip(),
                )
            )
        return articles

    def search_environmental_alerts(
        self,
        region: str,
        terms: list[str] | None = None,
        limit: int = 8,
    ) -> list[NewsArticle]:
        focus_terms = terms or ["water contamination", "air quality advisory", "chemical release"]
        joined_terms = " OR ".join(f'"{term}"' for term in focus_terms[:3])
        query = f"{region} ({joined_terms})"
        return self.search_news(query=query, limit=limit)
