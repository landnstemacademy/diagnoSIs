"""Shared HTTP setup for on-demand public literature lookups."""

from requests import Session
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

TRANSIENT_STATUSES = (429, 500, 502, 503, 504)
RETRY_AFTER_MAX_SECONDS = 3


class CappedRetry(Retry):
    """Keep Retry-After delays bounded across urllib3 versions."""

    def get_retry_after(self, response):
        retry_after = super().get_retry_after(response)
        if retry_after is None:
            return None
        return min(retry_after, RETRY_AFTER_MAX_SECONDS)


def literature_session(user_agent: str) -> Session:
    """Create a GET-only session with bounded retries for transient API failures."""
    retry = CappedRetry(
        total=2,
        connect=2,
        read=2,
        status=2,
        backoff_factor=0.5,
        backoff_max=3,
        status_forcelist=TRANSIENT_STATUSES,
        allowed_methods=frozenset({"GET"}),
        respect_retry_after_header=True,
    )
    session = Session()
    session.headers.update({"User-Agent": user_agent})
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session
