"""Search Wikimedia Commons for openly reusable condition reference images."""

from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import urlparse

from utils.api._http import literature_session
from utils.text import plain_text

DEFAULT_TIMEOUT = 10
MAX_RESULTS = 5
_REUSABLE_LICENSE_PREFIXES = (
    "cc0",
    "public domain",
    "pdm",
    "gfdl",
)


@dataclass(frozen=True, slots=True)
class CommonsImage:
    """A Wikimedia Commons image with the attribution needed for display."""

    page_id: int
    title: str
    thumbnail_url: str
    page_url: str
    creator: str | None
    license_name: str
    license_url: str | None


def _metadata_value(metadata: object, key: str) -> str | None:
    if not isinstance(metadata, dict):
        return None
    field = metadata.get(key)
    if not isinstance(field, dict):
        return None
    value = field.get("value")
    return plain_text(value) if isinstance(value, str) and value.strip() else None


def _https_url(value: object, allowed_hosts: frozenset[str]) -> str | None:
    if not isinstance(value, str):
        return None
    parsed = urlparse(value)
    if (
        parsed.scheme != "https"
        or parsed.hostname not in allowed_hosts
        or not parsed.path
    ):
        return None
    return value


def _is_reusable_license(name: str) -> bool:
    normalized = name.casefold().strip()
    return normalized.startswith(("cc by ", "cc by-sa ", *_REUSABLE_LICENSE_PREFIXES))


class WikimediaCommonsClient:
    """Fetches a few license-checked image references from Wikimedia Commons."""

    BASE_URL = "https://commons.wikimedia.org/w/api.php"

    def __init__(self, timeout: int = DEFAULT_TIMEOUT) -> None:
        self.timeout = timeout
        self._session = literature_session(
            "RegionalCaseEvidenceDashboard/1.0 (Wikimedia Commons reference lookup)"
        )

    def search(
        self, search_terms: tuple[str, ...], limit: int = 3
    ) -> tuple[CommonsImage, ...]:
        terms = tuple(term.strip() for term in search_terms if term.strip())
        if not terms:
            raise ValueError("Wikimedia Commons search terms must not be empty.")
        if not 1 <= limit <= MAX_RESULTS:
            raise ValueError(
                f"Wikimedia Commons limit must be between 1 and {MAX_RESULTS}."
            )

        query = " OR ".join(f'"{term}"' for term in terms[:3])
        response = self._session.get(
            self.BASE_URL,
            params={
                "action": "query",
                "format": "json",
                "formatversion": 2,
                "generator": "search",
                "gsrnamespace": 6,
                "gsrlimit": limit,
                "gsrsearch": query,
                "prop": "imageinfo",
                "iiprop": "url|mime|extmetadata",
                "iiurlwidth": 360,
            },
            timeout=self.timeout,
        )
        response.raise_for_status()
        try:
            payload = response.json()
        except ValueError as error:
            raise ValueError("Wikimedia Commons returned invalid JSON.") from error
        if not isinstance(payload, dict):
            raise TypeError("Wikimedia Commons returned an invalid response object.")

        query_data = payload.get("query", {})
        pages = query_data.get("pages", []) if isinstance(query_data, dict) else []
        if not isinstance(pages, list):
            raise TypeError("Wikimedia Commons response contains invalid image pages.")

        images: list[CommonsImage] = []
        for page in pages:
            if not isinstance(page, dict):
                continue
            image_info_list = page.get("imageinfo")
            if not isinstance(image_info_list, list) or not image_info_list:
                continue
            image_info = image_info_list[0]
            if not isinstance(image_info, dict):
                continue
            mime = image_info.get("mime")
            if not isinstance(mime, str) or not mime.startswith("image/"):
                continue
            metadata = image_info.get("extmetadata")
            license_name = _metadata_value(metadata, "LicenseShortName")
            if not license_name or not _is_reusable_license(license_name):
                continue
            thumbnail_url = _https_url(
                image_info.get("thumburl"),
                frozenset({"upload.wikimedia.org"}),
            )
            page_url = _https_url(
                image_info.get("descriptionurl"),
                frozenset({"commons.wikimedia.org"}),
            )
            title = page.get("title")
            page_id = page.get("pageid")
            if (
                not thumbnail_url
                or not page_url
                or not isinstance(title, str)
                or not isinstance(page_id, int)
            ):
                continue
            license_url = _https_url(
                _metadata_value(metadata, "LicenseUrl"),
                frozenset({"creativecommons.org", "www.gnu.org"}),
            )
            images.append(
                CommonsImage(
                    page_id=page_id,
                    title=plain_text(title.removeprefix("File:")),
                    thumbnail_url=thumbnail_url,
                    page_url=page_url,
                    creator=_metadata_value(metadata, "Artist"),
                    license_name=license_name,
                    license_url=license_url,
                )
            )
            if len(images) == limit:
                break
        return tuple(images)
