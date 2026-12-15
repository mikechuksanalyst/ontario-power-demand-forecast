"""Small HTTP helper with retries, shared by every downloader."""

from __future__ import annotations

import logging
import time

import requests

from ontario_demand.config import HTTP_TIMEOUT, USER_AGENT

log = logging.getLogger(__name__)

_session = requests.Session()
_session.headers.update({"User-Agent": USER_AGENT})


def get(url: str, params: dict | None = None, retries: int = 4, backoff: float = 2.0):
    """GET a URL and return the response, retrying on network errors and 5xx/429 codes."""
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            response = _session.get(url, params=params, timeout=HTTP_TIMEOUT)
            if response.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"HTTP {response.status_code}", response=response)
            response.raise_for_status()
            return response
        except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if status is not None and status < 500 and status != 429:
                raise
            last_error = exc
            wait = backoff**attempt
            log.warning("Request to %s failed (%s), attempt %d of %d, waiting %.0fs",
                        url, exc, attempt, retries, wait)
            time.sleep(wait)
    raise RuntimeError(f"Giving up on {url}") from last_error
