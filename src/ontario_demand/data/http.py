"""Small HTTP helper with retries, shared by every downloader."""

from __future__ import annotations

import logging
import random
import time

import requests

from ontario_demand.config import HTTP_TIMEOUT, USER_AGENT

log = logging.getLogger(__name__)

_session = requests.Session()
_session.headers.update({"User-Agent": USER_AGENT})


def get(url: str, params: dict | None = None, retries: int = 7, backoff: float = 2.0,
        max_wait: float = 120.0):
    """GET a URL and return the response, retrying on network errors and 5xx/429 codes.

    Waits grow exponentially to `max_wait` seconds, with jitter, and honour a Retry-After
    header when the server sends one. Shared CI runners sometimes hit Open-Meteo's rate limit,
    and a patient retry usually gets through.
    """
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
            retry_after = getattr(getattr(exc, "response", None), "headers", {}).get("Retry-After")
            wait = min(max_wait, backoff**attempt) * random.uniform(0.8, 1.2)
            if retry_after and str(retry_after).isdigit():
                wait = min(max_wait, float(retry_after))
            log.warning("Request to %s failed (%s), attempt %d of %d, waiting %.0fs",
                        url, exc, attempt, retries, wait)
            time.sleep(wait)
    raise RuntimeError(f"Giving up on {url}") from last_error
