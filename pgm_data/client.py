import logging
import time
from collections import deque
from typing import Optional
from urllib.parse import urlparse

import requests
from requests import Response, Session
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from config import (
    INITIAL_BACKOFF_S,
    MAX_RETRIES,
    PLATFORM_URL,
    RANKED_SOLO_QUEUE,
    REGION_URL,
    REQUEST_TIMEOUT_S,
)

logger = logging.getLogger(__name__)

DEFAULT_APP_LIMITS: list[tuple[int, float]] = [(20, 1.0), (100, 120.0)]

APEX_TIERS: dict[str, str] = {
    "MASTER": "masterleagues",
    "GRANDMASTER": "grandmasterleagues",
    "CHALLENGER": "challengerleagues",
}


class ApiKeyError(ValueError):
    pass


class ApiUnavailableError(RuntimeError):
    pass


class RateLimiter:
    SAFETY_MARGIN_S: float = 0.05

    def __init__(self) -> None:
        self._limits: dict[str, list[tuple[int, float]]] = {}
        self._history: dict[str, deque[float]] = {}

    def acquire(self, host: str) -> None:
        limits = self._limits.get(host, DEFAULT_APP_LIMITS)
        history = self._history.setdefault(host, deque())
        longest = max(window for _, window in limits)

        while True:
            now = time.monotonic()
            while history and history[0] <= now - longest:
                history.popleft()

            wait = 0.0
            for count, window in limits:
                in_window = [t for t in history if t > now - window]
                if len(in_window) >= count:
                    oldest = in_window[len(in_window) - count]
                    wait = max(wait, oldest + window - now + self.SAFETY_MARGIN_S)

            if wait <= 0:
                history.append(now)
                return
            time.sleep(wait)

    def update_limits(self, host: str, header_value: Optional[str]) -> None:
        if not header_value:
            return
        try:
            limits = [
                (int(count), float(window))
                for count, window in (part.split(":") for part in header_value.split(","))
            ]
        except ValueError:
            return
        if limits and limits != self._limits.get(host):
            logger.info("Rate limits for %s: %s", host, header_value)
            self._limits[host] = limits


class RiotApiClient:
    def __init__(
        self,
        api_key: str,
        platform_url: str = PLATFORM_URL,
        region_url: str = REGION_URL,
    ) -> None:
        self.api_key: str = api_key
        self.platform_url: str = platform_url
        self.region_url: str = region_url

        self._session: Session = requests.Session()
        self._session.headers.update({"X-Riot-Token": api_key})
        # The Riot edge drops about 3% of connections without answering; retry those at transport level.
        transport_retry = Retry(
            total=3, connect=3, read=3, status=0, other=0,
            backoff_factor=0.2,
            allowed_methods=frozenset({"GET"}),
            raise_on_status=False,
        )
        self._session.mount("https://", HTTPAdapter(max_retries=transport_retry))
        self._rate_limiter = RateLimiter()

    def set_api_key(self, api_key: str) -> None:
        self.api_key = api_key
        self._session.headers.update({"X-Riot-Token": api_key})

    def key_is_valid(self) -> bool:
        url = f"{self.platform_url}/lol/status/v4/platform-data"
        self._rate_limiter.acquire(urlparse(url).netloc)
        try:
            return self._session.get(url, timeout=REQUEST_TIMEOUT_S).status_code == 200
        except requests.exceptions.RequestException:
            return False

    def _request(self, url: str) -> Optional[dict]:
        host: str = urlparse(url).netloc
        backoff: float = INITIAL_BACKOFF_S
        server_error_attempts: int = 0
        network_error_attempts: int = 0

        while True:
            self._rate_limiter.acquire(host)
            try:
                response: Response = self._session.get(url, timeout=REQUEST_TIMEOUT_S)
                payload = response.json() if response.status_code == 200 else None
            except (requests.exceptions.RequestException, ValueError) as exc:
                network_error_attempts += 1
                if network_error_attempts > MAX_RETRIES:
                    raise ApiUnavailableError(f"Network error after {MAX_RETRIES} attempts: {url}")
                logger.warning(
                    "Network error (%s) on %s. Backoff %.1fs (attempt %d/%d).",
                    type(exc).__name__, url, backoff, network_error_attempts, MAX_RETRIES,
                )
                time.sleep(backoff)
                backoff = min(backoff * 2, 60.0)
                continue

            self._log_rate_limit_headers(response)
            self._rate_limiter.update_limits(host, response.headers.get("X-App-Rate-Limit"))

            status: int = response.status_code
            if status == 200:
                return payload

            if status == 429:
                limit_type: str = response.headers.get("X-Rate-Limit-Type", "service")
                retry_after_header: Optional[str] = response.headers.get("Retry-After")
                if retry_after_header is not None:
                    retry_after: float = int(retry_after_header)
                else:
                    retry_after = backoff
                    backoff = min(backoff * 2, 60.0)
                logger.warning("Rate limit reached [type=%s]. Sleeping %gs.", limit_type, retry_after)
                time.sleep(retry_after)
            elif status == 404:
                logger.debug("Not found (404): %s", url)
                return None
            elif status in (401, 403):
                logger.error("Access denied (%d): invalid or expired API key. URL: %s", status, url)
                raise ApiKeyError(f"Invalid or expired Riot API key (HTTP {status}).")
            elif status in (500, 502, 503, 504):
                server_error_attempts += 1
                if server_error_attempts > MAX_RETRIES:
                    raise ApiUnavailableError(
                        f"Server error {status} after {MAX_RETRIES} attempts: {url}"
                    )
                logger.warning(
                    "Server error %d. Backoff %.1fs (attempt %d/%d).",
                    status, backoff, server_error_attempts, MAX_RETRIES,
                )
                time.sleep(backoff)
                backoff = min(backoff * 2, 60.0)
            else:
                logger.error("Unexpected HTTP status %d for %s, giving up.", status, url)
                return None

    def _log_rate_limit_headers(self, response: Response) -> None:
        logger.debug(
            "Rate limits: app %s / %s | method %s / %s",
            response.headers.get("X-App-Rate-Limit-Count", "-"),
            response.headers.get("X-App-Rate-Limit", "-"),
            response.headers.get("X-Method-Rate-Limit-Count", "-"),
            response.headers.get("X-Method-Rate-Limit", "-"),
        )

    def get_match_ids_by_puuid(
        self,
        puuid: str,
        queue: int = RANKED_SOLO_QUEUE,
        count: int = 20,
        start: int = 0,
        start_time: int | None = None,
    ) -> list[str]:
        url = (
            f"{self.region_url}/lol/match/v5/matches/by-puuid/{puuid}/ids"
            f"?queue={queue}&count={count}&start={start}"
        )
        if start_time is not None:
            url += f"&startTime={start_time}"
        result: Optional[list] = self._request(url)
        return result if isinstance(result, list) else []

    def get_match(self, match_id: str) -> Optional[dict]:
        return self._request(f"{self.region_url}/lol/match/v5/matches/{match_id}")

    def get_apex_league(self, tier: str, queue: str = "RANKED_SOLO_5x5") -> list[dict]:
        url = f"{self.platform_url}/lol/league/v4/{APEX_TIERS[tier]}/by-queue/{queue}"
        result: Optional[dict] = self._request(url)
        return result.get("entries", []) if isinstance(result, dict) else []

    def get_champion_masteries(self, puuid: str) -> Optional[list[dict]]:
        result = self._request(f"{self.platform_url}/lol/champion-mastery/v4/champion-masteries/by-puuid/{puuid}")
        return result if isinstance(result, list) else None
