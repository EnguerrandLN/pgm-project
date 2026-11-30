import logging
import sqlite3
import time
from typing import Callable, Optional

from config import RANKED_SOLO_QUEUE
from pgm_data.client import APEX_TIERS, ApiKeyError, ApiUnavailableError, RiotApiClient
from pgm_data.db import (
    enroll_population_players,
    get_last_snapshot_date,
    get_match_count,
    get_next_population_player,
    get_population_stats,
    insert_ladder_snapshot,
    insert_match,
    mark_population_player_synced,
    match_exists,
)

logger = logging.getLogger(__name__)

KEY_POLL_INTERVAL_S: int = 60
SAME_KEY_CHECK_S: int = 300
UNAVAILABLE_PAUSE_S: int = 60
PROGRESS_LOG_EVERY: int = 100


class PopulationCrawler:
    # Match-V5 filters startTime on the game start, so a game running during a sync only shows up at the next one.
    GAME_OVERLAP_S: int = 2 * 3600
    MATCHLIST_PAGE_SIZE: int = 100
    IDLE_SLEEP_S: int = 300

    def __init__(
        self,
        conn: sqlite3.Connection,
        client: RiotApiClient,
        since: int,
        resync_interval_s: int,
        reload_api_key: Callable[[], Optional[str]],
        tiers: tuple[str, ...] = tuple(APEX_TIERS),
        periodic_task: Optional[Callable[[], None]] = None,
        periodic_every_s: int = 3600,
    ) -> None:
        self.conn = conn
        self.client = client
        self.since = since
        self.resync_interval_s = resync_interval_s
        self.reload_api_key = reload_api_key
        self.tiers = tiers
        self.periodic_task = periodic_task
        self.periodic_every_s = periodic_every_s
        self._last_periodic: float = float("-inf")

        self._match_count: int = 0
        self._session_new: int = 0
        self._session_start: float = time.monotonic()

    def run(self, max_matches: int = 0) -> None:
        self._match_count = get_match_count(self.conn)
        logger.info(
            "Start | %d matches in database | target: %s | population %s since %s",
            self._match_count,
            max_matches or "none",
            "+".join(self.tiers),
            _utc_date(self.since),
        )
        try:
            while not max_matches or self._match_count < max_matches:
                try:
                    self._step(max_matches)
                except ApiKeyError:
                    self._wait_for_new_key()
                except ApiUnavailableError as exc:
                    logger.warning("%s Retrying in %ds.", exc, UNAVAILABLE_PAUSE_S)
                    time.sleep(UNAVAILABLE_PAUSE_S)
            logger.info("Target reached: %d matches in database.", self._match_count)
        except KeyboardInterrupt:
            logger.info("Interrupted by user, stopping cleanly.")
        finally:
            self._log_progress(final=True)

    def _step(self, max_matches: int) -> None:
        now: int = int(time.time())
        if get_last_snapshot_date(self.conn) != _utc_date(now):
            self._snapshot_population(now)
            return
        if self.periodic_task is not None and now - self._last_periodic >= self.periodic_every_s:
            self._last_periodic = now
            self.periodic_task()

        player = get_next_population_player(self.conn, synced_before=now - self.resync_interval_s)
        if player is None:
            logger.info("Population up to date, next check in %ds.", self.IDLE_SLEEP_S)
            time.sleep(self.IDLE_SLEEP_S)
            return

        self._sync_player(player, max_matches)

    def _sync_player(self, player: sqlite3.Row, max_matches: int) -> None:
        started_at: int = int(time.time())
        match_ids: list[str] = self._match_ids_since(player["puuid"], player["synced_until"])

        for match_id in reversed(match_ids):
            if max_matches and self._match_count >= max_matches:
                return
            try:
                if self._fetch_match(match_id):
                    self._on_new_match()
            except (ApiKeyError, ApiUnavailableError):
                raise
            except Exception as exc:
                logger.error("Error on match %s: %s", match_id, exc, exc_info=True)

        # synced_until only moves once the whole history is stored, so sequences never have gaps.
        mark_population_player_synced(
            self.conn,
            player["puuid"],
            synced_until=max(player["synced_until"], started_at - self.GAME_OVERLAP_S),
            synced_at=started_at,
        )
        self.conn.commit()

    def _match_ids_since(self, puuid: str, start_time: int) -> list[str]:
        match_ids: list[str] = []
        while True:
            page: list[str] = self.client.get_match_ids_by_puuid(
                puuid=puuid,
                count=self.MATCHLIST_PAGE_SIZE,
                start=len(match_ids),
                start_time=start_time,
            )
            match_ids += page
            if len(page) < self.MATCHLIST_PAGE_SIZE:
                return match_ids

    def _fetch_match(self, match_id: str) -> bool:
        if match_exists(self.conn, match_id):
            return False
        match_data: Optional[dict] = self.client.get_match(match_id)
        if match_data is None:
            logger.warning("Match %s not found (404): gap in the sequence.", match_id)
            return False
        if match_data.get("info", {}).get("queueId") != RANKED_SOLO_QUEUE:
            return False
        insert_match(self.conn, match_data)
        self.conn.commit()
        return True

    def _snapshot_population(self, now: int) -> None:
        logger.info("Daily snapshot of the %s ladder...", "+".join(self.tiers))
        snapshot: list[dict] = []
        for tier in self.tiers:
            for entry in self.client.get_apex_league(tier):
                if not entry.get("puuid"):
                    continue
                snapshot.append({
                    "puuid": entry["puuid"],
                    "tier": tier,
                    "division": entry.get("rank", "I"),
                    "league_points": entry.get("leaguePoints"),
                    "wins": entry.get("wins"),
                    "losses": entry.get("losses"),
                    "hot_streak": int(bool(entry.get("hotStreak"))),
                    "veteran": int(bool(entry.get("veteran"))),
                    "fresh_blood": int(bool(entry.get("freshBlood"))),
                })

        if not snapshot:
            raise ApiUnavailableError("Empty apex ladder or entries without puuid.")

        insert_ladder_snapshot(self.conn, _utc_date(now), snapshot)
        enrolled: int = enroll_population_players(self.conn, snapshot, enrolled_at=now, since=self.since)
        self.conn.commit()
        logger.info("Ladder: %d players, %d new in the population.", len(snapshot), enrolled)

    def _wait_for_new_key(self) -> None:
        wait_for_new_key(self.client, self.reload_api_key)

    def _on_new_match(self) -> None:
        self._match_count += 1
        self._session_new += 1
        if self._session_new % PROGRESS_LOG_EVERY == 0:
            self._log_progress()

    def _log_progress(self, final: bool = False) -> None:
        hours: float = max((time.monotonic() - self._session_start) / 3600, 1e-9)
        stats: dict[str, int] = get_population_stats(self.conn)
        logger.info(
            "%s%d matches in database | +%d this session (%.0f/h) | population: %d players, %d never synced",
            "FINAL: " if final else "",
            self._match_count,
            self._session_new,
            self._session_new / hours,
            stats["total"],
            stats["never"],
        )


def wait_for_new_key(client: RiotApiClient, reload_api_key: Callable[[], Optional[str]]) -> None:
    logger.warning(
        "API key rejected (expired?). Crawler paused: create a new key on "
        "https://developer.riotgames.com and paste it in .env (RIOT_API_KEY=...). "
        "It resumes within %ds after the update.",
        KEY_POLL_INTERVAL_S,
    )
    rejected_key: str = client.api_key
    waited: int = 0
    while True:
        time.sleep(KEY_POLL_INTERVAL_S)
        waited += KEY_POLL_INTERVAL_S
        new_key: Optional[str] = reload_api_key()
        if new_key and new_key != rejected_key:
            client.set_api_key(new_key)
            logger.info("New API key detected, resuming.")
            return
        if waited % SAME_KEY_CHECK_S == 0 and client.key_is_valid():
            logger.info("The API key is accepted again, resuming.")
            return


def _utc_date(epoch_s: int) -> str:
    return time.strftime("%Y-%m-%d", time.gmtime(epoch_s))
