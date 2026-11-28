import logging
import sqlite3
import time
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import quote

import pandas as pd

from pgm_data.client import ApiKeyError, ApiUnavailableError, RiotApiClient
from pgm_data.crawler import UNAVAILABLE_PAUSE_S, wait_for_new_key
from pgm_data.db import get_players_without_mastery_since, insert_mastery_snapshot

logger = logging.getLogger(__name__)

PROGRESS_LOG_EVERY: int = 250


def snapshot_mastery(
    conn: sqlite3.Connection,
    client: RiotApiClient,
    reload_api_key: Callable[[], Optional[str]],
    max_age_hours: float = 20.0,
) -> int:
    cutoff = int((time.time() - max_age_hours * 3600) * 1000)
    todo = get_players_without_mastery_since(conn, cutoff)
    if not todo:
        return 0
    logger.info("Champion mastery snapshot: %d players to fetch", len(todo))
    start = time.monotonic()
    done = 0
    for puuid in todo:
        while True:
            try:
                entries = client.get_champion_masteries(puuid)
                break
            except ApiKeyError:
                wait_for_new_key(client, reload_api_key)
            except ApiUnavailableError as exc:
                logger.warning("%s. Pause %ds.", exc, UNAVAILABLE_PAUSE_S)
                time.sleep(UNAVAILABLE_PAUSE_S)
        insert_mastery_snapshot(conn, puuid, int(time.time() * 1000), entries, "api")
        conn.commit()
        done += 1
        if done % PROGRESS_LOG_EVERY == 0 or done == len(todo):
            rate = done / max(time.monotonic() - start, 1e-9) * 3600
            logger.info("Mastery snapshot: %d/%d players (%.0f/h)", done, len(todo), rate)
    return done


def import_mastery(conn: sqlite3.Connection, other_db: Path) -> int:
    uri = "file:" + quote(Path(other_db).resolve().as_posix(), safe="/:") + "?mode=ro"
    other = sqlite3.connect(uri, uri=True)
    try:
        population = {row[0] for row in conn.execute("SELECT puuid FROM population_players")}
        snapshots = pd.read_sql_query("SELECT puuid, fetched_at, n_champions FROM mastery_snapshots", other)
        snapshots = snapshots[snapshots["puuid"].isin(population)]
        rows = pd.read_sql_query(
            "SELECT puuid, champion_id, points, level, last_play_time FROM champion_mastery", other
        )
    finally:
        other.close()
    rows = rows.merge(snapshots[["puuid", "fetched_at"]], on="puuid")
    conn.executemany(
        "INSERT OR IGNORE INTO mastery_snapshots (puuid, fetched_at, source, n_champions) VALUES (?, ?, 'import', ?)",
        snapshots[["puuid", "fetched_at", "n_champions"]].itertuples(index=False, name=None),
    )
    conn.executemany(
        "INSERT OR IGNORE INTO champion_mastery (puuid, fetched_at, champion_id, points, level, last_play_time) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        rows[["puuid", "fetched_at", "champion_id", "points", "level", "last_play_time"]].itertuples(
            index=False, name=None),
    )
    conn.commit()
    logger.info("Imported the mastery snapshots of %d population players (%d champion rows)",
                len(snapshots), len(rows))
    return len(snapshots)
