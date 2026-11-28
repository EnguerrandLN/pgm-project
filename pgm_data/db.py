import json
import sqlite3
import zlib
from pathlib import Path
from typing import Optional

_SCHEMA: str = """
CREATE TABLE IF NOT EXISTS population_players (
    puuid           TEXT    PRIMARY KEY,
    tier            TEXT    NOT NULL,
    division        TEXT,
    enrolled_at     INTEGER NOT NULL,
    synced_until    INTEGER NOT NULL,
    last_synced_at  INTEGER
);

CREATE TABLE IF NOT EXISTS ladder_snapshots (
    snapshot_date   TEXT    NOT NULL,
    puuid           TEXT    NOT NULL,
    tier            TEXT    NOT NULL,
    league_points   INTEGER,
    wins            INTEGER,
    losses          INTEGER,
    hot_streak      INTEGER,
    veteran         INTEGER,
    fresh_blood     INTEGER,
    PRIMARY KEY (snapshot_date, puuid)
);

CREATE TABLE IF NOT EXISTS matches (
    match_id        TEXT    PRIMARY KEY,
    game_creation   INTEGER,
    game_start      INTEGER,
    game_end        INTEGER,
    game_duration   INTEGER,
    game_version    TEXT,
    patch           TEXT,
    winning_team    INTEGER,
    ended_early     INTEGER,
    surrendered     INTEGER
);

CREATE TABLE IF NOT EXISTS participants (
    match_id                        TEXT    NOT NULL,
    puuid                           TEXT    NOT NULL,
    team_id                         INTEGER NOT NULL,
    position                        TEXT,
    champion_id                     INTEGER NOT NULL,
    champion_name                   TEXT,
    win                             INTEGER NOT NULL,
    summoner_level                  INTEGER,
    kills                           INTEGER,
    deaths                          INTEGER,
    assists                         INTEGER,
    gold_earned                     INTEGER,
    total_minions_killed            INTEGER,
    neutral_minions_killed          INTEGER,
    total_damage_dealt_to_champions INTEGER,
    total_damage_taken              INTEGER,
    vision_score                    INTEGER,
    champ_level                     INTEGER,
    time_played                     INTEGER,
    team_early_surrendered          INTEGER,
    items                           TEXT,
    PRIMARY KEY (match_id, puuid),
    FOREIGN KEY (match_id) REFERENCES matches(match_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS bans (
    match_id        TEXT    NOT NULL,
    team_id         INTEGER NOT NULL,
    pick_turn       INTEGER NOT NULL,
    champion_id     INTEGER NOT NULL,
    PRIMARY KEY (match_id, team_id, pick_turn),
    FOREIGN KEY (match_id) REFERENCES matches(match_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS raw_matches (
    match_id        TEXT    PRIMARY KEY,
    json_zlib       BLOB    NOT NULL,
    FOREIGN KEY (match_id) REFERENCES matches(match_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS mastery_snapshots (
    puuid           TEXT    NOT NULL,
    fetched_at      INTEGER NOT NULL,
    source          TEXT    NOT NULL,
    n_champions     INTEGER,
    json_zlib       BLOB,
    PRIMARY KEY (puuid, fetched_at)
);

CREATE TABLE IF NOT EXISTS champion_mastery (
    puuid           TEXT    NOT NULL,
    fetched_at      INTEGER NOT NULL,
    champion_id     INTEGER NOT NULL,
    points          INTEGER NOT NULL,
    level           INTEGER,
    last_play_time  INTEGER,
    PRIMARY KEY (puuid, fetched_at, champion_id)
);

CREATE INDEX IF NOT EXISTS idx_participants_puuid ON participants(puuid);
CREATE INDEX IF NOT EXISTS idx_matches_start      ON matches(game_start);
CREATE INDEX IF NOT EXISTS idx_population_next    ON population_players(last_synced_at);
"""


def connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA synchronous = NORMAL;")
    conn.executescript(_SCHEMA)
    conn.commit()
    return conn


def match_exists(conn: sqlite3.Connection, match_id: str) -> bool:
    return conn.execute("SELECT 1 FROM matches WHERE match_id = ?", (match_id,)).fetchone() is not None


def insert_match(conn: sqlite3.Connection, match_data: dict) -> None:
    match_id: str = match_data["metadata"]["matchId"]
    info: dict = match_data["info"]
    players: list[dict] = info.get("participants", [])
    version: str = info.get("gameVersion") or ""

    conn.execute(
        """
        INSERT OR IGNORE INTO matches
            (match_id, game_creation, game_start, game_end, game_duration, game_version, patch,
             winning_team, ended_early, surrendered)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            match_id,
            info.get("gameCreation"),
            info.get("gameStartTimestamp"),
            info.get("gameEndTimestamp"),
            info.get("gameDuration"),
            version,
            ".".join(version.split(".")[:2]) or None,
            next((t["teamId"] for t in info.get("teams", []) if t.get("win")), None),
            int(any(p.get("gameEndedInEarlySurrender") for p in players)),
            int(any(p.get("gameEndedInSurrender") for p in players)),
        ),
    )
    conn.executemany(
        """
        INSERT OR IGNORE INTO participants (
            match_id, puuid, team_id, position, champion_id, champion_name, win, summoner_level,
            kills, deaths, assists, gold_earned, total_minions_killed, neutral_minions_killed,
            total_damage_dealt_to_champions, total_damage_taken, vision_score,
            champ_level, time_played, team_early_surrendered, items
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                match_id,
                p.get("puuid"),
                p.get("teamId"),
                p.get("teamPosition") or None,
                p.get("championId"),
                p.get("championName"),
                int(bool(p.get("win"))),
                p.get("summonerLevel"),
                p.get("kills"),
                p.get("deaths"),
                p.get("assists"),
                p.get("goldEarned"),
                p.get("totalMinionsKilled"),
                p.get("neutralMinionsKilled"),
                p.get("totalDamageDealtToChampions"),
                p.get("totalDamageTaken"),
                p.get("visionScore"),
                p.get("champLevel"),
                p.get("timePlayed"),
                int(bool(p.get("teamEarlySurrendered"))),
                json.dumps([p.get(f"item{i}", 0) for i in range(7)]),
            )
            for p in players
        ],
    )
    conn.executemany(
        "INSERT OR IGNORE INTO bans (match_id, team_id, pick_turn, champion_id) VALUES (?, ?, ?, ?)",
        [
            (match_id, team["teamId"], ban["pickTurn"], ban["championId"])
            for team in info.get("teams", [])
            for ban in team.get("bans", [])
        ],
    )
    conn.execute(
        "INSERT OR IGNORE INTO raw_matches (match_id, json_zlib) VALUES (?, ?)",
        (match_id, zlib.compress(json.dumps(match_data, separators=(",", ":")).encode(), 6)),
    )


def get_match_count(conn: sqlite3.Connection) -> int:
    return conn.execute("SELECT COUNT(*) FROM matches").fetchone()[0]


def get_last_snapshot_date(conn: sqlite3.Connection) -> Optional[str]:
    return conn.execute("SELECT MAX(snapshot_date) FROM ladder_snapshots").fetchone()[0]


def insert_ladder_snapshot(conn: sqlite3.Connection, snapshot_date: str, entries: list[dict]) -> None:
    conn.executemany(
        """
        INSERT OR IGNORE INTO ladder_snapshots
            (snapshot_date, puuid, tier, league_points, wins, losses, hot_streak, veteran, fresh_blood)
        VALUES (:snapshot_date, :puuid, :tier, :league_points, :wins, :losses,
                :hot_streak, :veteran, :fresh_blood)
        """,
        [{**e, "snapshot_date": snapshot_date} for e in entries],
    )


def enroll_population_players(
    conn: sqlite3.Connection, players: list[dict], enrolled_at: int, since: int
) -> int:
    before: int = conn.execute("SELECT COUNT(*) FROM population_players").fetchone()[0]
    conn.executemany(
        """
        INSERT INTO population_players (puuid, tier, division, enrolled_at, synced_until)
        VALUES (:puuid, :tier, :division, :enrolled_at, :since)
        ON CONFLICT(puuid) DO UPDATE SET
            tier     = excluded.tier,
            division = excluded.division
        """,
        [{**p, "enrolled_at": enrolled_at, "since": since} for p in players],
    )
    return conn.execute("SELECT COUNT(*) FROM population_players").fetchone()[0] - before


def get_next_population_player(conn: sqlite3.Connection, synced_before: int) -> Optional[sqlite3.Row]:
    return conn.execute(
        """
        SELECT puuid, tier, synced_until FROM population_players
        WHERE last_synced_at IS NULL OR last_synced_at < ?
        ORDER BY last_synced_at IS NOT NULL, last_synced_at
        LIMIT 1
        """,
        (synced_before,),
    ).fetchone()


def mark_population_player_synced(
    conn: sqlite3.Connection, puuid: str, synced_until: int, synced_at: int
) -> None:
    conn.execute(
        "UPDATE population_players SET synced_until = ?, last_synced_at = ? WHERE puuid = ?",
        (synced_until, synced_at, puuid),
    )


def get_population_stats(conn: sqlite3.Connection) -> dict[str, int]:
    row = conn.execute(
        "SELECT COUNT(*) AS total, COUNT(last_synced_at) AS synced FROM population_players"
    ).fetchone()
    return {"total": row["total"], "synced": row["synced"], "never": row["total"] - row["synced"]}


def insert_mastery_snapshot(
    conn: sqlite3.Connection, puuid: str, fetched_at: int, entries: Optional[list[dict]], source: str
) -> None:
    raw = None if entries is None else zlib.compress(json.dumps(entries, separators=(",", ":")).encode(), 6)
    conn.execute(
        "INSERT OR IGNORE INTO mastery_snapshots (puuid, fetched_at, source, n_champions, json_zlib) "
        "VALUES (?, ?, ?, ?, ?)",
        (puuid, fetched_at, source, None if entries is None else len(entries), raw),
    )
    conn.executemany(
        "INSERT OR IGNORE INTO champion_mastery (puuid, fetched_at, champion_id, points, level, last_play_time) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        [
            (puuid, fetched_at, e["championId"], e.get("championPoints", 0), e.get("championLevel"),
             e.get("lastPlayTime"))
            for e in entries or []
        ],
    )


def get_players_without_mastery_since(conn: sqlite3.Connection, since_ms: int) -> list[str]:
    return [
        row[0]
        for row in conn.execute(
            """
            SELECT p.puuid FROM population_players p
            WHERE NOT EXISTS (
                SELECT 1 FROM mastery_snapshots s WHERE s.puuid = p.puuid AND s.fetched_at >= ?
            )
            ORDER BY p.puuid
            """,
            (since_ms,),
        )
    ]
