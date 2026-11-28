import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd

ROLES = ("TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY")
LADDER_TIERS = ("MASTER", "GRANDMASTER", "CHALLENGER")
SIGN = np.array([1.0] * 5 + [-1.0] * 5)
MS_PER_HOUR = 3_600_000.0
MS_PER_DAY = 86_400_000


@dataclass
class Games:

    time: np.ndarray
    y: np.ndarray
    player: np.ndarray
    champ: np.ndarray
    lp: np.ndarray
    n_players: int
    n_champs: int
    player_ids: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=object))
    champ_ids: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))

    def __len__(self) -> int:
        return len(self.y)


def _columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}


def _tables(conn: sqlite3.Connection) -> set[str]:
    return {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}


def load_games(db_path, since_ms=None, until_ms=None, queue: int = 420) -> Games:
    uri = "file:" + quote(Path(db_path).resolve().as_posix(), safe="/:") + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        cols = _columns(conn, "matches")
        t = "COALESCE(m.game_start, m.game_creation)" if "game_start" in cols else "m.game_creation"
        where = ["COALESCE(m.ended_early, 0) = 0", "m.winning_team IN (100, 200)"]
        params: list = []
        if queue is not None and "queue_id" in cols:
            where.append("m.queue_id = ?")
            params.append(queue)
        if since_ms is not None:
            where.append(f"{t} >= ?")
            params.append(int(since_ms))
        if until_ms is not None:
            where.append(f"{t} < ?")
            params.append(int(until_ms))
        df = pd.read_sql_query(
            f"SELECT m.match_id, {t} AS t, m.winning_team, p.puuid, p.team_id, p.position, p.champion_id "
            f"FROM matches m JOIN participants p ON p.match_id = m.match_id WHERE {' AND '.join(where)}",
            conn,
            params=params,
        )
        ladder = None
        if "ladder_snapshots" in _tables(conn):
            ladder = pd.read_sql_query(
                "SELECT snapshot_date, puuid, tier, league_points FROM ladder_snapshots", conn
            )
    finally:
        conn.close()
    return build_games(df, ladder)


def build_games(df: pd.DataFrame, ladder: pd.DataFrame | None = None) -> Games:
    df = df[df["position"].isin(ROLES) & df["team_id"].isin((100, 200))].copy()
    role = df["position"].map({r: i for i, r in enumerate(ROLES)}).astype(np.int64)
    df["slot"] = (df["team_id"] == 200).astype(np.int64) * 5 + role
    grp = df.groupby("match_id")["slot"]
    df = df[grp.transform("size").eq(10) & grp.transform("nunique").eq(10)]
    df = df.sort_values(["t", "match_id", "slot"], kind="stable").reset_index(drop=True)

    n = len(df) // 10
    player_codes, player_ids = pd.factorize(df["puuid"])
    champ_codes, champ_ids = pd.factorize(df["champion_id"])
    head = df.iloc[::10]
    if ladder is not None and len(ladder):
        lp = _ladder_lp(df, ladder).reshape(n, 10)
    else:
        lp = np.full((n, 10), np.nan)
    return Games(
        time=head["t"].to_numpy(np.float64) / MS_PER_HOUR,
        y=(head["winning_team"].to_numpy() == 100).astype(np.int8),
        player=player_codes.reshape(n, 10).astype(np.int64),
        champ=champ_codes.reshape(n, 10).astype(np.int64),
        lp=lp,
        n_players=len(player_ids),
        n_champs=len(champ_ids),
        player_ids=np.asarray(player_ids),
        champ_ids=np.asarray(champ_ids),
    )


def _ladder_lp(df: pd.DataFrame, ladder: pd.DataFrame, max_age_days: int = 7) -> np.ndarray:
    lad = ladder[ladder["tier"].isin(LADDER_TIERS)].dropna(subset=["league_points"])
    lad = pd.DataFrame({
        "day": pd.to_datetime(lad["snapshot_date"]).to_numpy().astype("datetime64[D]").astype(np.int64),
        "puuid": lad["puuid"].to_numpy(),
        "lp": lad["league_points"].to_numpy(np.float64),
    }).sort_values("day")
    left = pd.DataFrame({
        "pos": np.arange(len(df)),
        "puuid": df["puuid"].to_numpy(),
        "day": df["t"].to_numpy(np.int64) // MS_PER_DAY - 1,
    }).sort_values("day")
    merged = pd.merge_asof(left, lad, on="day", by="puuid", direction="backward", tolerance=max_age_days)
    out = np.full(len(df), np.nan)
    out[merged["pos"].to_numpy()] = merged["lp"].to_numpy(np.float64)
    return out


def time_split(g: Games, warmup: float = 0.3, test: float = 0.2) -> dict[str, np.ndarray]:
    n = len(g)
    idx = np.arange(n)
    a, b = int(n * warmup), int(n * (1 - test))
    return {"warmup": idx < a, "train": (idx >= a) & (idx < b), "test": idx >= b}
