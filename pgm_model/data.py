import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
from numba import njit


ROLES = ("TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY")
LADDER_TIERS = ("MASTER", "GRANDMASTER", "CHALLENGER")
SIGN = np.array([1.0] * 5 + [-1.0] * 5)
MS_PER_HOUR = 3_600_000.0
MS_PER_DAY = 86_400_000
MASTERY_EDGES = (1, 5, 20)
MASTERY_LABELS = ("0 games", "1-4 games", "5-19 games", "20+ games")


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
    lp_new: np.ndarray | None = None
    complete: np.ndarray | None = None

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
        synced = None
        tables = _tables(conn)
        if "ladder_snapshots" in tables:
            ladder = pd.read_sql_query(
                "SELECT snapshot_date, puuid, tier, league_points FROM ladder_snapshots", conn
            )
        if "population_players" in tables:
            synced = pd.read_sql_query("SELECT puuid, synced_until FROM population_players", conn)
    finally:
        conn.close()
    g = build_games(df, ladder)
    if synced is not None:
        until = pd.Series(synced["synced_until"].to_numpy(np.float64) * 1000.0, index=synced["puuid"])
        lim = until.reindex(g.player_ids).to_numpy()[g.player] / MS_PER_HOUR
        g.complete = np.nan_to_num(lim, nan=-np.inf) > g.time[:, None]
    return g


def db_summary(db_path) -> dict:
    uri = "file:" + quote(Path(db_path).resolve().as_posix(), safe="/:") + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        q = lambda sql: conn.execute(sql).fetchone()
        tables = _tables(conn)
        out = {"matches_stored": q("SELECT COUNT(*) FROM matches")[0],
               "remakes_excluded": q("SELECT COALESCE(SUM(ended_early), 0) FROM matches")[0]}
        if "population_players" in tables:
            n, done = q("SELECT COUNT(*), SUM(last_synced_at IS NOT NULL) FROM population_players")
            out["population_players"] = n
            out["population_players_synced"] = done or 0
        if "ladder_snapshots" in tables:
            out["ladder_snapshot_days"] = q("SELECT COUNT(DISTINCT snapshot_date) FROM ladder_snapshots")[0]
            out["first_ladder_snapshot"] = q("SELECT MIN(snapshot_date) FROM ladder_snapshots")[0]
        return out
    finally:
        conn.close()


def first_use(player: np.ndarray, key: np.ndarray, valid: np.ndarray) -> np.ndarray:
    v = valid.ravel()
    flat = pd.DataFrame({"p": player.ravel()[v], "k": key.ravel()[v]})
    out = np.zeros(v.size, dtype=bool)
    out[np.flatnonzero(v)] = ~flat.duplicated().to_numpy()
    return out.reshape(player.shape)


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
        lp, snap = (x.reshape(n, 10) for x in _ladder_lp(df, ladder))
        lp_new = first_use(player_codes.reshape(n, 10), snap, np.isfinite(lp))
    else:
        lp = np.full((n, 10), np.nan)
        lp_new = np.zeros((n, 10), dtype=bool)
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
        lp_new=lp_new,
    )


def _ladder_lp(df: pd.DataFrame, ladder: pd.DataFrame, max_age_days: int = 7) -> tuple[np.ndarray, np.ndarray]:
    lad = ladder[ladder["tier"].isin(LADDER_TIERS)].dropna(subset=["league_points"])
    lad = pd.DataFrame({
        "day": pd.to_datetime(lad["snapshot_date"]).to_numpy().astype("datetime64[D]").astype(np.int64),
        "puuid": lad["puuid"].to_numpy(),
        "lp": lad["league_points"].to_numpy(np.float64),
    }).sort_values("day")
    lad["snap"] = lad["day"].astype(np.float64)
    left = pd.DataFrame({
        "pos": np.arange(len(df)),
        "puuid": df["puuid"].to_numpy(),
        "day": df["t"].to_numpy(np.int64) // MS_PER_DAY - 1,
    }).sort_values("day")
    merged = pd.merge_asof(left, lad, on="day", by="puuid", direction="backward", tolerance=max_age_days)
    out = np.full(len(df), np.nan)
    snap = np.full(len(df), np.nan)
    out[merged["pos"].to_numpy()] = merged["lp"].to_numpy(np.float64)
    snap[merged["pos"].to_numpy()] = merged["snap"].to_numpy(np.float64)
    return out, snap


def time_split(g: Games, warmup: float = 0.3, test: float = 0.2) -> dict[str, np.ndarray]:
    n = len(g)
    idx = np.arange(n)
    a, b = int(n * warmup), int(n * (1 - test))
    return {"warmup": idx < a, "train": (idx >= a) & (idx < b), "test": idx >= b}


@dataclass
class History:

    prev_res: np.ndarray
    gap: np.ndarray
    streak: np.ndarray
    n_games: np.ndarray
    wins: np.ndarray
    n_champ: np.ndarray


@njit(cache=True)
def _history(player, y, time, n_players):
    n = player.shape[0]
    prev_res = np.full((n, 10), -1, np.int64)
    gap = np.full((n, 10), np.inf)
    streak = np.zeros((n, 10), np.int64)
    n_games = np.zeros((n, 10), np.int64)
    wins = np.zeros((n, 10), np.int64)
    last_t = np.zeros(n_players)
    last_r = np.full(n_players, -1, np.int64)
    cur_streak = np.zeros(n_players, np.int64)
    cnt = np.zeros(n_players, np.int64)
    wcnt = np.zeros(n_players, np.int64)
    for g in range(n):
        for s in range(10):
            i = player[g, s]
            prev_res[g, s] = last_r[i]
            if cnt[i] > 0:
                gap[g, s] = time[g] - last_t[i]
            streak[g, s] = cur_streak[i]
            n_games[g, s] = cnt[i]
            wins[g, s] = wcnt[i]
        for s in range(10):
            i = player[g, s]
            won = y[g] if s < 5 else 1 - y[g]
            last_r[i] = won
            last_t[i] = time[g]
            cnt[i] += 1
            wcnt[i] += won
            cur_streak[i] = 0 if won == 1 else cur_streak[i] + 1
    return prev_res, gap, streak, n_games, wins


def compute_history(g: Games) -> History:
    prev_res, gap, streak, n_games, wins = _history(
        g.player, g.y.astype(np.int64), g.time, g.n_players
    )
    flat = pd.DataFrame({"p": g.player.ravel(), "c": g.champ.ravel()})
    n_champ = flat.groupby(["p", "c"]).cumcount().to_numpy().reshape(g.player.shape)
    return History(prev_res, gap, streak, n_games, wins, n_champ)


def team_diff(x) -> np.ndarray:
    return (np.asarray(x, dtype=np.float64) * SIGN).sum(axis=1)


def own_result(g: Games) -> np.ndarray:
    y = g.y[:, None].astype(np.float64)
    return np.where(np.arange(10)[None, :] < 5, y, 1.0 - y)


def mastery_bin(n_champ, edges=MASTERY_EDGES) -> np.ndarray:
    return np.digitize(n_champ, edges)


def mastery_design(hist: History, ref: int, edges=MASTERY_EDGES) -> np.ndarray:
    b = np.minimum(mastery_bin(hist.n_champ, edges), ref)
    return np.stack([team_diff(b == j) for j in range(ref)], axis=1)


def mastery_labels(ref: int) -> tuple[list[str], str]:
    lower = 0 if ref == 0 else MASTERY_EDGES[ref - 1]
    ref_label = f"{lower}+ games"
    return list(MASTERY_LABELS[:ref]), ref_label


def mastery_reference(hist: History, mask: np.ndarray, min_share: float = 0.01, edges=MASTERY_EDGES) -> int:
    b = mastery_bin(hist.n_champ[mask], edges).ravel()
    share = np.bincount(b, minlength=len(edges) + 1) / b.size
    return int(np.flatnonzero(share >= min_share).max())


def rule_design(hist: History, losses: int = 3) -> np.ndarray:
    return np.stack([team_diff(hist.streak >= losses), team_diff(hist.prev_res == 1)], axis=1)


def past_winrate(hist: History, prior_games: float = 10.0) -> np.ndarray:
    return (hist.wins + 0.5 * prior_games) / (hist.n_games + prior_games)
