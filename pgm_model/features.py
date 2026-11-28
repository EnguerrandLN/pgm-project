from dataclasses import dataclass

import numpy as np
import pandas as pd
from numba import njit

from .data import SIGN, Games

MASTERY_EDGES = (1, 5, 20)
MASTERY_LABELS = ("0 games", "1-4 games", "5-19 games", "20+ games")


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
