import dataclasses
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import Games, History, calibrate_points_per_game, lifetime_experience
from .kalman import Chains, SSMParams, build_chains, fit_ssm, run_kalman

FIXED = ("a", "b", "q", "mu0")


@dataclass
class MasteryStates:

    pair: np.ndarray
    time: np.ndarray
    slot: np.ndarray
    points: np.ndarray
    chains: Chains


def snapshots_before(g: Games, until: float | None) -> Games:
    if until is None or g.mastery is None:
        return g
    return dataclasses.replace(g, mastery=g.mastery[g.mastery["time"] < until].reset_index(drop=True))


def computed_mastery(g: Games, hist: History, until: float | None = None) -> tuple[np.ndarray, dict]:
    info = calibrate_points_per_game(snapshots_before(g, until))
    games = hist.n_champ.astype(np.float64)
    if info["used"]:
        lifetime = lifetime_experience(g, hist, info["points_per_game"])
        available = np.isfinite(lifetime)
        games = np.where(available, np.maximum(lifetime, 0.0), games)
        info["share_of_slots_with_a_snapshot"] = float(available.mean())
    return games, info


def mastery_states(g: Games, players: np.ndarray | None = None) -> MasteryStates:
    pair = (g.player * g.n_champs + g.champ).ravel()
    time = np.repeat(g.time, 10)
    slot = np.arange(pair.size)
    if players is not None:
        keep = np.isin(g.player.ravel(), players)
        pair, time, slot = pair[keep], time[keep], slot[keep]
    ends = np.unique(pair)
    pair = np.r_[pair, ends]
    time = np.r_[time, np.full(len(ends), np.inf)]
    slot = np.r_[slot, np.full(len(ends), -1)]
    order = np.lexsort((time, pair))
    pair, time, slot = pair[order], time[order], slot[order]
    points = np.full(len(pair), np.nan)
    if g.mastery is not None and len(g.mastery):
        snaps = g.mastery.assign(pair=g.mastery["player"] * g.n_champs + g.mastery["champ"])
        if players is not None:
            limit = g.synced_until[snaps["player"].to_numpy()] if g.synced_until is not None else np.inf
            snaps = snaps[snaps["player"].isin(players) & (snaps["time"].to_numpy() <= limit)]
        states = pd.DataFrame({"pair": pair, "time": time, "state": np.arange(len(pair))})
        m = pd.merge_asof(snaps.sort_values("time"), states.sort_values("time"), on="time", by="pair",
                          direction="forward", allow_exact_matches=False).dropna(subset=["state"])
        m = m.sort_values("time").drop_duplicates("state", keep="last")
        points[m["state"].to_numpy(np.int64)] = m["points"].to_numpy()
    return MasteryStates(pair=pair, time=time, slot=slot, points=points, chains=build_chains(pair))


def points_per_game_between_snapshots(states: MasteryStates) -> float:
    seen = np.flatnonzero(np.isfinite(states.points))
    same = states.pair[seen[1:]] == states.pair[seen[:-1]]
    first, second = seen[:-1][same], seen[1:][same]
    if not len(first):
        return 1000.0
    return float((states.points[second] - states.points[first]).sum() / (second - first).sum())


def learning_players(g: Games) -> np.ndarray:
    if g.mastery is None or not len(g.mastery):
        return np.empty(0, dtype=np.int64)
    players = np.unique(g.mastery["player"].to_numpy())
    if g.synced_until is not None:
        first = g.mastery.groupby("player")["time"].min().reindex(players).to_numpy()
        players = players[g.synced_until[players] >= first]
    return players


def learn_mastery(g: Games, inits=None, until: float | None = None):
    g = snapshots_before(g, until)
    players = learning_players(g)
    if not len(players):
        return None, {"used": False, "reason": "no mastery snapshot of a player with a complete history"}
    states = mastery_states(g, players)
    c0 = points_per_game_between_snapshots(states)
    inits = inits or [SSMParams(1.0, 1.0, c * c0, 0.0, (0.2 * c0) ** 2 * 25, 0.0, 1600.0)
                      for c in (1.0, 0.8, 1.25)]
    best, best_ll, runs = None, -np.inf, []
    for init in inits:
        p, trace = fit_ssm(states.points, states.chains, init, fixed=FIXED)
        runs.append({"init": vars(init), "loglik": trace})
        if trace[-1] > best_ll:
            best, best_ll = p, trace[-1]
    return best, {"used": True, "players": int(len(players)), "snapshots": int(np.isfinite(states.points).sum()),
                  "best_loglik": float(best_ll), "restarts": runs}


def infer_mastery(g: Games, p: SSMParams) -> np.ndarray:
    states = mastery_states(g)
    m_post = run_kalman(states.points, states.chains, p)[2]
    out = np.empty(g.player.size)
    real = states.slot >= 0
    out[states.slot[real]] = m_post[real]
    return np.maximum(out, 0.0).reshape(g.player.shape)
