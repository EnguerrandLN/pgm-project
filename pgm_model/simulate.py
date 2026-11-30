from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data import MASTERY_EDGES, Games, first_use


@dataclass
class SimConfig:
    n_players: int = 3000
    n_games: int = 80000
    n_champs: int = 60
    skill_sd: float = 0.35
    drift_sd: float = 0.02
    delta: float = 0.4
    a: tuple = ((0.15, 0.7), (0.02, 0.4))
    pi0: float = 0.03
    break_hours: float = 2.0
    mastery_w: tuple = (-0.25, -0.10, -0.03, 0.0)
    champ_sd: float = 0.15
    side: float = 0.05
    fav_prob: float = 0.7
    session_end: float = 0.25
    offline_mean_h: float = 20.0
    game_hours: float = 0.5
    games_per_hour: float = 50.0
    mmr_init_sd: float = 0.3
    mmr_k: float = 0.05
    mm_noise: float = 0.1
    lp_scale: float = 300.0
    lp_noise: float = 30.0
    prior_favourite_games: float = 40.0
    prior_other_games: float = 0.3
    points_per_game: float = 800.0
    snapshot_days: tuple = (25.0, 45.0)
    role_gold: tuple = (430.0, 380.0, 450.0, 480.0, 280.0)
    gold_tilt: float = 40.0
    deaths_tilt: float = 0.06
    seed: int = 0


@dataclass
class SimTruth:
    skill: np.ndarray
    z: np.ndarray
    champ_strength: np.ndarray
    lifetime_games: np.ndarray | None = None
    config: SimConfig = field(default_factory=SimConfig)


def simulate(cfg: SimConfig = SimConfig()) -> tuple[Games, SimTruth]:
    rng = np.random.default_rng(cfg.seed)
    P, C = cfg.n_players, cfg.n_champs
    role_of = np.arange(C) % 5
    by_role = [np.flatnonzero(role_of == r) for r in range(5)]
    theta = rng.normal(0.0, cfg.champ_sd, C)
    fav = np.stack([np.stack([rng.choice(by_role[r], 2, replace=False) for r in range(5)]) for _ in range(P)])
    a = np.asarray(cfg.a)
    mw = np.asarray(cfg.mastery_w)

    skill = rng.normal(0.0, cfg.skill_sd, P)
    mmr = skill + rng.normal(0.0, cfg.mmr_init_sd, P)
    z = np.zeros(P, dtype=np.int64)
    last_res = np.full(P, -1, dtype=np.int64)
    last_t = np.full(P, -np.inf)
    counts = rng.poisson(cfg.prior_other_games, (P, C)).astype(np.int64)
    for i in range(P):
        counts[i, fav[i].ravel()] += rng.geometric(1.0 / cfg.prior_favourite_games, fav[i].size)
    points = cfg.points_per_game * counts * rng.uniform(0.8, 1.2, (P, C))
    snapshots = []
    next_snapshot = 0
    online_at = rng.uniform(0.0, 24.0, P)
    busy_until = np.zeros(P)

    n = cfg.n_games
    time = np.empty(n)
    y = np.empty(n, dtype=np.int8)
    player = np.empty((n, 10), dtype=np.int64)
    champ = np.empty((n, 10), dtype=np.int64)
    lp = np.empty((n, 10))
    true_skill = np.empty((n, 10))
    true_z = np.empty((n, 10), dtype=np.int64)

    lp_day = np.empty((n, 10))
    minutes = rng.uniform(20.0, 38.0, (n, 1)) * np.ones((1, 10))
    gold = np.empty((n, 10))
    deaths = np.empty((n, 10))
    farm_trait = rng.normal(0.0, 25.0, P)
    death_trait = rng.normal(0.0, 0.03, P)
    lifetime = np.empty((n, 10), dtype=np.int64)
    day = -1
    snapshot = np.full(P, np.nan)

    t = 0.0
    dt = 1.0 / cfg.games_per_hour
    for g in range(n):
        t += dt
        avail = np.flatnonzero((online_at <= t) & (busy_until <= t))
        while len(avail) < 10:
            t += dt
            avail = np.flatnonzero((online_at <= t) & (busy_until <= t))
        if int(t // 24) != day:
            day = int(t // 24)
            snapshot = 500.0 + cfg.lp_scale * mmr + rng.normal(0.0, cfg.lp_noise, P)
        if next_snapshot < len(cfg.snapshot_days) and t >= 24.0 * cfg.snapshot_days[next_snapshot]:
            i_idx, c_idx = np.nonzero(points > 0)
            snapshots.append(pd.DataFrame({"player": i_idx, "time": t, "champ": c_idx, "points": points[i_idx, c_idx]}))
            next_snapshot += 1
        order = avail[np.argsort(mmr[avail] + rng.normal(0.0, cfg.mm_noise, len(avail)))]
        start = rng.integers(0, len(order) - 9)
        ten = rng.permutation(order[start:start + 10])

        taken = set()
        perf = np.empty(10)
        for s, i in enumerate(ten):
            r = s % 5
            skill[i] += rng.normal(0.0, cfg.drift_sd)
            if last_res[i] < 0 or t - last_t[i] > cfg.break_hours:
                z[i] = int(rng.random() < cfg.pi0)
            else:
                z[i] = int(rng.random() < a[last_res[i], z[i]])
            c = fav[i, r, rng.integers(2)] if rng.random() < cfg.fav_prob else rng.choice(by_role[r])
            while c in taken:
                c = rng.choice(by_role[r])
            taken.add(c)
            m = mw[np.digitize(counts[i, c], MASTERY_EDGES)]
            lifetime[g, s] = counts[i, c]
            perf[s] = skill[i] + m - cfg.delta * z[i] + theta[c]
            player[g, s], champ[g, s] = i, c
            true_skill[g, s], true_z[g, s] = skill[i], z[i]
            lp[g, s] = snapshot[i] if day > 0 else np.nan
            lp_day[g, s] = day

        logit = cfg.side + perf[:5].sum() - perf[5:].sum()
        y[g] = int(rng.random() < 1.0 / (1.0 + np.exp(-logit)))
        time[g] = t
        p_mmr = 1.0 / (1.0 + np.exp(-(mmr[ten[:5]].sum() - mmr[ten[5:]].sum())))
        mmr[ten[:5]] += cfg.mmr_k * (y[g] - p_mmr)
        mmr[ten[5:]] -= cfg.mmr_k * (y[g] - p_mmr)
        for s, i in enumerate(ten):
            won = y[g] if s < 5 else 1 - y[g]
            gpm = cfg.role_gold[s % 5] + 40.0 * won + farm_trait[i] - cfg.gold_tilt * true_z[g, s] + rng.normal(0.0, 35.0)
            dpm = 0.24 - 0.08 * won + death_trait[i] + cfg.deaths_tilt * true_z[g, s] + rng.normal(0.0, 0.06)
            gold[g, s] = max(gpm, 50.0) * minutes[g, s]
            deaths[g, s] = np.rint(max(dpm, 0.0) * minutes[g, s])
            last_res[i], last_t[i] = won, t
            counts[i, champ[g, s]] += 1
            points[i, champ[g, s]] += cfg.points_per_game * rng.uniform(0.8, 1.2)
            busy_until[i] = t + cfg.game_hours
            if rng.random() < cfg.session_end:
                online_at[i] = t + cfg.game_hours + rng.exponential(cfg.offline_mean_h)

    games = Games(time=time, y=y, player=player, champ=champ, lp=lp, n_players=P, n_champs=C,
                  player_ids=np.arange(P), champ_ids=np.arange(C),
                  lp_new=first_use(player, lp_day, np.isfinite(lp)), synced_until=np.full(P, np.inf),
                  mastery=pd.concat(snapshots, ignore_index=True) if snapshots else None,
                  gold=gold, deaths=deaths, minutes=minutes)
    return games, SimTruth(skill=true_skill, z=true_z, champ_strength=theta, lifetime_games=lifetime, config=cfg)
