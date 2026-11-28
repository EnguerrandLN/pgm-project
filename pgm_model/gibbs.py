import numpy as np
from numba import njit

from .data import Games
from .features import History
from .filtering import PI_OVER_8, FilterParams, FilterResult, skill_logit
from .hmm import build_chains, smooth


@njit(cache=True)
def _gibbs(y, base, scale, games, delta, a, pi0, r, reset, prev_f, next_f, free, z,
           n_sweeps, burn, seed):
    np.random.seed(seed)
    sgn = np.array([1.0, 1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0, -1.0])
    acc = np.zeros(z.shape[0])
    for sweep in range(n_sweeps):
        for gi in range(games.shape[0]):
            g = games[gi]
            K = 0.0
            for s in range(10):
                K += sgn[s] * z[g * 10 + s]
            for s in range(10):
                f = g * 10 + s
                if not free[f]:
                    continue
                Ko = K - sgn[s] * z[f]
                lp = np.zeros(2)
                for v in range(2):
                    x = (base[g] - delta * (Ko + sgn[s] * v)) * scale[g]
                    q = 1.0 / (1.0 + np.exp(-x))
                    ll = np.log(q) if y[g] == 1 else np.log(1.0 - q)
                    if reset[f] or prev_f[f] < 0:
                        pv = pi0
                    else:
                        pv = a[r[f], z[prev_f[f]]]
                    ll += np.log(pv) if v == 1 else np.log(1.0 - pv)
                    nf = next_f[f]
                    if nf >= 0 and not reset[nf]:
                        qn = a[r[nf], v]
                        ll += np.log(qn) if z[nf] == 1 else np.log(1.0 - qn)
                    lp[v] = ll
                p1 = 1.0 / (1.0 + np.exp(lp[0] - lp[1]))
                v = 1 if np.random.random() < p1 else 0
                K = Ko + sgn[s] * v
                z[f] = v
        if sweep >= burn:
            for f in range(z.shape[0]):
                acc[f] += z[f]
    return acc / max(n_sweeps - burn, 1)


def gibbs_tilt(g: Games, hist: History, res: FilterResult, offset: np.ndarray, params: FilterParams,
               game_mask: np.ndarray, n_sweeps: int = 300, burn: int = 100, seed: int = 0):
    n_slots = len(g) * 10
    base = np.asarray(offset, dtype=np.float64) + skill_logit(res)
    scale = 1.0 / np.sqrt(1.0 + PI_OVER_8 * res.var_pre.sum(axis=1))
    ch = build_chains(g, hist, params.break_hours, game_mask)

    is_start = np.zeros(len(ch.order), dtype=bool)
    is_start[ch.bounds[:-1]] = True
    prev_f = np.full(n_slots, -1, np.int64)
    next_f = np.full(n_slots, -1, np.int64)
    pos = np.flatnonzero(~is_start)
    prev_f[ch.order[pos]] = ch.order[pos - 1]
    next_f[ch.order[pos - 1]] = ch.order[pos]
    reset = np.zeros(n_slots, dtype=bool)
    reset[ch.order] = ch.reset
    r = np.zeros(n_slots, np.int64)
    r[ch.order] = ch.r
    free = np.zeros(n_slots, dtype=bool)
    free[ch.order] = True
    z = ((res.pi_pre.ravel() > 0.5) & free).astype(np.int64)

    post = _gibbs(g.y.astype(np.int64), base, scale, np.flatnonzero(game_mask).astype(np.int64),
                  float(params.delta), np.asarray(params.a, dtype=np.float64), float(params.pi0),
                  r, reset, prev_f, next_f, free, z, n_sweeps, burn, seed)

    gamma, _, _, _ = smooth(res, ch, params)
    mean_field = np.full(n_slots, np.nan)
    mean_field[ch.order] = gamma
    post[~free] = np.nan
    return post, mean_field
