from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.optimize import minimize
from scipy.special import expit, logit

from .data import Games, History, own_result
from .evaluate import auc, logloss
from .filtering import PI_OVER_8, SIDE, FilterParams, FilterResult, reset_flags, run_filter, skill_logit
from .simulate import SimTruth


@dataclass
class Chains:

    order: np.ndarray
    bounds: np.ndarray
    r: np.ndarray
    reset: np.ndarray


def build_chains(g: Games, hist: History, break_hours: float, game_mask: np.ndarray | None = None,
                 prev_res: np.ndarray | None = None) -> Chains:
    flat_player = g.player.ravel()
    slots = np.arange(flat_player.size)
    if game_mask is not None:
        slots = slots[np.repeat(game_mask, 10)]
    order = slots[np.argsort(flat_player[slots], kind="stable")]
    pl = flat_player[order]
    bounds = np.flatnonzero(np.r_[True, pl[1:] != pl[:-1], True])
    pr = (hist.prev_res if prev_res is None else prev_res).ravel()[order]
    reset = reset_flags(hist, break_hours, prev_res).ravel()[order]
    reset[bounds[:-1]] = True
    return Chains(order, bounds, np.where(pr < 0, 0, pr).astype(np.int64), reset)


@njit(cache=True)
def forward_backward(lik0, lik1, r, reset, bounds, a, pi0):
    n = lik0.shape[0]
    alpha = np.empty((n, 2))
    beta = np.empty((n, 2))
    scale = np.empty(n)
    gamma = np.empty(n)
    trans = np.zeros((2, 2, 2))
    start = np.zeros(2)
    loglik = 0.0
    for c in range(bounds.shape[0] - 1):
        b0 = bounds[c]
        e = bounds[c + 1]
        for k in range(b0, e):
            if reset[k]:
                p1 = pi0
            else:
                p1 = alpha[k - 1, 0] * a[r[k], 0] + alpha[k - 1, 1] * a[r[k], 1]
            x0 = (1.0 - p1) * lik0[k]
            x1 = p1 * lik1[k]
            s = x0 + x1
            scale[k] = s
            alpha[k, 0] = x0 / s
            alpha[k, 1] = x1 / s
            loglik += np.log(s)
        beta[e - 1, 0] = 1.0
        beta[e - 1, 1] = 1.0
        for k in range(e - 2, b0 - 1, -1):
            l0 = lik0[k + 1] * beta[k + 1, 0]
            l1 = lik1[k + 1] * beta[k + 1, 1]
            if reset[k + 1]:
                v = ((1.0 - pi0) * l0 + pi0 * l1) / scale[k + 1]
                beta[k, 0] = v
                beta[k, 1] = v
            else:
                for z in range(2):
                    q = a[r[k + 1], z]
                    beta[k, z] = ((1.0 - q) * l0 + q * l1) / scale[k + 1]
        for k in range(b0, e):
            g0 = alpha[k, 0] * beta[k, 0]
            g1 = alpha[k, 1] * beta[k, 1]
            gamma[k] = g1 / (g0 + g1)
            if reset[k]:
                start[0] += 1.0 - gamma[k]
                start[1] += gamma[k]
            else:
                rr = r[k]
                for zp in range(2):
                    q = a[rr, zp]
                    trans[rr, zp, 0] += alpha[k - 1, zp] * (1.0 - q) * lik0[k] * beta[k, 0] / scale[k]
                    trans[rr, zp, 1] += alpha[k - 1, zp] * q * lik1[k] * beta[k, 1] / scale[k]
    return gamma, trans, start, loglik


@njit(cache=True)
def viterbi(lik0, lik1, r, reset, a, pi0):
    n = lik0.shape[0]
    score = np.empty((n, 2))
    back = np.zeros((n, 2), np.int64)
    for k in range(n):
        for z in range(2):
            le = np.log(lik1[k] if z == 1 else lik0[k])
            if k == 0:
                score[k, z] = np.log(pi0 if z == 1 else 1.0 - pi0) + le
                continue
            best = -np.inf
            arg = 0
            for zp in range(2):
                if reset[k]:
                    q = pi0
                else:
                    q = a[r[k], zp]
                v = score[k - 1, zp] + np.log(q if z == 1 else 1.0 - q)
                if v > best:
                    best = v
                    arg = zp
            score[k, z] = best + le
            back[k, z] = arg
    path = np.zeros(n, np.int64)
    path[n - 1] = 0 if score[n - 1, 0] >= score[n - 1, 1] else 1
    for k in range(n - 1, 0, -1):
        path[k - 1] = back[k, path[k]]
    return path


def smooth(res: FilterResult, ch: Chains, params: FilterParams):
    gamma, trans, start, loglik = forward_backward(
        res.lik0.ravel()[ch.order], res.lik1.ravel()[ch.order], ch.r, ch.reset, ch.bounds,
        np.asarray(params.a, dtype=np.float64), float(params.pi0),
    )
    return gamma, trans, start, loglik


def _pack(p: FilterParams) -> np.ndarray:
    a = np.clip(np.asarray(p.a, dtype=np.float64).ravel(), 1e-4, 1 - 1e-4)
    return np.r_[np.log(np.expm1(max(p.delta, 1e-3))), logit(a), logit(np.clip(p.pi0, 1e-4, 1 - 1e-4))]


def _unpack(x: np.ndarray, base: FilterParams) -> FilterParams:
    return base.with_(delta=float(np.logaddexp(0.0, x[0])), a=expit(x[1:5]).reshape(2, 2), pi0=float(expit(x[5])))


def fit_tilt(g: Games, hist: History, offset: np.ndarray, params: FilterParams, score_mask: np.ndarray,
             init_delta: float = 0.3, prev_res: np.ndarray | None = None,
             max_evals: int = 400) -> tuple[FilterParams, dict]:
    base = params.with_(delta=init_delta)

    def objective(x):
        r = run_filter(g, hist, offset, _unpack(x, base), prev_res)
        return logloss(g.y[score_mask], r.pred[score_mask])

    opt = minimize(objective, _pack(base), method="Nelder-Mead",
                   options={"maxfev": max_evals, "xatol": 1e-3, "fatol": 1e-7})
    return _unpack(opt.x, base), {"train_logloss": float(opt.fun), "evaluations": int(opt.nfev)}


def profile_delta(g: Games, hist: History, offset: np.ndarray, params: FilterParams, score_mask: np.ndarray,
                  deltas=(0.1, 0.2, 0.4, 0.8, 1.6, 3.2), max_evals: int = 300) -> list[dict]:
    rows = []
    x_prev = None
    for delta in sorted(deltas):
        base = params.with_(delta=float(delta))

        def objective(x):
            p = _unpack(np.r_[np.log(np.expm1(delta)), x], base)
            r = run_filter(g, hist, offset, p)
            return logloss(g.y[score_mask], r.pred[score_mask])

        starts = [_pack(base)[1:]] + ([x_prev] if x_prev is not None else [])
        opt = min((minimize(objective, x0, method="Nelder-Mead",
                            options={"maxfev": max_evals, "xatol": 1e-3, "fatol": 1e-7}) for x0 in starts),
                  key=lambda o: o.fun)
        x_prev = opt.x
        p = _unpack(np.r_[np.log(np.expm1(delta)), opt.x], base)
        r = run_filter(g, hist, offset, p)
        tilted = r.pi_pre[score_mask]
        rows.append({"delta": float(delta), "train_logloss": float(opt.fun),
                     "train_loglik": float(-opt.fun * score_mask.sum()),
                     "mean_p_tilted": float(tilted.mean()),
                     "expected_penalty": float(delta * tilted.mean()),
                     "a_loss": p.a[0].tolist(), "a_win": p.a[1].tolist(), "pi0": float(p.pi0)})
    return rows


def baum_welch(g: Games, hist: History, offset: np.ndarray, params: FilterParams, fit_mask: np.ndarray,
               n_iter: int = 3, prior: tuple[float, float] = (1.0, 1.0),
               prev_res: np.ndarray | None = None) -> tuple[FilterParams, list[dict]]:
    p = params
    ch = build_chains(g, hist, p.break_hours, fit_mask, prev_res)
    b0, b1 = prior
    trace = []
    for it in range(n_iter):
        res = run_filter(g, hist, offset, p, prev_res)
        _, trans, start, chain_ll = smooth(res, ch, p)
        p = p.with_(a=(trans[:, :, 1] + b1) / (trans.sum(axis=2) + b0 + b1),
                    pi0=float((start[1] + b1) / (start.sum() + b0 + b1)))
        trace.append({"iteration": it + 1, "a_loss": p.a[0].tolist(), "a_win": p.a[1].tolist(),
                      "pi0": p.pi0, "chain_loglik": float(chain_ll)})
    return p, trace


def decode_tilt(g: Games, hist: History, res, params, truth: SimTruth | None = None):
    ch = build_chains(g, hist, params.break_hours)
    gamma = smooth(res, ch, params)[0]
    l0, l1 = res.lik0.ravel()[ch.order], res.lik1.ravel()[ch.order]
    a = np.asarray(params.a, dtype=np.float64)
    path = np.zeros(len(ch.order), np.int64)
    for b, e in zip(ch.bounds[:-1], ch.bounds[1:]):
        path[b:e] = viterbi(l0[b:e], l1[b:e], ch.r[b:e], ch.reset[b:e], a, float(params.pi0))
    first = np.zeros(len(path), dtype=bool)
    first[ch.bounds[:-1]] = True

    def episodes(z):
        start = (z == 1) & (first | (np.r_[0, z[:-1]] == 0))
        n = int(start.sum())
        return n, float(z.sum() / n) if n else 0.0

    n_ep, mean_len = episodes(path)
    out = {"share_of_slots_decoded_tilted": float(path.mean()), "episodes": n_ep,
           "mean_episode_length": mean_len, "mean_smoothed_p_tilted": float(gamma.mean()),
           "slots_with_smoothed_p_tilted_over_0.5": float((gamma > 0.5).mean())}
    flat_gamma = np.empty(len(path))
    flat_path = np.empty(len(path), dtype=np.int64)
    flat_gamma[ch.order] = gamma
    flat_path[ch.order] = path
    if truth is not None:
        tz = truth.z.ravel()
        n_true, true_len = episodes(tz[ch.order])
        dec = flat_path == 1
        top = flat_gamma >= np.quantile(flat_gamma, 0.9)
        out |= {"true_share_tilted": float(tz.mean()), "true_episodes": n_true, "true_mean_episode_length": true_len,
                "true_share_tilted_in_top_10pct_smoothed": float(tz[top].mean()),
                "auc_smoothed_p_tilted_vs_truth": auc(tz, flat_gamma),
                "auc_filtered_p_tilted_vs_truth": auc(tz, res.pi_pre.ravel()),
                "viterbi_precision": float(tz[dec].mean()) if dec.any() else float("nan"),
                "viterbi_recall": float(dec[tz == 1].mean()) if (tz == 1).any() else float("nan")}
    return out, flat_gamma.reshape(-1, 10), flat_path.reshape(-1, 10)


def tilt_example(g: Games, hist: History, res, gamma, path, truth: SimTruth | None = None,
                 min_games: int = 40, last: int = 120) -> dict:
    flat_p = g.player.ravel()
    counts = np.bincount(flat_p, minlength=g.n_players)
    peak = np.zeros(g.n_players)
    np.maximum.at(peak, flat_p, gamma.ravel())
    cand = np.flatnonzero(counts >= min_games)
    if len(cand) == 0:
        cand = np.arange(g.n_players)
    i = int(cand[np.argmax(peak[cand])])
    slots = np.flatnonzero(flat_p == i)[-last:]
    ex = {"smoothed": gamma.ravel()[slots], "filtered": res.pi_pre.ravel()[slots],
          "viterbi": path.ravel()[slots], "won": own_result(g).ravel()[slots],
          "first_game_index": int(counts[i] - len(slots))}
    if truth is not None:
        ex["true"] = truth.z.ravel()[slots]
    return ex


def shuffled_prev_res(g: Games, hist: History, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    flat_p = g.player.ravel()
    pr = hist.prev_res.ravel().copy()
    order = np.argsort(flat_p, kind="stable")
    bounds = np.flatnonzero(np.r_[True, flat_p[order][1:] != flat_p[order][:-1], True])
    for b, e in zip(bounds[:-1], bounds[1:]):
        idx = order[b:e]
        valid = idx[pr[idx] >= 0]
        pr[valid] = rng.permutation(pr[valid])
    return pr.reshape(hist.prev_res.shape)


@njit(cache=True)
def _gibbs(y, base, scale, games, delta, a, pi0, r, reset, prev_f, next_f, free, z,
           n_sweeps, burn, seed):
    np.random.seed(seed)
    acc = np.zeros(z.shape[0])
    for sweep in range(n_sweeps):
        for gi in range(games.shape[0]):
            g = games[gi]
            K = 0.0
            for s in range(10):
                K += SIDE[s] * z[g * 10 + s]
            for s in range(10):
                f = g * 10 + s
                if not free[f]:
                    continue
                Ko = K - SIDE[s] * z[f]
                lp = np.zeros(2)
                for v in range(2):
                    x = (base[g] - delta * (Ko + SIDE[s] * v)) * scale[g]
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
                K = Ko + SIDE[s] * v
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
