from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.optimize import minimize
from scipy.special import expit, logit

from .data import Games
from .evaluate import logloss
from .features import History
from .filtering import FilterParams, FilterResult, reset_flags, run_filter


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


def decode_player(g: Games, hist: History, res: FilterResult, params: FilterParams, player: int):
    slots = np.flatnonzero(g.player.ravel() == player)
    pr = hist.prev_res.ravel()[slots]
    reset = reset_flags(hist, params.break_hours).ravel()[slots]
    reset[0] = True
    path = viterbi(res.lik0.ravel()[slots], res.lik1.ravel()[slots],
                   np.where(pr < 0, 0, pr).astype(np.int64), reset,
                   np.asarray(params.a, dtype=np.float64), float(params.pi0))
    return slots, path
