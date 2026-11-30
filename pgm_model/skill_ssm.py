from dataclasses import dataclass

import numpy as np
from numba import njit

from .data import Games
from .kalman import Chains, build_chains, m_step_dynamics, rts_smoother

PI_OVER_8 = np.pi / 8.0


@dataclass
class SkillParams:

    a: float = 1.0
    q: float = 1e-3
    var0: float = 0.05


@dataclass
class SkillResult:

    pred: np.ndarray
    m_pre: np.ndarray
    v_pre: np.ndarray
    m_post: np.ndarray
    v_post: np.ndarray
    loglik: float


@njit(cache=True)
def _trueskill_filter(prev, y, a, q, var0):
    n_games = len(y)
    m_pre = np.empty(n_games * 10)
    v_pre = np.empty(n_games * 10)
    m_post = np.empty(n_games * 10)
    v_post = np.empty(n_games * 10)
    pred = np.empty(n_games)
    loglik = 0.0
    for g in range(n_games):
        team_diff = 0.0
        total_var = 0.0
        for s in range(10):
            j = g * 10 + s
            p = prev[j]
            if p < 0:
                m_pre[j] = 0.0
                v_pre[j] = var0
            else:
                m_pre[j] = a * m_post[p]
                v_pre[j] = a * a * v_post[p] + q
            side = 1.0 if s < 5 else -1.0
            team_diff += side * m_pre[j]
            total_var += v_pre[j]
        p_win = 1.0 / (1.0 + np.exp(-team_diff / np.sqrt(1.0 + PI_OVER_8 * total_var)))
        pred[g] = p_win
        won = y[g]
        loglik += np.log(p_win) if won == 1 else np.log(1.0 - p_win)
        curvature = p_win * (1.0 - p_win)
        denom = 1.0 + curvature * total_var
        for s in range(10):
            j = g * 10 + s
            side = 1.0 if s < 5 else -1.0
            m_post[j] = m_pre[j] + side * v_pre[j] * (won - p_win) / denom
            v_post[j] = max(v_pre[j] - curvature * v_pre[j] * v_pre[j] / denom, 1e-8)
    return pred, m_pre, v_pre, m_post, v_post, loglik


def run_skill(g: Games, params: SkillParams, chains: Chains | None = None, n_games: int | None = None) -> SkillResult:
    n = len(g) if n_games is None else n_games
    chains = chains or build_chains(g.player[:n])
    out = _trueskill_filter(chains.prev, g.y[:n].astype(np.int64), params.a, params.q, params.var0)
    pred, m_pre, v_pre, m_post, v_post, ll = out
    shape = (n, 10)
    return SkillResult(pred, m_pre.reshape(shape), v_pre.reshape(shape), m_post.reshape(shape),
                       v_post.reshape(shape), float(ll))


def learn_skill(g: Games, n_fit: int, inits=None, n_iter: int = 100, tol: float = 1e-6):
    inits = inits or [SkillParams(1.0, 1e-3, 0.05), SkillParams(1.0, 1e-2, 0.3), SkillParams(0.99, 1e-4, 0.01)]
    chains = build_chains(g.player[:n_fit])
    best, best_ll, runs = None, -np.inf, []
    for init in inits:
        p, trace = init, []
        for _ in range(n_iter):
            res = run_skill(g, p, chains, n_fit)
            trace.append(res.loglik)
            if res.loglik > best_ll:
                best, best_ll = p, res.loglik
            m_s, v_s, lag = rts_smoother(chains.next, res.m_pre.ravel(), res.v_pre.ravel(), res.m_post.ravel(),
                                         res.v_post.ravel(), p.a)
            new = m_step_dynamics(chains, m_s, v_s, lag, fit_mu0=False)
            p = SkillParams(a=min(new["a"], 1.0), q=new["q"], var0=new["var0"])
            if len(trace) > 1 and abs(trace[-1] - trace[-2]) < tol * abs(trace[-2]):
                break
        runs.append({"init": vars(init), "loglik": trace})
    return best, {"best_loglik": float(best_ll), "restarts": runs}
