from dataclasses import dataclass, field, replace

import numpy as np
from numba import njit

from .data import SIGN, Games
from .features import History

PI_OVER_8 = np.pi / 8.0


@dataclass
class FilterParams:
    var0: float = 0.2
    tau2_game: float = 1e-3
    tau2_hour: float = 0.0
    delta: float = 0.0
    a: np.ndarray = field(default_factory=lambda: np.array([[0.1, 0.5], [0.1, 0.5]]))
    pi0: float = 0.1
    break_hours: float = 2.0

    def with_(self, **kw) -> "FilterParams":
        return replace(self, **kw)


@dataclass
class FilterResult:
    pred: np.ndarray
    mu_pre: np.ndarray
    var_pre: np.ndarray
    pi_pre: np.ndarray
    lik0: np.ndarray
    lik1: np.ndarray
    pi_post: np.ndarray


@njit(cache=True, inline="always")
def _sigmoid(x):
    if x >= 0:
        return 1.0 / (1.0 + np.exp(-x))
    e = np.exp(x)
    return e / (1.0 + e)


@njit(cache=True, inline="always")
def _add_slot(src, dst, p, sgn):
    for k in range(11):
        dst[k] = src[k] * (1.0 - p)
    if sgn > 0:
        for k in range(10):
            dst[k + 1] += src[k] * p
    else:
        for k in range(1, 11):
            dst[k - 1] += src[k] * p


@njit(cache=True)
def _joint_filter(player, y, time, offset, prev_res, reset, n_players,
                  var0, tau2_game, tau2_hour, delta, a, pi0, mu0):
    n = y.shape[0]
    sgn = np.array([1.0, 1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0, -1.0])
    mu = mu0.copy()
    var = np.full(n_players, var0)
    last_t = np.full(n_players, -1.0)
    tilt = np.zeros(n_players)
    pred = np.empty(n)
    mu_pre = np.empty((n, 10))
    var_pre = np.empty((n, 10))
    pi_pre = np.empty((n, 10))
    lik0 = np.empty((n, 10))
    lik1 = np.empty((n, 10))
    pi_post = np.empty((n, 10))
    pis = np.empty(10)
    pmf = np.zeros(11)
    buf = np.zeros(11)
    loo = np.zeros(11)
    for g in range(n):
        m = offset[g]
        S = 0.0
        for s in range(10):
            i = player[g, s]
            if last_t[i] >= 0.0:
                v = var[i] + tau2_game + tau2_hour * (time[g] - last_t[i])
                var[i] = v if v < var0 else var0
            if reset[g, s]:
                p = pi0
            else:
                r = prev_res[g, s]
                p = tilt[i] * a[r, 1] + (1.0 - tilt[i]) * a[r, 0]
            pis[s] = p
            m += sgn[s] * mu[i]
            S += var[i]
            mu_pre[g, s] = mu[i]
            var_pre[g, s] = var[i]
            pi_pre[g, s] = p
        scale = 1.0 / np.sqrt(1.0 + PI_OVER_8 * S)

        pmf[:] = 0.0
        pmf[5] = 1.0
        if delta != 0.0:
            for s in range(10):
                _add_slot(pmf, buf, pis[s], sgn[s])
                pmf[:] = buf
        p_hat = 0.0
        for k in range(11):
            if pmf[k] > 0.0:
                p_hat += pmf[k] * _sigmoid((m - delta * (k - 5)) * scale)
        pred[g] = p_hat
        yg = y[g]

        for s in range(10):
            if delta != 0.0:
                loo[:] = 0.0
                loo[5] = 1.0
                for t in range(10):
                    if t != s:
                        _add_slot(loo, buf, pis[t], sgn[t])
                        loo[:] = buf
                q0 = 0.0
                q1 = 0.0
                for k in range(11):
                    if loo[k] > 0.0:
                        q0 += loo[k] * _sigmoid((m - delta * (k - 5)) * scale)
                        q1 += loo[k] * _sigmoid((m - delta * (k - 5 + sgn[s])) * scale)
                l0 = q0 if yg == 1 else 1.0 - q0
                l1 = q1 if yg == 1 else 1.0 - q1
            else:
                l0 = p_hat if yg == 1 else 1.0 - p_hat
                l1 = l0
            lik0[g, s] = l0
            lik1[g, s] = l1
            pi_post[g, s] = pis[s] * l1 / (pis[s] * l1 + (1.0 - pis[s]) * l0)

        w = p_hat * (1.0 - p_hat)
        den = 1.0 + w * S
        for s in range(10):
            i = player[g, s]
            mu[i] += sgn[s] * var[i] * (yg - p_hat) / den
            var[i] -= w * var[i] * var[i] / den
            if var[i] < 1e-6:
                var[i] = 1e-6
            tilt[i] = pi_post[g, s]
            last_t[i] = time[g]
    return pred, mu_pre, var_pre, pi_pre, lik0, lik1, pi_post


def reset_flags(hist: History, break_hours: float, prev_res: np.ndarray | None = None) -> np.ndarray:
    pr = hist.prev_res if prev_res is None else prev_res
    return (pr < 0) | (hist.gap > break_hours)


def run_filter(g: Games, hist: History, offset: np.ndarray, params: FilterParams,
               prev_res: np.ndarray | None = None, mu0: np.ndarray | None = None) -> FilterResult:
    pr = hist.prev_res if prev_res is None else prev_res
    reset = reset_flags(hist, params.break_hours, pr)
    out = _joint_filter(
        g.player, g.y.astype(np.int64), g.time, np.asarray(offset, dtype=np.float64),
        np.where(pr < 0, 0, pr).astype(np.int64), reset, g.n_players,
        float(params.var0), float(params.tau2_game), float(params.tau2_hour), float(params.delta),
        np.asarray(params.a, dtype=np.float64), float(params.pi0),
        np.zeros(g.n_players) if mu0 is None else np.asarray(mu0, dtype=np.float64),
    )
    return FilterResult(*out)


def skill_logit(res: FilterResult) -> np.ndarray:
    return (res.mu_pre * SIGN).sum(axis=1)
