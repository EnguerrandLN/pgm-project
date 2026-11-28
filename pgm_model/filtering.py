import itertools
from dataclasses import dataclass, field, replace

import numpy as np
from numba import njit

from .data import SIGN, Games, History
from .evaluate import logloss


PI_OVER_8 = np.pi / 8.0
SIDE = np.array([1.0, 1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0, -1.0])


@dataclass
class FilterParams:
    var0: float = 0.2
    tau2_game: float = 1e-3
    tau2_hour: float = 0.0
    delta: float = 0.0
    a: np.ndarray = field(default_factory=lambda: np.array([[0.1, 0.5], [0.1, 0.5]]))
    pi0: float = 0.1
    break_hours: float = 2.0
    lp: tuple | None = None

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
def _add_player(balance, out, p_tilted, side):
    for k in range(11):
        out[k] = balance[k] * (1.0 - p_tilted)
    if side > 0:
        for k in range(10):
            out[k + 1] += balance[k] * p_tilted
    else:
        for k in range(1, 11):
            out[k - 1] += balance[k] * p_tilted


@njit(cache=True)
def _tilt_balance(p_tilted, skip, balance, buf):
    balance[:] = 0.0
    balance[5] = 1.0
    for s in range(10):
        if s != skip:
            _add_player(balance, buf, p_tilted[s], SIDE[s])
            balance[:] = buf


@njit(cache=True)
def _p_blue_wins(balance, team_logit, delta, scale, extra_tilt):
    p = 0.0
    for k in range(11):
        if balance[k] > 0.0:
            p += balance[k] * _sigmoid((team_logit - delta * (k - 5 + extra_tilt)) * scale)
    return p


@njit(cache=True)
def _joint_filter(player, y, time, offset, prev_res, reset, n_players,
                  var0, tau2_game, tau2_hour, delta, a, pi0, mu0, lp_obs, lp_var):
    n_games = y.shape[0]
    mu = mu0.copy()
    var = np.full(n_players, var0)
    last_time = np.full(n_players, -1.0)
    tilted_after_last_game = np.zeros(n_players)
    pred = np.empty(n_games)
    mu_pre = np.empty((n_games, 10))
    var_pre = np.empty((n_games, 10))
    pi_pre = np.empty((n_games, 10))
    lik0 = np.empty((n_games, 10))
    lik1 = np.empty((n_games, 10))
    pi_post = np.empty((n_games, 10))
    p_tilted = np.empty(10)
    balance = np.zeros(11)
    others = np.zeros(11)
    buf = np.zeros(11)
    for g in range(n_games):
        team_logit = offset[g]
        total_var = 0.0
        for s in range(10):
            i = player[g, s]
            if last_time[i] >= 0.0:
                var[i] = min(var[i] + tau2_game + tau2_hour * (time[g] - last_time[i]), var0)
            if not np.isnan(lp_obs[g, s]):
                gain = var[i] / (var[i] + lp_var)
                mu[i] += gain * (lp_obs[g, s] - mu[i])
                var[i] -= gain * var[i]
            if reset[g, s]:
                p_tilted[s] = pi0
            else:
                r = prev_res[g, s]
                p_tilted[s] = tilted_after_last_game[i] * a[r, 1] + (1.0 - tilted_after_last_game[i]) * a[r, 0]
            team_logit += SIDE[s] * mu[i]
            total_var += var[i]
            mu_pre[g, s] = mu[i]
            var_pre[g, s] = var[i]
            pi_pre[g, s] = p_tilted[s]
        scale = 1.0 / np.sqrt(1.0 + PI_OVER_8 * total_var)

        balance[:] = 0.0
        balance[5] = 1.0
        if delta != 0.0:
            _tilt_balance(p_tilted, -1, balance, buf)
        p_win = _p_blue_wins(balance, team_logit, delta, scale, 0.0)
        pred[g] = p_win
        won = y[g]

        for s in range(10):
            if delta != 0.0:
                _tilt_balance(p_tilted, s, others, buf)
                q_normal = _p_blue_wins(others, team_logit, delta, scale, 0.0)
                q_tilted = _p_blue_wins(others, team_logit, delta, scale, SIDE[s])
                l_normal = q_normal if won == 1 else 1.0 - q_normal
                l_tilted = q_tilted if won == 1 else 1.0 - q_tilted
            else:
                l_normal = p_win if won == 1 else 1.0 - p_win
                l_tilted = l_normal
            lik0[g, s] = l_normal
            lik1[g, s] = l_tilted
            pi_post[g, s] = p_tilted[s] * l_tilted / (p_tilted[s] * l_tilted + (1.0 - p_tilted[s]) * l_normal)

        curvature = p_win * (1.0 - p_win)
        denom = 1.0 + curvature * total_var
        for s in range(10):
            i = player[g, s]
            mu[i] += SIDE[s] * var[i] * (won - p_win) / denom
            var[i] -= curvature * var[i] * var[i] / denom
            if var[i] < 1e-6:
                var[i] = 1e-6
            tilted_after_last_game[i] = pi_post[g, s]
            last_time[i] = time[g]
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
        *lp_measurements(g, params.lp),
    )
    return FilterResult(*out)


def lp_measurements(g: Games, lp: tuple | None) -> tuple[np.ndarray, float]:
    if lp is None or g.lp_new is None:
        return np.full(g.player.shape, np.nan), 1.0
    alpha, beta, var = lp
    return np.where(g.lp_new, (g.lp - alpha) / beta, np.nan), float(var)


def skill_logit(res: FilterResult) -> np.ndarray:
    return (res.mu_pre * SIGN).sum(axis=1)


def tune_skill_filter(g: Games, hist: History, offset: np.ndarray, mask: np.ndarray,
                      var0_grid=(0.003, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4),
                      tau2_game_grid=(0.0, 3e-4, 1e-3, 3e-3),
                      tau2_hour_grid=(0.0, 1e-4)) -> tuple[FilterParams, list[dict]]:
    trials = []
    for var0, t_game, t_hour in itertools.product(var0_grid, tau2_game_grid, tau2_hour_grid):
        params = FilterParams(var0=var0, tau2_game=t_game, tau2_hour=t_hour, delta=0.0)
        res = run_filter(g, hist, offset, params)
        trials.append({"var0": var0, "tau2_game": t_game, "tau2_hour": t_hour,
                       "logloss": logloss(g.y[mask], res.pred[mask])})
    best = min(trials, key=lambda t: t["logloss"])
    return FilterParams(var0=best["var0"], tau2_game=best["tau2_game"], tau2_hour=best["tau2_hour"]), trials


def fit_lp_measurement(g: Games, hist: History, offset: np.ndarray, params: FilterParams, mask: np.ndarray,
                       multipliers=(0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0), min_obs: int = 200) -> tuple[FilterParams, dict]:
    if g.lp_new is None:
        return params, {"used": False, "reason": "no rank / LP data"}
    sel = g.lp_new & mask[:, None]
    if sel.sum() < min_obs:
        return params, {"used": False, "reason": f"{int(sel.sum())} rank / LP observations in the training games"}
    res = run_filter(g, hist, offset, params)
    L, mu, v = g.lp[sel], res.mu_pre[sel], res.var_pre[sel]
    beta, alpha = np.polyfit(mu, L, 1)
    if not beta > 0:
        return params, {"used": False, "reason": "LP does not increase with the filtered skill"}
    resid_var = float(np.var(L - alpha - beta * mu))
    sigma2 = max(resid_var - beta ** 2 * float(v.mean()), 0.05 * resid_var)
    base_var = sigma2 / beta ** 2
    trials = [{"multiplier": None, "logloss": logloss(g.y[mask], res.pred[mask])}]
    for k in multipliers:
        r = run_filter(g, hist, offset, params.with_(lp=(float(alpha), float(beta), base_var * k)))
        trials.append({"multiplier": k, "logloss": logloss(g.y[mask], r.pred[mask])})
    best = min(trials, key=lambda t: t["logloss"])
    info = {"used": best["multiplier"] is not None, "alpha": float(alpha), "beta_lp_per_skill_unit": float(beta),
            "lp_noise_sd": float(np.sqrt(sigma2)), "observations": int(sel.sum()), "trials": trials}
    if best["multiplier"] is None:
        return params, info
    return params.with_(lp=(float(alpha), float(beta), base_var * best["multiplier"])), info
