from dataclasses import dataclass

import numpy as np
import pandas as pd
from numba import njit

from .data import Games, History, own_result

CHANNELS = ("gold", "result", "deaths")
LEVELS = (("low", "middle", "high"), ("loss", "win"), ("low", "middle", "high"))
BREAK_HOURS = 2.0
SHORT_GAP_HOURS = 1.0
PRIOR_GAMES = 5.0
VARIANTS = ("no Delta", "Delta", "Delta + previous result", "Delta + previous result + gap")


@dataclass
class HMMParams:

    pi: np.ndarray
    A: np.ndarray
    B: np.ndarray


@dataclass
class Sequences:

    order: np.ndarray
    obs: np.ndarray
    start: np.ndarray
    first: np.ndarray
    inputs: np.ndarray | None = None

    @property
    def u(self) -> np.ndarray:
        return np.zeros(len(self.start), dtype=np.int64) if self.inputs is None else self.inputs


def _relative(rate, role, won, player, fit_rows):
    key = role * 2 + won
    mean = np.array([np.nanmean(rate[fit_rows & (key == k)]) for k in range(10)])
    sd = np.array([np.nanstd(rate[fit_rows & (key == k)]) for k in range(10)])
    z = (rate - mean[key]) / sd[key]
    df = pd.DataFrame({"player": player, "z": np.nan_to_num(z)})
    past = df.groupby("player")["z"].cumsum() - df["z"]
    n_past = df.groupby("player").cumcount()
    return z - past.to_numpy() / (n_past.to_numpy() + PRIOR_GAMES)


def form_sequences(g: Games, hist: History, n_fit: int, variant: str = "Delta") -> Sequences:
    n = len(g)
    order = np.lexsort((np.repeat(np.arange(n), 10), g.player.ravel()))
    player = g.player.ravel()[order]
    role = np.tile(np.arange(10) % 5, n)[order]
    won = own_result(g).ravel().astype(np.int64)[order]
    fit_rows = (np.repeat(np.arange(n), 10) < n_fit)[order]
    obs = np.full((n * 10, 3), -1, dtype=np.int64)
    obs[:, 1] = won
    if g.gold is not None and g.minutes is not None:
        minutes = np.where(g.minutes > 0, g.minutes, np.nan).ravel()[order]
        for col, raw in ((0, g.gold), (2, g.deaths)):
            rel = _relative(raw.ravel()[order] / minutes, role, won, player, fit_rows)
            cuts = np.nanquantile(rel[fit_rows], [1 / 3, 2 / 3])
            obs[:, col] = np.where(np.isfinite(rel), np.digitize(rel, cuts), -1)
    first = np.r_[True, player[1:] != player[:-1]]
    gap = hist.gap.ravel()[order]
    start = first if variant == "no Delta" else first | (gap > BREAK_HOURS)
    inputs = np.zeros(n * 10, dtype=np.int64)
    if "previous result" in variant:
        inputs = np.r_[0, won[:-1]].astype(np.int64)
    if variant.endswith("gap"):
        inputs = inputs * 2 + (gap > SHORT_GAP_HOURS)
    return Sequences(order=order, obs=obs, start=start, first=first, inputs=inputs)


@njit(cache=True)
def emission_lik(obs, B):
    n = obs.shape[0]
    lik = np.ones((n, 2))
    for t in range(n):
        for e in range(obs.shape[1]):
            o = obs[t, e]
            if o >= 0:
                lik[t, 0] *= B[e, 0, o]
                lik[t, 1] *= B[e, 1, o]
    return lik


@njit(cache=True)
def _forward_backward(lik, start, u, pi, A):
    n = lik.shape[0]
    alpha = np.empty((n, 2))
    scale = np.empty(n)
    predicted = np.empty((n, 2))
    for t in range(n):
        if start[t]:
            predicted[t, 0], predicted[t, 1] = pi[0], pi[1]
        else:
            a = A[u[t]]
            predicted[t, 0] = alpha[t - 1, 0] * a[0, 0] + alpha[t - 1, 1] * a[1, 0]
            predicted[t, 1] = alpha[t - 1, 0] * a[0, 1] + alpha[t - 1, 1] * a[1, 1]
        a0 = predicted[t, 0] * lik[t, 0]
        a1 = predicted[t, 1] * lik[t, 1]
        scale[t] = a0 + a1
        alpha[t, 0] = a0 / scale[t]
        alpha[t, 1] = a1 / scale[t]
    beta = np.ones((n, 2))
    xi = np.zeros(A.shape)
    for t in range(n - 2, -1, -1):
        if start[t + 1]:
            continue
        k = u[t + 1]
        a = A[k]
        b0 = lik[t + 1, 0] * beta[t + 1, 0]
        b1 = lik[t + 1, 1] * beta[t + 1, 1]
        beta[t, 0] = (a[0, 0] * b0 + a[0, 1] * b1) / scale[t + 1]
        beta[t, 1] = (a[1, 0] * b0 + a[1, 1] * b1) / scale[t + 1]
        for i in range(2):
            xi[k, i, 0] += alpha[t, i] * a[i, 0] * b0 / scale[t + 1]
            xi[k, i, 1] += alpha[t, i] * a[i, 1] * b1 / scale[t + 1]
    gamma = alpha * beta
    return gamma, xi, np.log(scale).sum(), predicted, alpha


def _stacked(A, u, n):
    A3 = np.ascontiguousarray(A[None] if A.ndim == 2 else A)
    return A3, (np.zeros(n, dtype=np.int64) if u is None else np.asarray(u, dtype=np.int64))


def forward_backward(lik, start, pi, A, u=None):
    A3, u = _stacked(A, u, len(start))
    gamma, xi, ll, predicted, alpha = _forward_backward(lik, start, u, pi, A3)
    return gamma, (xi[0] if A.ndim == 2 else xi), ll, predicted, alpha


def viterbi(lik, start, pi, A, u=None):
    A3, u = _stacked(A, u, len(start))
    return _viterbi(lik, start, u, pi, A3)


@njit(cache=True)
def _viterbi(lik, start, u, pi, A):
    n = lik.shape[0]
    delta = np.empty((n, 2))
    back = np.zeros((n, 2), dtype=np.int64)
    logA = np.log(A)
    for t in range(n):
        if start[t]:
            delta[t, 0] = np.log(pi[0]) + np.log(lik[t, 0])
            delta[t, 1] = np.log(pi[1]) + np.log(lik[t, 1])
            continue
        for j in range(2):
            from0 = delta[t - 1, 0] + logA[u[t], 0, j]
            from1 = delta[t - 1, 1] + logA[u[t], 1, j]
            back[t, j] = 0 if from0 >= from1 else 1
            delta[t, j] = max(from0, from1) + np.log(lik[t, j])
    path = np.empty(n, dtype=np.int64)
    t = n - 1
    while t >= 0:
        end = t
        while not start[t]:
            t -= 1
        path[end] = 0 if delta[end, 0] >= delta[end, 1] else 1
        for u in range(end, t, -1):
            path[u - 1] = back[u, path[u]]
        t -= 1
    return path


def m_step(gamma, xi, obs, start, n_levels=(3, 2, 3), prior: float = 1.0, toward: HMMParams | None = None,
           strength: float = 0.0) -> HMMParams:
    if toward is None:
        toward = HMMParams(pi=np.zeros(2), A=np.zeros(xi.shape), B=np.zeros((obs.shape[1], 2, max(n_levels))))
    pi = gamma[start].sum(axis=0) + prior + strength * toward.pi
    A = xi + prior + strength * toward.A
    B = np.zeros((obs.shape[1], 2, max(n_levels)))
    for e, k in enumerate(n_levels):
        for level in range(k):
            B[e, :, level] = gamma[obs[:, e] == level].sum(axis=0) + prior + strength * toward.B[e, :, level]
        B[e, :, :k] /= B[e, :, :k].sum(axis=1, keepdims=True)
    return HMMParams(pi=pi / pi.sum(), A=A / A.sum(axis=-1, keepdims=True), B=B)


def random_params(rng, n_levels=(3, 2, 3), n_inputs: int = 1) -> HMMParams:
    B = np.zeros((len(n_levels), 2, max(n_levels)))
    for e, k in enumerate(n_levels):
        B[e, :, :k] = rng.dirichlet(np.ones(k), size=2)
    A = rng.dirichlet([1.0, 1.0], size=(n_inputs, 2))
    return HMMParams(pi=rng.dirichlet([1.0, 1.0]), A=A[0] if n_inputs == 1 else A, B=B)


def performance_score(p: HMMParams) -> np.ndarray:
    levels = np.arange(3)
    return p.B[0, :, :3] @ levels - p.B[2, :, :3] @ levels


def _label_tilted_as_1(p: HMMParams) -> HMMParams:
    score = performance_score(p)
    if score[1] <= score[0]:
        return p
    swap = [1, 0]
    return HMMParams(pi=p.pi[swap], A=p.A[..., swap, :][..., swap], B=p.B[:, swap, :])


def baum_welch(obs, start, init: HMMParams, u=None, n_iter: int = 200, tol: float = 1e-7,
               toward: HMMParams | None = None, strength: float = 0.0):
    p, trace = init, []
    for _ in range(n_iter):
        gamma, xi, ll, _, _ = forward_backward(emission_lik(obs, p.B), start, p.pi, p.A, u)
        trace.append(float(ll))
        p = m_step(gamma, xi, obs, start, toward=toward, strength=strength)
        if len(trace) > 1 and trace[-1] - trace[-2] < tol * abs(trace[-2]):
            break
    trace.append(float(forward_backward(emission_lik(obs, p.B), start, p.pi, p.A, u)[2]))
    return p, trace


def learn_form(seq: Sequences, fit_rows: np.ndarray, restarts: int = 5, seed: int = 0):
    rows = np.flatnonzero(fit_rows)
    obs, start, u = seq.obs[rows], seq.start[rows].copy(), seq.u[rows]
    start[0] = True
    rng = np.random.default_rng(seed)
    best, best_ll, runs = None, -np.inf, []
    for _ in range(restarts):
        p, trace = baum_welch(obs, start, random_params(rng, n_inputs=int(seq.u.max()) + 1), u)
        runs.append(trace)
        if trace[-1] > best_ll:
            best, best_ll = p, trace[-1]
    return _label_tilted_as_1(best), {"best_loglik": float(best_ll), "restarts": runs}


def infer_form(seq: Sequences, p: HMMParams, shape) -> dict:
    lik = emission_lik(seq.obs, p.B)
    gamma, _, _, predicted, _ = forward_backward(lik, seq.start, p.pi, p.A, seq.u)
    path = viterbi(lik, seq.start, p.pi, p.A, seq.u)
    out = {}
    for name, values in (("p_tilted_before", predicted[:, 1]), ("p_tilted_smoothed", gamma[:, 1]),
                         ("viterbi", path.astype(np.float64))):
        flat = np.empty(len(values))
        flat[seq.order] = values
        out[name] = flat.reshape(shape)
    return out


def placebo_sequences(seq: Sequences, seed: int = 0) -> Sequences:
    rng = np.random.default_rng(seed)
    idx = np.arange(len(seq.start))
    first = np.maximum.accumulate(np.where(seq.first, idx, 0))
    pick = first + (rng.random(len(idx)) * (idx - first + 1)).astype(np.int64)
    return Sequences(order=seq.order, obs=seq.obs[pick], start=seq.start, first=seq.first, inputs=seq.inputs)


def predictive_loglik(seq: Sequences, p: HMMParams) -> np.ndarray:
    lik = emission_lik(seq.obs, p.B)
    predicted = forward_backward(lik, seq.start, p.pi, p.A, seq.u)[3]
    return np.log((predicted * lik).sum(axis=1))
