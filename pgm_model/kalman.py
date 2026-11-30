from dataclasses import dataclass

import numpy as np
from numba import njit


@dataclass
class Chains:

    prev: np.ndarray
    next: np.ndarray
    start: np.ndarray


def build_chains(key: np.ndarray) -> Chains:
    key = np.asarray(key).ravel()
    order = np.lexsort((np.arange(len(key)), key))
    same = key[order[1:]] == key[order[:-1]]
    nxt = np.full(len(key), -1, dtype=np.int64)
    prv = np.full(len(key), -1, dtype=np.int64)
    nxt[order[:-1][same]] = order[1:][same]
    prv[order[1:][same]] = order[:-1][same]
    return Chains(prev=prv, next=nxt, start=prv < 0)


@dataclass
class SSMParams:

    a: float = 1.0
    b: float = 0.0
    c: float = 1.0
    q: float = 0.01
    r: float = 1.0
    mu0: float = 0.0
    var0: float = 1.0


@njit(cache=True)
def kalman_filter(prev, y, a, b, c, q, r, mu0, var0):
    n = len(y)
    m_pre = np.empty(n)
    v_pre = np.empty(n)
    m_post = np.empty(n)
    v_post = np.empty(n)
    loglik = 0.0
    for j in range(n):
        p = prev[j]
        if p < 0:
            m_pre[j] = mu0
            v_pre[j] = var0
        else:
            m_pre[j] = a * m_post[p] + b
            v_pre[j] = a * a * v_post[p] + q
        if np.isnan(y[j]):
            m_post[j] = m_pre[j]
            v_post[j] = v_pre[j]
            continue
        s = c * c * v_pre[j] + r
        gain = v_pre[j] * c / s
        innovation = y[j] - c * m_pre[j]
        m_post[j] = m_pre[j] + gain * innovation
        v_post[j] = (1.0 - gain * c) * v_pre[j]
        loglik += -0.5 * (np.log(2.0 * np.pi * s) + innovation * innovation / s)
    return m_pre, v_pre, m_post, v_post, loglik


@njit(cache=True)
def rts_smoother(nxt, m_pre, v_pre, m_post, v_post, a):
    n = len(nxt)
    m_s = m_post.copy()
    v_s = v_post.copy()
    lag = np.zeros(n)
    for j in range(n - 1, -1, -1):
        k = nxt[j]
        if k >= 0:
            gain = v_post[j] * a / v_pre[k]
            m_s[j] = m_post[j] + gain * (m_s[k] - m_pre[k])
            v_s[j] = v_post[j] + gain * gain * (v_s[k] - v_pre[k])
            lag[j] = gain * v_s[k]
    return m_s, v_s, lag


def m_step_dynamics(chains: Chains, m_s, v_s, lag, a: float = 1.0, b: float = 0.0, mu0: float = 0.0,
                    fit_a: bool = True, fit_b: bool = False, fit_mu0: bool = True) -> dict:
    j = np.flatnonzero(chains.next >= 0)
    k = chains.next[j]
    x, x1 = m_s[j], m_s[k]
    xx = v_s[j] + x ** 2
    x1x = lag[j] + x1 * x
    x1x1 = v_s[k] + x1 ** 2
    if fit_b:
        a, b = np.linalg.solve([[xx.sum(), x.sum()], [x.sum(), len(j)]], [x1x.sum(), x1.sum()])
    elif fit_a:
        a = (x1x.sum() - b * x.sum()) / xx.sum()
    a, b = float(a), float(b)
    q = float(np.mean(x1x1 - 2.0 * a * x1x - 2.0 * b * x1 + a * a * xx + 2.0 * a * b * x + b * b))
    first = chains.start
    mu0 = float(m_s[first].mean()) if fit_mu0 else mu0
    var0 = float(np.mean(v_s[first] + (m_s[first] - mu0) ** 2))
    return {"a": a, "b": b, "q": max(q, 1e-8), "mu0": mu0, "var0": max(var0, 1e-8)}


def m_step_emission(y, m_s, v_s) -> dict:
    ok = np.isfinite(y)
    y, m, xx = y[ok], m_s[ok], v_s[ok] + m_s[ok] ** 2
    c = float((y * m).sum() / xx.sum())
    r = float(np.mean(y * y - 2.0 * c * y * m + c * c * xx))
    return {"c": c, "r": max(r, 1e-8)}


def run_kalman(y: np.ndarray, chains: Chains, p: SSMParams):
    return kalman_filter(chains.prev, y, p.a, p.b, p.c, p.q, p.r, p.mu0, p.var0)


def fit_ssm(y: np.ndarray, chains: Chains, init: SSMParams, fixed: tuple = (), n_iter: int = 300,
            tol: float = 1e-7):
    p = init
    trace = []
    for _ in range(n_iter):
        m_pre, v_pre, m_post, v_post, ll = run_kalman(y, chains, p)
        trace.append(float(ll))
        m_s, v_s, lag = rts_smoother(chains.next, m_pre, v_pre, m_post, v_post, p.a)
        new = m_step_dynamics(chains, m_s, v_s, lag, a=p.a, b=p.b, mu0=p.mu0, fit_a="a" not in fixed,
                              fit_b="b" not in fixed, fit_mu0="mu0" not in fixed)
        new |= m_step_emission(y, m_s, v_s)
        new |= {k: getattr(p, k) for k in fixed}
        p = SSMParams(**new)
        if len(trace) > 1 and abs(trace[-1] - trace[-2]) < tol * abs(trace[-2]):
            break
    ll = run_kalman(y, chains, p)[4]
    trace.append(float(ll))
    return p, trace
