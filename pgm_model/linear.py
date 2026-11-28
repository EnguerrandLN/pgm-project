import numpy as np
from scipy import optimize, sparse
from scipy.special import expit, log_expit

from .evaluate import logloss


def fit_logistic(X, y, offset=None, l2=1.0, intercept: bool = True, maxiter: int = 1000):
    X = sparse.csr_matrix(X) if sparse.issparse(X) else np.asarray(X, dtype=np.float64)
    n, d = X.shape
    y = np.asarray(y, dtype=np.float64)
    off = np.zeros(n) if offset is None else np.asarray(offset, dtype=np.float64)
    pen = np.broadcast_to(np.asarray(l2, dtype=np.float64), (d,))
    k = d + int(intercept)

    def objective(w):
        z = X @ w[:d] + off
        if intercept:
            z = z + w[d]
        ll = np.sum(y * log_expit(z) + (1 - y) * log_expit(-z))
        r = y - expit(z)
        grad = np.empty(k)
        grad[:d] = -(X.T @ r) + pen * w[:d]
        if intercept:
            grad[d] = -r.sum()
        return -ll + 0.5 * np.sum(pen * w[:d] ** 2), grad

    res = optimize.minimize(objective, np.zeros(k), jac=True, method="L-BFGS-B", options={"maxiter": maxiter})
    return res.x[:d], (float(res.x[d]) if intercept else 0.0)


def select_l2(X, y, offset, penalties, intercept: bool = True, valid_frac: float = 0.2):
    n = X.shape[0]
    cut = int(n * (1 - valid_frac))
    off = np.zeros(n) if offset is None else np.asarray(offset, dtype=np.float64)
    best, best_ll = None, np.inf
    for pen in penalties:
        coef, b = fit_logistic(X[:cut], y[:cut], off[:cut], pen, intercept)
        ll = logloss(y[cut:], expit(X[cut:] @ coef + b + off[cut:]))
        if ll < best_ll:
            best, best_ll = pen, ll
    return best
