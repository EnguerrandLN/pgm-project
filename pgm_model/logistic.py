import numpy as np
from scipy import optimize, sparse
from scipy.special import expit, log_expit

from .data import SIGN, Games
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


class DraftModel:

    def __init__(self, champ_l2: float = 1.0, matchup_l2: float = 10.0, matchups: bool = True,
                 scales=(0.3, 1.0, 3.0, 10.0)):
        self.champ_l2 = champ_l2
        self.matchup_l2 = matchup_l2
        self.matchups = matchups
        self.scales = scales
        self.keys_ = None
        self.n_champs = 0
        self.coef_ = None
        self.bias_ = 0.0

    def _design(self, champ: np.ndarray) -> sparse.csr_matrix:
        n = champ.shape[0]
        rows = np.repeat(np.arange(n), 10)
        cols = champ.ravel() * 5 + np.tile(np.arange(10) % 5, n)
        parts = [sparse.csr_matrix((np.tile(SIGN, n), (rows, cols)), shape=(n, self.n_champs * 5))]
        if self.matchups:
            keys, signs = [], []
            for r in range(5):
                a, b = champ[:, r], champ[:, r + 5]
                lo, hi = np.minimum(a, b), np.maximum(a, b)
                keys.append((r * self.n_champs + lo) * self.n_champs + hi)
                signs.append(np.where(a < b, 1.0, np.where(a > b, -1.0, 0.0)))
            keys, signs = np.concatenate(keys), np.concatenate(signs)
            rows = np.tile(np.arange(n), 5)
            if self.keys_ is None:
                self.keys_ = np.unique(keys[signs != 0])
            pos = np.searchsorted(self.keys_, keys)
            known = (pos < len(self.keys_)) & (signs != 0)
            known[known] = self.keys_[pos[known]] == keys[known]
            parts.append(sparse.csr_matrix(
                (signs[known], (rows[known], pos[known])), shape=(n, len(self.keys_))
            ))
        return sparse.hstack(parts).tocsr()

    def fit(self, g: Games, mask: np.ndarray) -> "DraftModel":
        idx = np.flatnonzero(mask)
        self.n_champs, self.keys_ = g.n_champs, None
        X = self._design(g.champ[idx])
        n_cr = self.n_champs * 5
        base = np.concatenate([np.full(n_cr, self.champ_l2), np.full(X.shape[1] - n_cr, self.matchup_l2)])
        pen = select_l2(X, g.y[idx], None, [base * s for s in self.scales])
        self.coef_, self.bias_ = fit_logistic(X, g.y[idx], None, pen, intercept=True)
        return self

    def logit(self, g: Games) -> np.ndarray:
        return self._design(g.champ) @ self.coef_ + self.bias_

    def champion_role_strength(self) -> np.ndarray:
        return self.coef_[: self.n_champs * 5].reshape(self.n_champs, 5)


def cross_fitted_draft(g: Games, fit: np.ndarray, n_folds: int = 5) -> tuple[DraftModel, np.ndarray]:
    draft = DraftModel().fit(g, fit)
    d = draft.logit(g)
    for fold in np.array_split(np.flatnonzero(fit), n_folds):
        others = fit.copy()
        others[fold] = False
        d[fold] = DraftModel().fit(g, others).logit(g)[fold]
    return draft, d


class StaticSkill:

    def __init__(self, l2_grid=(1.0, 3.0, 10.0, 30.0)):
        self.l2_grid = l2_grid
        self.coef_ = None

    @staticmethod
    def _design(g: Games) -> sparse.csr_matrix:
        n = len(g)
        rows = np.repeat(np.arange(n), 10)
        return sparse.csr_matrix((np.tile(SIGN, n), (rows, g.player.ravel())), shape=(n, g.n_players))

    def fit(self, g: Games, offset: np.ndarray, mask: np.ndarray) -> "StaticSkill":
        idx = np.flatnonzero(mask)
        X = self._design(g)[idx]
        l2 = select_l2(X, g.y[idx], offset[idx], self.l2_grid, intercept=False)
        self.coef_, _ = fit_logistic(X, g.y[idx], offset[idx], l2, intercept=False)
        return self

    def logit(self, g: Games, offset: np.ndarray) -> np.ndarray:
        return self._design(g) @ self.coef_ + offset
