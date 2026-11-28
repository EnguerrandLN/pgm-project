import numpy as np
from scipy import sparse

from .data import SIGN, Games
from .linear import fit_logistic, select_l2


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
