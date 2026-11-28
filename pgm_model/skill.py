import itertools

import numpy as np
from scipy import sparse

from .data import SIGN, Games
from .evaluate import logloss
from .features import History
from .filtering import FilterParams, run_filter
from .linear import fit_logistic, select_l2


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


def tune_skill_filter(g: Games, hist: History, offset: np.ndarray, mask: np.ndarray,
                      var0_grid=(0.05, 0.1, 0.2, 0.4),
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
