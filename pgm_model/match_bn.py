from dataclasses import dataclass, field

import numpy as np
from scipy.special import expit
from sklearn.ensemble import RandomForestClassifier

from .data import LIFETIME_EDGES, LIFETIME_LABELS, team_diff
from .evaluate import logloss
from .logistic import fit_logistic

P_FUNCTIONS = ("linear", "mastery bins")
Y_FUNCTIONS = ("logistic", "random forest")


def team_sum(x: np.ndarray, side: str) -> np.ndarray:
    return x[:, :5].sum(axis=1) if side == "blue" else x[:, 5:].sum(axis=1)


def mastery_bins(games: np.ndarray) -> np.ndarray:
    return np.digitize(games, LIFETIME_EDGES)


@dataclass
class MatchModel:

    inputs: tuple = ("D", "S", "Z", "M")
    p_function: str = "linear"
    y_function: str = "logistic"
    names_: list = field(default_factory=list)
    coef_: np.ndarray | None = None
    bias_: float = 0.0
    forest_: RandomForestClassifier | None = None

    @property
    def label(self) -> str:
        return f"P {self.p_function}, Y {self.y_function}"

    def _components(self, nodes: dict) -> tuple[list[str], list[np.ndarray]]:
        names, parts = [], []
        for name in self.inputs:
            if name == "M" and self.p_function == "mastery bins":
                bins = mastery_bins(nodes["M games"])
                for b, label in enumerate(LIFETIME_LABELS[:-1]):
                    names.append(f"M: {label}")
                    parts.append((bins == b).astype(np.float64))
            elif name != "D":
                names.append(name)
                parts.append(nodes[name])
        return names, parts

    def features(self, nodes: dict) -> np.ndarray:
        names, parts = self._components(nodes)
        cols, self.names_ = [], []
        if "D" in self.inputs:
            cols.append(nodes["D"])
            self.names_.append("D")
        for name, x in zip(names, parts):
            if self.y_function == "logistic":
                cols.append(team_diff(x))
                self.names_.append(name)
            else:
                cols += [team_sum(x, "blue"), team_sum(x, "red")]
                self.names_ += [f"{name} blue", f"{name} red"]
        return np.column_stack(cols)

    def fit(self, nodes: dict, y: np.ndarray, mask: np.ndarray) -> "MatchModel":
        X = self.features(nodes)[mask]
        if self.y_function == "logistic":
            self.coef_, self.bias_ = fit_logistic(X, y[mask], l2=1.0)
        else:
            self.forest_ = RandomForestClassifier(n_estimators=300, min_samples_leaf=200, max_features=0.5,
                                                  n_jobs=-1, random_state=0).fit(X, y[mask])
        return self

    def predict(self, nodes: dict) -> np.ndarray:
        X = self.features(nodes)
        if self.y_function == "logistic":
            return expit(X @ self.coef_ + self.bias_)
        return self.forest_.predict_proba(X)[:, 1]

    def player_function(self, nodes: dict) -> np.ndarray:
        w = dict(zip(self.names_, self.coef_))
        names, parts = self._components(nodes)
        return sum(w[name] * x for name, x in zip(names, parts))

    def weights(self) -> dict:
        if self.coef_ is None:
            return {}
        return {name: float(w) for name, w in zip(self.names_, self.coef_)} | {"blue side": float(self.bias_)}


def select_match_model(nodes: dict, y: np.ndarray, train: np.ndarray, valid_frac: float = 0.2):
    idx = np.flatnonzero(train)
    cut = idx[int(len(idx) * (1 - valid_frac))]
    fit_part = train & (np.arange(len(y)) < cut)
    valid = train & (np.arange(len(y)) >= cut)
    scores = {}
    for p_function in P_FUNCTIONS:
        for y_function in Y_FUNCTIONS:
            m = MatchModel(p_function=p_function, y_function=y_function).fit(nodes, y, fit_part)
            scores[m.label] = logloss(y[valid], m.predict(nodes)[valid])
    best = min(scores, key=scores.get)
    return best, scores
