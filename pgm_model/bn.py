import itertools
import string

import numpy as np
from scipy.special import gammaln


class DiscreteBN:

    def __init__(self, names: list[str], card: list[int]):
        self.names = list(names)
        self.card = np.asarray(card, dtype=np.int64)
        self.parents: dict[int, tuple[int, ...]] = {v: () for v in range(len(names))}
        self.cpts: dict[int, np.ndarray] = {}

    def index(self, name: str) -> int:
        return self.names.index(name)

    def set_parents(self, child: str, parents: list[str]) -> None:
        self.parents[self.index(child)] = tuple(self.index(p) for p in parents)

    def edges(self) -> list[tuple[str, str]]:
        return [(self.names[p], self.names[c]) for c, ps in self.parents.items() for p in ps]

    def _config_index(self, data: np.ndarray, parents: tuple[int, ...]) -> np.ndarray:
        idx = np.zeros(len(data), dtype=np.int64)
        for p in parents:
            idx = idx * self.card[p] + data[:, p]
        return idx

    def _counts(self, data: np.ndarray, child: int, parents: tuple[int, ...]) -> np.ndarray:
        q = int(np.prod(self.card[list(parents)])) if parents else 1
        counts = np.zeros((q, self.card[child]))
        np.add.at(counts, (self._config_index(data, parents), data[:, child]), 1.0)
        return counts

    def family_score(self, data: np.ndarray, child: int, parents: tuple[int, ...],
                     kind: str = "bdeu", ess: float = 10.0) -> float:
        counts = self._counts(data, child, parents)
        q, r = counts.shape
        nj = counts.sum(axis=1)
        if kind == "bic":
            with np.errstate(divide="ignore", invalid="ignore"):
                ll = np.nansum(counts * np.log(counts / nj[:, None]))
            return float(ll - 0.5 * np.log(len(data)) * q * (r - 1))
        a_j, a_jk = ess / q, ess / (q * r)
        return float(np.sum(gammaln(a_j) - gammaln(a_j + nj)) + np.sum(gammaln(a_jk + counts) - gammaln(a_jk)))

    def score(self, data: np.ndarray, kind: str = "bdeu", ess: float = 10.0) -> float:
        return sum(self.family_score(data, c, ps, kind, ess) for c, ps in self.parents.items())

    def _is_acyclic(self, parents: dict[int, tuple[int, ...]]) -> bool:
        state = {}

        def visit(v):
            if state.get(v) == 1:
                return False
            if state.get(v) == 2:
                return True
            state[v] = 1
            ok = all(visit(p) for p in parents[v])
            state[v] = 2
            return ok

        return all(visit(v) for v in parents)

    def hill_climb(self, data: np.ndarray, kind: str = "bdeu", ess: float = 10.0,
                   max_parents: int = 3, max_iter: int = 200,
                   sinks: tuple[str, ...] = ()) -> list[float]:
        cache: dict = {}
        sink = {self.index(n) for n in sinks}

        def fam(c, ps):
            key = (c, tuple(sorted(ps)))
            if key not in cache:
                cache[key] = self.family_score(data, c, key[1], kind, ess)
            return cache[key]

        history = [sum(fam(c, ps) for c, ps in self.parents.items())]
        V = len(self.names)
        for _ in range(max_iter):
            best_gain, best_move = 1e-9, None
            for u, v in itertools.permutations(range(V), 2):
                pv = self.parents[v]
                moves = []
                if u in pv:
                    without_u = tuple(p for p in pv if p != u)
                    moves.append({v: without_u})
                    if v not in sink and len(self.parents[u]) < max_parents:
                        moves.append({v: without_u, u: self.parents[u] + (v,)})
                elif u not in sink and len(pv) < max_parents:
                    moves.append({v: pv + (u,)})
                for move in moves:
                    trial = dict(self.parents)
                    trial.update(move)
                    gain = sum(fam(c, ps) - fam(c, self.parents[c]) for c, ps in move.items())
                    if gain > best_gain and self._is_acyclic(trial):
                        best_gain, best_move = gain, trial
            if best_move is None:
                break
            self.parents = best_move
            history.append(history[-1] + best_gain)
        return history

    def fit(self, data: np.ndarray, ess: float = 1.0) -> "DiscreteBN":
        for c, ps in self.parents.items():
            counts = self._counts(data, c, ps)
            q, r = counts.shape
            post = counts + ess / (q * r)
            self.cpts[c] = post / post.sum(axis=1, keepdims=True)
        return self

    def predict_proba(self, data: np.ndarray, target: str) -> np.ndarray:
        t = self.index(target)
        logp = np.zeros((len(data), self.card[t]))
        for val in range(self.card[t]):
            d = data.copy()
            d[:, t] = val
            for c, ps in self.parents.items():
                if c == t or t in ps:
                    logp[:, val] += np.log(self.cpts[c][self._config_index(d, ps), d[:, c]])
        logp -= logp.max(axis=1, keepdims=True)
        p = np.exp(logp)
        return p / p.sum(axis=1, keepdims=True)

    def query(self, target: str, evidence: dict[str, int] | None = None) -> np.ndarray:
        evidence = {self.index(k): v for k, v in (evidence or {}).items()}
        t = self.index(target)
        factors = []
        for c, ps in self.parents.items():
            vars_ = list(ps) + [c]
            table = self.cpts[c].reshape([self.card[v] for v in vars_])
            for v in list(vars_):
                if v in evidence:
                    ax = vars_.index(v)
                    table = np.take(table, evidence[v], axis=ax)
                    vars_.pop(ax)
            factors.append((vars_, table))
        hidden = [v for v in range(len(self.names)) if v != t and v not in evidence]
        for v in hidden:
            involved = [f for f in factors if v in f[0]]
            factors = [f for f in factors if v not in f[0]]
            vars_, table = _product(involved)
            ax = vars_.index(v)
            factors.append((vars_[:ax] + vars_[ax + 1:], table.sum(axis=ax)))
        vars_, table = _product(factors)
        dist = table.reshape(-1) if vars_ == [t] else table
        return dist / dist.sum()


def _product(factors: list[tuple[list[int], np.ndarray]]) -> tuple[list[int], np.ndarray]:
    letters = {}
    for vars_, _ in factors:
        for v in vars_:
            letters.setdefault(v, string.ascii_letters[len(letters)])
    out_vars = list(letters)
    spec = ",".join("".join(letters[v] for v in vs) for vs, _ in factors)
    spec += "->" + "".join(letters[v] for v in out_vars)
    return out_vars, np.einsum(spec, *[t for _, t in factors])
