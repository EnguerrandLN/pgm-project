import json
from pathlib import Path

import numpy as np

from .data import LIFETIME_EDGES, LIFETIME_LABELS, ROLES, Games, History
from .logistic import DraftModel
from .match_bn import MatchModel

STEPS = (("draft", "D only"), ("+ skill", "D + S"), ("+ mastery", "D + S + M"))


def _r(x, digits: int = 4):
    return np.round(np.asarray(x, dtype=np.float64), digits).tolist()


def _network(m: MatchModel, label: str, metrics: dict) -> dict:
    return {"label": label, "inputs": list(m.inputs), "p_function": m.p_function,
            "weights": {k: round(float(v), 5) for k, v in m.weights().items()},
            "test_accuracy": metrics["accuracy"], "test_auc": metrics["auc"], "test_logloss": metrics["logloss"]}


def app_data(g: Games, split: dict, hist: History, nodes: dict, skill_var: np.ndarray, models: dict, best: str,
             draft: DraftModel, results: dict, names: dict | None = None, n_matches: int = 800,
             seed: int = 0) -> dict:
    n = g.n_champs
    fit = split["warmup"] | split["train"]
    counts = np.zeros((n, 5))
    np.add.at(counts, (g.champ[fit].ravel(), np.tile(np.arange(10) % 5, int(fit.sum()))), 1)
    coef = draft.coef_[n * 5:]
    keep = np.abs(coef) > 1e-4
    lane, rest = np.divmod(draft.keys_[keep], n * n)
    lo, hi = np.divmod(rest, n)

    full = best if models[best].y_function == "logistic" else "Full model, P mastery bins, Y logistic"
    metrics = results["test_metrics"]
    networks = [_network(models[key], label, metrics[key]) for label, key in STEPS]
    networks.append(_network(models[full], "+ form (full graph)", metrics[full]))

    rng = np.random.default_rng(seed)
    pick = np.sort(rng.choice(np.flatnonzero(split["test"]), min(n_matches, int(split["test"].sum())),
                              replace=False))
    gap = np.where(np.isfinite(hist.gap), hist.gap, -1.0)
    slot_fields = {"champ": g.champ, "S": nodes["S"], "S_sd": np.sqrt(skill_var), "Z": nodes["Z"],
                   "M": nodes["M games"], "games": hist.n_games, "prev": hist.prev_res, "streak": hist.streak,
                   "gap": gap, "complete": (np.ones(g.champ.shape, bool) if g.complete is None else g.complete)}
    p_full = models[full].predict({k: v[pick] for k, v in nodes.items()})
    matches = [{"y": int(g.y[i]), "p": round(float(p), 4),
                "slots": [[_r(v[i, s], 3) if np.asarray(v).dtype.kind == "f" else int(v[i, s])
                           for v in slot_fields.values()] for s in range(10)]} for i, p in zip(pick, p_full)]

    test_slots = np.repeat(split["test"], 10).reshape(-1, 10)
    champ_names = [(names or {}).get(int(cid), f"Champion {k + 1}") for k, cid in enumerate(g.champ_ids)]
    return {
        "roles": list(ROLES),
        "champions": {"names": champ_names, "ids": [int(c) for c in g.champ_ids], "counts": counts.astype(int).tolist()},
        "draft": {"bias": round(float(draft.bias_), 5), "theta": _r(draft.champion_role_strength(), 5),
                  "matchups": np.column_stack([lane, lo, hi]).astype(int).tolist(), "matchup_w": _r(coef[keep], 5)},
        "networks": networks,
        "mastery_bins": {"edges": list(LIFETIME_EDGES), "labels": list(LIFETIME_LABELS)},
        "population": {
            "skill_quantiles": _r(np.quantile(nodes["S"][test_slots], np.linspace(0, 1, 101))),
            "tilt_quantiles": _r(np.quantile(nodes["Z"][test_slots], [0.05, 0.5, 0.95])),
            "mastery_median": float(np.median(nodes["M games"][test_slots])),
        },
        "summary": {"games": int(len(g)), "players": int(g.n_players), "test_games": int(split["test"].sum()),
                    "points_per_game": (results["mastery_ssm"]["params"] or {}).get("c"),
                    "form_transitions": results["form_hmm"]["A"], "form_pi": results["form_hmm"]["pi"]},
        "confidence": results.get("confidence", {}).get("full"),
        "slot_fields": list(slot_fields),
        "matches": matches,
    }


def write_app_data(path: Path, data: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("window.PGM_DATA = " + json.dumps(data, separators=(",", ":")) + ";\n", encoding="utf-8")
