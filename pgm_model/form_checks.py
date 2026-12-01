from pathlib import Path

import numpy as np

from .data import Games, History
from .evaluate import BLUE, INK2, ORANGE, _save, paired_bootstrap
from .form_hmm import (
    LEVELS,
    VARIANTS,
    HMMParams,
    Sequences,
    baum_welch,
    form_sequences,
    infer_form,
    learn_form,
    predictive_loglik,
)
from .match_bn import MatchModel

PRIOR_STRENGTHS = (10.0, 50.0, 200.0)
INPUT_LABELS = {
    "Delta + previous result": ("after a loss", "after a win"),
    "Delta + previous result + gap": ("after a loss, gap under 1 h", "after a loss, gap 1 to 2 h",
                                      "after a win, gap under 1 h", "after a win, gap 1 to 2 h"),
}


def iid_loglik(obs: np.ndarray, fit_rows: np.ndarray) -> np.ndarray:
    out = np.zeros(len(obs))
    for e, levels in enumerate(LEVELS):
        o = obs[:, e]
        seen = o >= 0
        counts = np.bincount(o[fit_rows & seen], minlength=len(levels)) + 1.0
        out[seen] += np.log(counts / counts.sum())[o[seen]]
    return out


def cluster_mean(values: np.ndarray, clusters: np.ndarray, n_boot: int = 1000, seed: int = 0) -> dict:
    _, inv = np.unique(clusters, return_inverse=True)
    sums, counts = np.bincount(inv, weights=values), np.bincount(inv).astype(np.float64)
    rng = np.random.default_rng(seed)
    k = len(sums)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, k, k), minlength=k)
        boots[b] = (w @ sums) / (w @ counts)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {"value": float(values.mean()), "low": float(lo), "high": float(hi), "players": int(k),
            "games": int(len(values))}


def compare_form_variants(g: Games, hist: History, n_fit: int, nodes: dict, y, train, test, restarts: int = 3,
                          log=print) -> dict:
    shape = g.player.shape
    complete = np.ones(shape, dtype=bool) if g.complete is None else g.complete
    ref_inputs = ("D", "S", "M")
    ref = MatchModel(inputs=ref_inputs).fit(nodes, y, train).predict(nodes)
    out, base, rows, players = {}, None, None, None
    for variant in VARIANTS:
        log(f"   form HMM variant: {variant}")
        seq = form_sequences(g, hist, n_fit, variant)
        game = seq.order // 10
        fit_rows = game < n_fit
        params, em = learn_form(seq, fit_rows, restarts=restarts)
        if base is None:
            base = iid_loglik(seq.obs, fit_rows)
            rows = test[game] & complete.ravel()[seq.order] & ~seq.first
            players = g.player.ravel()[seq.order][rows]
        z = infer_form(seq, params, shape)["p_tilted_before"]
        zn = nodes | {"Z": z}
        pred = MatchModel(inputs=ref_inputs + ("Z",)).fit(zn, y, train).predict(zn)
        out[variant] = {
            "pi": params.pi.tolist(), "A": params.A.tolist(), "best_loglik": em["best_loglik"],
            "next_game_loglik_gain": cluster_mean(predictive_loglik(seq, params)[rows] - base[rows], players),
            "p_tilted_5_and_95_percentiles": np.quantile(z[test], [0.05, 0.95]).tolist(),
            "match_gain": paired_bootstrap(y[test], pred[test], ref[test]),
        }
    return out


def per_player_form(g: Games, seq: Sequences, shared: HMMParams, n_fit: int, test, min_fit: int = 30) -> dict:
    game = seq.order // 10
    complete = np.ones(len(game), dtype=bool) if g.complete is None else g.complete.ravel()[seq.order]
    player = g.player.ravel()[seq.order]
    ll_shared = predictive_loglik(seq, shared)
    bounds = np.flatnonzero(np.r_[True, player[1:] != player[:-1], True])
    settings = {"own parameters": 0.0} | {f"own parameters, prior of strength {k:g}": k for k in PRIOR_STRENGTHS}
    gains = {name: [] for name in settings}
    clusters = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        sl = slice(a, b)
        fit = complete[sl] & (game[sl] < n_fit)
        ev = complete[sl] & test[game[sl]] & ~seq.first[sl]
        if fit.sum() < min_fit or not ev.any():
            continue
        sub = Sequences(order=seq.order[sl], obs=seq.obs[sl], start=seq.start[sl], first=seq.first[sl],
                        inputs=None if seq.inputs is None else seq.inputs[sl])
        idx = np.flatnonzero(fit)
        start = sub.start[idx].copy()
        start[0] = True
        for name, strength in settings.items():
            p, _ = baum_welch(sub.obs[idx], start, shared, sub.u[idx], n_iter=100,
                              toward=shared if strength else None, strength=strength)
            gains[name].append(predictive_loglik(sub, p)[ev] - ll_shared[sl][ev])
        clusters.append(np.full(int(ev.sum()), player[a]))
    if not clusters:
        return {"players": 0}
    clusters = np.concatenate(clusters)
    return {"players": int(len(np.unique(clusters))), "min_training_games": min_fit,
            "gain_vs_shared": {name: cluster_mean(np.concatenate(v), clusters) for name, v in gains.items()}}


def _ci(v: dict, scale: float = 1000.0) -> str:
    return f"{scale * v['value']:+.2f} [{scale * v['low']:+.2f}, {scale * v['high']:+.2f}]"


def form_check_lines(fc: dict) -> list[str]:
    v = fc["variants"]
    first = next(iter(v.values()))["next_game_loglik_gain"]
    lines = ["", "## Form HMM: does Delta help, shared or per-player parameters", "",
             "Each variant is learned on the warm-up and training games. Next game: log-likelihood of the gold, "
             "result and deaths levels of the next game given the previous games (forward algorithm), minus the "
             "same without hidden state (each emission drawn from its frequency), in thousandths of a nat per game, "
             f"on the test games of the players with a complete history ({first['games']} games, "
             f"{first['players']} players, intervals: bootstrap over the players). Match: log-loss gain of "
             "D + S + M + Z over D + S + M.", "",
             "| Variant | Next game (1e-3 nat) | Match log-loss gain | P(tilted) 5th to 95th percentile |",
             "|---|---|---|---|"]
    for name, r in v.items():
        m = r["match_gain"]
        lo, hi = r["p_tilted_5_and_95_percentiles"]
        lines.append(f"| {name} | {_ci(r['next_game_loglik_gain'])} | {m['gain']:.4f} [{m['low']:.4f}, "
                     f"{m['high']:.4f}] | {lo:.3f} to {hi:.3f} |")
    for name, labels in INPUT_LABELS.items():
        if name in v:
            A = np.array(v[name]["A"])
            lines += ["", f"Transitions of '{name}' inside a session:", "",
                      "| Previous game | P(tilted / normal before) | P(tilted / tilted before) |", "|---|---|---|"]
            lines += [f"| {lab} | {A[k, 0, 1]:.3f} | {A[k, 1, 1]:.3f} |" for k, lab in enumerate(labels)]
    pp = fc["per_player"]
    if pp.get("players"):
        lines += ["", f"Per-player parameters ('Delta' variant): Baum-Welch on the training games of each of the "
                      f"{pp['players']} players with at least {pp['min_training_games']} of them, started from the "
                      "shared parameters; the prior adds the shared parameters as pseudo-counts. Gain of the next "
                      "game log-likelihood over the shared parameters, thousandths of a nat per game:", ""]
        lines += [f"- {name}: {_ci(r)}" for name, r in pp["gain_vs_shared"].items()]
    return lines


def plot_form_checks(plt, out_dir: Path, fc: dict) -> None:
    v = fc["variants"]
    names = list(v)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    yk = np.arange(len(names))[::-1]
    for a, key, scale, color, label in ((ax, "next_game_loglik_gain", 1000, BLUE,
                                         "Next game log-likelihood gain (1e-3 nat per game)"),
                                        (ax2, "match_gain", 1000, ORANGE, "Match log-loss gain (1e-3)")):
        for yy, n in zip(yk, names):
            r = v[n][key]
            val = r["value"] if "value" in r else r["gain"]
            a.errorbar(scale * val, yy, xerr=[[scale * (val - r["low"])], [scale * (r["high"] - val)]], fmt="o",
                       color=color, capsize=3, elinewidth=1.5, markersize=7)
        a.axvline(0, color=INK2, linewidth=0.8)
        a.set_xlabel(label)
        a.grid(axis="y", visible=False)
    ax.set_yticks(yk, names)
    ax.set_title("Form HMM variants, 95% intervals", loc="left")
    ax2.set_title("Effect on the prediction of the match", loc="left")
    _save(fig, out_dir / "form_variants.png")
