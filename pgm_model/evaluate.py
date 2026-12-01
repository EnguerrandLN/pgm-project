import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from .data import Games, History


EPS = 1e-12


def logloss(y, p) -> float:
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1 - EPS)
    y = np.asarray(y, dtype=np.float64)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def metrics(y, p) -> dict[str, float]:
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    return {
        "logloss": logloss(y, p),
        "accuracy": float(np.mean((p > 0.5) == (y > 0.5))),
        "brier": float(np.mean((p - y) ** 2)),
        "auc": auc(y, p),
    }


def auc(y, score) -> float:
    y = np.asarray(y, dtype=np.float64)
    return float(roc_auc_score(y, score)) if 0 < y.mean() < 1 else float("nan")


def paired_bootstrap(y, p_new, p_ref, n_boot: int = 1000, seed: int = 0) -> dict[str, float]:
    y = np.asarray(y, dtype=np.float64)

    def per_game(p):
        p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1 - EPS)
        return -(y * np.log(p) + (1 - y) * np.log(1 - p))

    d = per_game(p_ref) - per_game(p_new)
    rng = np.random.default_rng(seed)
    boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)])
    return {"gain": float(d.mean()), "low": float(np.quantile(boots, 0.025)), "high": float(np.quantile(boots, 0.975))}


def calibration(y, p, n_bins: int = 10) -> list[dict[str, float]]:
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    edges = np.quantile(p, np.linspace(0, 1, n_bins + 1))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, n_bins - 1)
    out = []
    for b in range(n_bins):
        m = idx == b
        if m.any():
            out.append({"predicted": float(p[m].mean()), "observed": float(y[m].mean()), "n": int(m.sum())})
    return out


def describe_games(g: Games, hist: History) -> dict:
    counts = np.bincount(g.player.ravel(), minlength=g.n_players)
    has_prev = hist.prev_res >= 0
    streak = hist.streak[has_prev]
    out = {
        "games": len(g),
        "players": int(g.n_players),
        "champions": int(g.n_champs),
        "days_covered": float((g.time[-1] - g.time[0]) / 24.0),
        "blue_win_rate": float(g.y.mean()),
        "games_per_player_median": float(np.median(counts)),
        "games_per_player_p90": float(np.quantile(counts, 0.9)),
        "games_per_player_max": int(counts.max()),
        "players_with_20_games_or_more": int((counts >= 20).sum()),
        "slots_with_a_previous_game": float(has_prev.mean()),
        "slots_after_a_break_over_2h": float((hist.gap[has_prev] > 2.0).mean()) if has_prev.any() else float("nan"),
        "slots_after_0_1_2_3plus_losses": [float((streak == k).mean()) for k in range(3)] + [float((streak >= 3).mean())],
        "slots_first_game_on_the_champion": float((hist.n_champ == 0).mean()),
        "slots_with_rank_lp": float(np.isfinite(g.lp).mean()),
    }
    if g.complete is not None:
        out["slots_with_a_complete_history"] = float(g.complete.mean())
    return out


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:.4g}"
    if isinstance(v, list):
        return ", ".join(_fmt(x) for x in v)
    return str(v)


def _metric_table(table: dict) -> list[str]:
    lines = ["| Model | Log-loss | Accuracy | Brier | AUC |", "|---|---|---|---|---|"]
    for name, m in table.items():
        lines.append(f"| {name} | {m['logloss']:.4f} | {m['accuracy']:.4f} | {m['brier']:.4f} | {m['auc']:.4f} |")
    return lines


def _gain_table(table: dict) -> list[str]:
    lines = ["| Comparison | Gain | Interval |", "|---|---|---|"]
    for name, gn in table.items():
        lines.append(f"| {name} | {gn['gain']:.4f} | [{gn['low']:.4f}, {gn['high']:.4f}] |")
    return lines


def _restart_line(em: dict) -> str:
    finals = [r["loglik"][-1] if isinstance(r, dict) else r[-1] for r in em["restarts"]]
    iters = [len(r["loglik"]) if isinstance(r, dict) else len(r) for r in em["restarts"]]
    return (f"- EM: {len(finals)} restarts, final log-likelihood "
            + ", ".join(f"{v:.1f}" for v in finals) + " (iterations " + ", ".join(map(str, iters)) + ")")


def report_lines(results: dict) -> list[str]:
    lines = ["# Results", "", "## Data", ""]
    lines += [f"- {k.replace('_', ' ')}: {_fmt(v)}" for k, v in results["data"].items()]
    sp = results["split"]
    lines += ["", f"Split in time order: warm-up {sp['warmup']}, training {sp['train']}, test {sp['test']} games. "
              "The three chains are learned on the warm-up and training games, the match network on the "
              "training games, and everything is evaluated on the test games.", ""]

    s = results["skill_ssm"]
    sp_ = s["params"]
    lines += ["## S: skill (TrueSkill state space model)", "",
              "- S(i,n) = A_s S(i,n-1) + noise(Q_s), S(i,1) ~ N(0, Sigma0); P(Y=1) = sigmoid(S_blue - S_red)",
              f"- A_s = {sp_['a']:.4f}, Q_s = {sp_['q']:.6f}, Sigma0 = {sp_['var0']:.4f}",
              _restart_line(s["em"])]
    if "spearman_skill_vs_lp" in s["check"]:
        lines.append(f"- Check: rank correlation between the skill before the game and the LP, "
                     f"{s['check']['spearman_skill_vs_lp']:.3f} on {s['check']['slots_with_lp']} slots")

    f = results["form_hmm"]
    lines += ["", "## Z: form (hidden Markov model)", "",
              f"- pi_z (start of a session: first game or more than 2 hours since the last one): "
              f"normal {f['pi'][0]:.3f}, tilted {f['pi'][1]:.3f}",
              f"- A_z: P(tilted | normal before) = {f['A'][0][1]:.3f}, P(tilted | tilted before) = {f['A'][1][1]:.3f}",
              _restart_line(f["em"]),
              f"- P(tilted) before a game (forward): mean {f['mean_p_tilted_before_a_game']:.3f}, 5th to 95th "
              f"percentile {f['p_tilted_before_a_game_5_and_95_percentiles'][0]:.3f} to "
              f"{f['p_tilted_before_a_game_5_and_95_percentiles'][1]:.3f}", "",
              "| Emission | Level | P(level / normal) | P(level / tilted) |", "|---|---|---|---|"]
    for channel, b in f["B"].items():
        for level in b["normal"]:
            lines.append(f"| {channel} | {level} | {b['normal'][level]:.3f} | {b['tilted'][level]:.3f} |")
    lines += ["", "Viterbi decoding: " + ", ".join(f"{k.replace('_', ' ')} {_fmt(v)}" for k, v in f["decoding"].items())]

    m = results["mastery_ssm"]
    mp = m["params"]
    cm = m["computed_mastery"]
    lines += ["", "## M: champion mastery (state space model)", "",
              "- Hidden M(i,c,n) = lifetime games of player i on champion c before game n; at each game on the "
              "champion M(n+1) = A_m M(n) + b_m + noise(Q_m)",
              "- Observation: mastery points at a snapshot taken before game n = C_m M(i,c,n) + noise(R_m), "
              "so C_m is the number of mastery points per game"]
    if mp is not None:
        lines += [f"- A_m = {mp['a']:.4f}, b_m = {mp['b']:.3f}, C_m = {mp['c']:.1f}, Q_m = {mp['q']:.4f}, "
                  f"R_m = {mp['r']:.4g} (sd {np.sqrt(mp['r']):.0f} points), mu0 = {mp['mu0']:.2f}, "
                  f"Sigma0 = {mp['var0']:.1f} (sd {np.sqrt(mp['var0']):.1f} games)",
                  f"- Learned on {m['em']['players']} players with a complete history ({m['em']['snapshots']} snapshots)",
                  _restart_line(m["em"])]
    else:
        lines.append(f"- Not learned: {m['em']['reason']}; M = games since the start of the data")
    if cm.get("used"):
        lines.append(f"- Direct calibration for comparison: {cm['points_per_game']:.0f} points per game on "
                     f"{cm['pairs']} player-champion pairs ({cm['players']} players)")

    mb = results["match_bn"]
    lines += ["", "## Match network (P, T, Y)", "",
              "Validation log-loss (last 20% of the training games) of the candidate functions:", ""]
    lines += [f"- {k}: {v:.4f}" for k, v in mb["validation_logloss"].items()]
    lines += ["", f"Selected: {mb['selected']}.", "",
              "Weights of the linear model (P = w_S S + w_Z P(tilted) + w_M M, T = sum over the team, "
              "Y = sigmoid(w_D D + T_blue - T_red + blue side)):", ""]
    lines += [f"- {k}: {v:.4f}" for k, v in mb["weights_linear"].items()]
    lines += [f"- One player surely tilted instead of surely normal: {mb['one_tilted_player_win_prob_points']:.2f} "
              "win probability points (compare with the spread of P(tilted) above)", "",
              "Mastery effect (P with mastery bins), reference: 100+ games:", "",
              "| Lifetime games on the champion | Logit | Win probability points |", "|---|---|---|"]
    for label, v in mb["mastery_effect"].items():
        lines.append(f"| {label} | {v['logit']:.3f} | {v['win_prob_points']:.2f} |")

    lines += ["", "## Prediction of the test games", ""] + _metric_table(results["test_metrics"])
    lines += ["", "Log-loss gain (positive = better), paired bootstrap 95% interval:", ""] + _gain_table(results["gains"])
    lines += ["", "Gain over the draft alone:", ""] + _gain_table(results["gains_vs_draft"])

    rows = results["tilt_by_losing_streak_test"]
    lines += ["", "## Form and losing streaks (test games)", "",
              "| Losses in a row | n | Observed win rate | Without Z | With Z | Mean P(tilted) |", "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['losses_in_a_row']} | {r['n']} | {r['observed_win_rate']:.3f} | {r['D + S + M']:.3f} | "
                     f"{r['D + S + M + Z']:.3f} | {r['p_tilted']:.3f} |")
    if "simulation_truth" in results:
        lines += ["", "## Simulation: true values", ""]
        lines += [f"- {k.replace('_', ' ')}: {_fmt(v)}" for k, v in results["simulation_truth"].items()]
    if "experiments" in results:
        from .experiments import experiment_lines
        lines += experiment_lines(results["experiments"])
    if "form_checks" in results:
        from .form_checks import form_check_lines
        lines += form_check_lines(results["form_checks"])
    return lines


def write_outputs(out_dir: Path, results: dict, preds: dict, y: np.ndarray, test: np.ndarray, best: str,
                  g: Games, form: dict, seq, truth_z: np.ndarray | None = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
    (out_dir / "results.md").write_text("\n".join(report_lines(results)) + "\n", encoding="utf-8")
    _plots(out_dir, results, preds, y, test, best, g, form, seq, truth_z)


BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def _style(plt) -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "axes.titlesize": 11, "axes.labelsize": 10, "legend.frameon": False, "legend.fontsize": 9,
        "lines.linewidth": 2.0, "lines.markersize": 6, "font.size": 9,
    })


def _save(fig, path: Path) -> None:
    import matplotlib.pyplot as plt
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_calibration(plt, out_dir: Path, preds: dict, y: np.ndarray, test: np.ndarray, best: str) -> None:
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], color=INK2, linestyle="--", linewidth=1, label="perfect calibration")
    for name, color in (("D only", BLUE), (best, ORANGE)):
        cal = calibration(y[test], preds[name][test])
        ax.plot([c["predicted"] for c in cal], [c["observed"] for c in cal], marker="o", color=color, label=name)
    ax.set_xlabel("Predicted P(blue wins)")
    ax.set_ylabel("Observed frequency")
    ax.set_title("Calibration on the test games", loc="left")
    ax.legend(loc="upper left")
    _save(fig, out_dir / "calibration.png")


def plot_em(plt, out_dir: Path, results: dict) -> None:
    panels = [("S: TrueSkill SSM", results["skill_ssm"]["em"]), ("Z: form HMM", results["form_hmm"]["em"])]
    if results["mastery_ssm"]["em"].get("used"):
        panels.append(("M: mastery SSM", results["mastery_ssm"]["em"]))
    fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 3.6))
    for ax, (title, em) in zip(axes, panels):
        traces = [r["loglik"] if isinstance(r, dict) else r for r in em["restarts"]]
        best = int(np.argmax([t[-1] for t in traces]))
        for k, t in enumerate(traces):
            if k != best:
                ax.plot(np.arange(1, len(t) + 1), t, color=INK2, alpha=0.45, linewidth=1.2)
        ax.plot(np.arange(1, len(traces[best]) + 1), traces[best], color=BLUE, label="best restart")
        lows = [t[min(2, len(t) - 1)] for t in traces]
        ax.set_ylim(min(lows), max(t[-1] for t in traces) + 0.02 * abs(max(t[-1] for t in traces) - min(lows)))
        ax.set_xlabel("EM iteration")
        ax.set_title(title, loc="left")
    axes[0].set_ylabel("Log-likelihood (training games)")
    axes[0].plot([], [], color=INK2, alpha=0.45, linewidth=1.2, label="other restarts")
    axes[0].legend(loc="lower right")
    _save(fig, out_dir / "em_convergence.png")


def plot_gains(plt, out_dir: Path, results: dict) -> None:
    items = list(results["gains"].items())
    fig, ax = plt.subplots(figsize=(7, 0.55 * len(items) + 1.2))
    yk = np.arange(len(items))[::-1]
    gains = np.array([v["gain"] for _, v in items])
    err = np.array([[v["gain"] - v["low"] for _, v in items], [v["high"] - v["gain"] for _, v in items]])
    ax.barh(yk, gains, height=0.5, color=BLUE, xerr=err, error_kw={"ecolor": INK2, "capsize": 3, "linewidth": 1})
    ax.axvline(0, color=INK2, linewidth=0.8)
    ax.set_yticks(yk, [k for k, _ in items])
    ax.set_xlabel("Test log-loss gain (positive = better), 95% interval")
    ax.set_title("What each part of the graph adds", loc="left")
    ax.grid(axis="y", visible=False)
    _save(fig, out_dir / "gains.png")


def plot_streak(plt, out_dir: Path, results: dict) -> None:
    rows = results["tilt_by_losing_streak_test"]
    x = np.arange(len(rows))
    labels = [r["losses_in_a_row"] for r in rows]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))
    for key, label, color, marker in (("observed_win_rate", "Observed", BLUE, "o"),
                                      ("D + S + M", "Model without Z", ORANGE, "s"),
                                      ("D + S + M + Z", "Model with Z", AQUA, "D")):
        ax.plot(x, [r[key] for r in rows], marker=marker, color=color, label=label)
    ax.set_xticks(x, labels)
    ax.set_xlabel("Losses in a row before the game")
    ax.set_ylabel("Win rate of the player")
    ax.set_title("Win rate after a losing streak (test games)", loc="left")
    ax.legend(loc="lower left")
    ax2.bar(x, [r["p_tilted"] for r in rows], width=0.6, color=BLUE)
    ax2.set_xticks(x, labels)
    ax2.set_xlabel("Losses in a row before the game")
    ax2.set_ylabel("Mean P(tilted) before the game")
    ax2.set_title("Form inferred by the HMM", loc="left")
    _save(fig, out_dir / "tilt_by_streak.png")


def plot_mastery(plt, out_dir: Path, results: dict) -> None:
    effect = results["match_bn"]["mastery_effect"]
    labels = list(effect) + ["100+ games"]
    vals = [effect[k]["win_prob_points"] for k in effect] + [0.0]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(labels, vals, width=0.6, color=BLUE)
    for i, v in enumerate(vals):
        text = "reference" if i == len(vals) - 1 else f"{v:+.1f}"
        ax.annotate(text, (i, v), xytext=(0, -12 if v < 0 else 4), textcoords="offset points", ha="center", color=INK)
    ax.axhline(0, color=INK2, linewidth=0.8)
    ax.margins(y=0.15)
    ax.set_xlabel("Lifetime games on the champion (mastery SSM)")
    ax.set_ylabel("Win probability points vs 100+ games")
    ax.set_title("Effect of champion mastery", loc="left")
    _save(fig, out_dir / "mastery.png")


def plot_tilt_example(plt, out_dir: Path, g: Games, form: dict, seq, truth_z: np.ndarray | None) -> None:
    flat_player = g.player.ravel()[seq.order]
    counts = np.bincount(flat_player)
    rows = np.flatnonzero(flat_player == int(np.argmax(counts)))[-60:]
    pos = seq.order[rows]
    k = np.arange(len(rows)) + 1
    filtered = form["p_tilted_before"].ravel()[pos]
    smoothed = form["p_tilted_smoothed"].ravel()[pos]
    viterbi = form["viterbi"].ravel()[pos]
    won = seq.obs[rows, 1] == 1
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for j in np.flatnonzero(viterbi == 1):
        ax.axvspan(k[j] - 0.5, k[j] + 0.5, color=GRID, linewidth=0)
    if truth_z is not None:
        z = truth_z.ravel()[pos]
        for j in np.flatnonzero(z == 1):
            ax.plot([k[j] - 0.45, k[j] + 0.45], [1.03] * 2, color=INK, linewidth=3, solid_capstyle="butt")
        ax.plot([], [], color=INK, linewidth=3, label="truly tilted (simulation)")
    for j in np.flatnonzero(seq.start[rows])[1:]:
        ax.axvline(k[j] - 0.5, color=INK2, linewidth=0.6, linestyle=":")
    ax.plot(k, filtered, color=ORANGE, linewidth=1.5, linestyle="--", label="P(tilted) before the game (forward)")
    ax.plot(k, smoothed, color=BLUE, label="P(tilted) given all the games (forward-backward)")
    ax.scatter(k[won], np.full(won.sum(), -0.06), marker="o", s=14, color=INK2, label="win")
    ax.scatter(k[~won], np.full((~won).sum(), -0.06), marker="o", s=14, facecolors="none", edgecolors=INK2,
               label="loss")
    ax.fill_between([], [], color=GRID, label="Viterbi: tilted")
    ax.set_ylim(-0.12, 1.08)
    ax.set_xlim(0, k[-1] + 1)
    ax.set_xlabel("Game of the player (dotted lines: new session)")
    ax.set_ylabel("P(tilted)")
    ax.set_title("Form of the most active player, last 60 games", loc="left")
    ax.legend(ncol=3, loc="upper left", bbox_to_anchor=(0, -0.2))
    _save(fig, out_dir / "tilt_example.png")


def _plots(out_dir: Path, results: dict, preds: dict, y: np.ndarray, test: np.ndarray, best: str, g: Games,
           form: dict, seq, truth_z) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    plot_calibration(plt, out_dir, preds, y, test, best)
    plot_em(plt, out_dir, results)
    plot_gains(plt, out_dir, results)
    plot_streak(plt, out_dir, results)
    plot_mastery(plt, out_dir, results)
    plot_tilt_example(plt, out_dir, g, form, seq, truth_z)
    if "experiments" in results:
        from .experiments import plot_experiments
        plot_experiments(plt, out_dir, results["experiments"])
    if "form_checks" in results:
        from .form_checks import plot_form_checks
        plot_form_checks(plt, out_dir, results["form_checks"])
