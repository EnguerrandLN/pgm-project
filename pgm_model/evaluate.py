import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from .data import Games, History, own_result
from .simulate import SimTruth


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
        "slots_with_a_new_lp_snapshot": float(g.lp_new.mean()) if g.lp_new is not None else 0.0,
    }
    if g.complete is not None:
        out["slots_with_a_complete_history"] = float(g.complete.mean())
        out["games_with_10_complete_histories"] = float(g.complete.all(axis=1).mean())
    return out


def tilt_table(g: Games, hist: History, preds: dict[str, np.ndarray], pi_pre: np.ndarray, mask: np.ndarray,
               delta: float, truth: SimTruth | None = None):
    own = own_result(g)
    sel = np.repeat(mask, 10).reshape(-1, 10)
    rows = []
    for label, cond in (("0", hist.streak == 0), ("1", hist.streak == 1), ("2", hist.streak == 2),
                        ("3+", hist.streak >= 3)):
        c = cond & sel & (hist.prev_res >= 0)
        row = {"losses_in_a_row": label, "n": int(c.sum()), "observed_win_rate": float(own[c].mean()),
               "p_tilted": float(pi_pre[c].mean()), "penalty_logit": float(delta * pi_pre[c].mean())}
        if truth is not None:
            row["true_penalty_logit"] = float(truth.config.delta * truth.z[c].mean())
        for name, p in preds.items():
            own_p = np.where(np.arange(10)[None, :] < 5, p[:, None], 1.0 - p[:, None])
            row[name] = float(own_p[c].mean())
        rows.append(row)
    return rows


def bic_table(y: np.ndarray, preds: dict, mask: np.ndarray, n_params: dict, ref: str = "M1b dynamic skill") -> dict:
    n = int(mask.sum())
    ll = {k: -n * logloss(y[mask], preds[k][mask]) for k in n_params}
    return {k: {"train_loglik": ll[k], "parameters": n_params[k],
                "delta_bic_vs_m1b": -2.0 * (ll[k] - ll[ref]) + (n_params[k] - n_params[ref]) * np.log(n)}
            for k in n_params}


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


def write_outputs(out_dir: Path, results: dict, preds: dict, y: np.ndarray, test: np.ndarray,
                  example: dict | None = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")

    lines = ["# Results", "", "## Data", ""]
    lines += [f"- {k.replace('_', ' ')}: {_fmt(v)}" for k, v in results["data"].items()]
    lines += ["", "## Prediction of the test games", "",
              f"Split in time order: warm-up {results['split']['warmup']}, training {results['split']['train']}, "
              f"test {results['split']['test']} games.", ""]
    lines += _metric_table(results["test_metrics"])
    if "test_metrics_games_with_10_complete_histories" in results:
        lines += ["", "Test games where the 10 players have a complete history:", ""]
        lines += _metric_table(results["test_metrics_games_with_10_complete_histories"])
    lines += ["", "Log-loss gain (positive = better), 95% bootstrap interval:", "",
              "| Comparison | Gain | Interval |", "|---|---|---|"]
    for name, gnf in results["logloss_gain_vs_draft_and_controls"].items():
        label = name if " vs " in name else f"{name} vs M0 draft"
        lines.append(f"| {label} | {gnf['gain']:.4f} | [{gnf['low']:.4f}, {gnf['high']:.4f}] |")

    lines += ["", "## Model selection on the training games (BIC)", "",
              "One-step-ahead log-likelihood of the filtered models on the training games, the draft model "
              "taken as given. The draft and static skill models are left out: they are fitted on these games "
              "at once, so their log-likelihood is in-sample. Negative delta BIC = better than M1b.", "",
              "| Model | Log-likelihood | Parameters | Delta BIC vs M1b |", "|---|---|---|---|"]
    for name, b in results["bic_on_training_games"].items():
        lines.append(f"| {name} | {b['train_loglik']:.1f} | {b['parameters']} | {b['delta_bic_vs_m1b']:.1f} |")

    sf, lp = results["skill_filter"], results["lp_measurement"]
    lines += ["", "## Skill", "",
              f"- Kalman filter: initial variance {sf['var0']}, drift per game {sf['tau2_game']}, "
              f"drift per hour {sf['tau2_hour']}"]
    if lp.get("used"):
        lines.append(f"- Rank / LP used as a measurement: LP = {lp['alpha']:.0f} + {lp['beta_lp_per_skill_unit']:.0f} x skill "
                     f"+ noise (sd {lp['lp_noise_sd']:.0f} LP), {lp['observations']} snapshots in the training games")
    else:
        lines.append(f"- Rank / LP not used: {lp.get('reason', 'no gain on the training games')}")

    lines += ["", "## Champion mastery", "", f"Reference: {results['mastery_reference']}.", "",
              "| Games on the champion | Logit | Win probability points |", "|---|---|---|"]
    for label, v in results["mastery_effect"].items():
        lines.append(f"| {label} | {v['logit']:.3f} | {v['win_prob_points']:.2f} |")

    lm = results.get("lifetime_mastery", {})
    lines += ["", "## Lifetime experience on the champion (mastery points)", ""]
    if lm.get("effect"):
        lines += [f"- {lm['points_per_game']:.0f} mastery points per ranked game (median "
                  f"{lm['median_points_per_game']:.0f}), calibrated on {lm['pairs']} player-champion pairs "
                  f"({lm['players']} players) between two snapshots",
                  f"- Share of the training slots with a snapshot before the game: {lm['share_of_training_slots']:.3f}",
                  "- Lifetime games = points at the last snapshot before the game / points per game (rounded) "
                  "+ games on the champion since that snapshot",
                  "", f"Reference: {lm['reference']}.", "",
                  "| Lifetime games on the champion | Logit | Win probability points |", "|---|---|---|"]
        for label, v in lm["effect"].items():
            lines.append(f"| {label} | {v['logit']:.3f} | {v['win_prob_points']:.2f} |")
    else:
        lines.append(f"- Not used: {lm.get('reason', 'no mastery snapshots')}")

    hf = results["hidden_form"]
    lines += ["", "## Hidden form (tilt)", "",
              f"- delta = {hf['delta']:.3f} (one tilted player: {hf['win_prob_points_one_tilted_player']:.1f} "
              "win probability points in an even game)",
              f"- P(tilted | loss): {hf['p_tilt_after_loss']['from normal']:.3f} from normal, "
              f"{hf['p_tilt_after_loss']['from tilted']:.3f} from tilted",
              f"- P(tilted | win): {hf['p_tilt_after_win']['from normal']:.3f} from normal, "
              f"{hf['p_tilt_after_win']['from tilted']:.3f} from tilted",
              f"- P(tilted) after a break: {hf['pi0_after_break']:.3f}",
              f"- Observed rule on top of the mastery model: 3+ losses in a row {results['tilt_rule_logit']['3+ losses in a row']:.3f}, "
              f"won last game {results['tilt_rule_logit']['won last game']:.3f} (logit)"]
    if "placebo" in results:
        pl = results["placebo"]
        gp = pl["gain_of_real_order_over_placebo"]
        lines.append(f"- Placebo (results shuffled within each player): test log-loss {pl['test_logloss']:.4f}, "
                     f"gain of the real order {gp['gain']:.4f} [{gp['low']:.4f}, {gp['high']:.4f}], "
                     f"delta = {pl['delta']:.3f}")
    if "gibbs_check" in results:
        gc = results["gibbs_check"]
        lines.append(f"- Gibbs check on {gc['slots']} slots: correlation {gc['correlation_gibbs_vs_mean_field']:.3f}, "
                     f"mean absolute difference {gc['mean_abs_difference']:.3f}")
    rows = results["tilt_by_losing_streak_test"]
    has_truth = "true_penalty_logit" in rows[0]
    lines += ["", "delta and the tilt frequency trade off against each other; their product, the expected "
              "penalty delta * P(tilted), is the identified quantity.", "",
              "| Losses in a row | n | Observed | M2 | M3 | P(tilted) | Penalty (logit) |"
              + (" True penalty |" if has_truth else ""),
              "|---|---|---|---|---|---|---|" + ("---|" if has_truth else "")]
    for r in rows:
        lines.append(f"| {r['losses_in_a_row']} | {r['n']} | {r['observed_win_rate']:.3f} | {r['M2']:.3f} | "
                     f"{r['M3']:.3f} | {r['p_tilted']:.3f} | {r['penalty_logit']:.4f} |"
                     + (f" {r['true_penalty_logit']:.4f} |" if has_truth else ""))
    if "delta_profile" in results:
        dp = results["delta_profile"]
        lines += ["", "### Profile likelihood of delta", "",
                  "For each fixed delta, the transitions are fitted again by maximum likelihood on the training games. "
                  "A flat profile means the data cannot tell a rare strong tilt from a frequent weak one.", "",
                  "| delta | Log-likelihood minus best | Mean P(tilted) | Expected penalty | P(tilted | loss, normal) |",
                  "|---|---|---|---|---|"]
        for r in dp["rows"]:
            lines.append(f"| {r['delta']:.2f} | {r['loglik_minus_best']:.1f} | {r['mean_p_tilted']:.3f} | "
                         f"{r['expected_penalty']:.4f} | {r['a_loss'][0]:.3f} |")
    lines += ["", "### Decoding (forward-backward and Viterbi)", ""]
    lines += [f"- {k.replace('_', ' ')}: {_fmt(v)}" for k, v in results["tilt_decoding"].items()]

    bn = results["static_bn"]
    lines += ["", "## Static Bayesian network", "",
              f"- Skill variable: {bn['skill_variable']}",
              f"- BDeu score: naive structure {bn['naive_structure_bdeu']:.1f}, learned {bn['learned_structure_bdeu']:.1f}",
              f"- BIC score: naive structure {bn['naive_structure_bic']:.1f}, learned {bn['learned_structure_bic']:.1f}",
              f"- Edges learned with BDeu: {', '.join(f'{a} -> {b}' for a, b in bn['learned_edges'])}",
              f"- Edges learned with BIC: {', '.join(f'{a} -> {b}' for a, b in bn['learned_edges_with_bic'])}",
              "", "P(blue wins | one variable), from the lowest to the highest bin of the blue minus red difference "
              "(variable elimination in the learned network):", ""]
    lines += [f"- {k}: {', '.join(f'{x:.3f}' for x in v)}" for k, v in bn["p_blue_win_by_bin"].items()]
    lines += ["", "Combined evidence:", ""]
    lines += [f"- {k}: {v:.3f}" for k, v in bn["p_blue_win_combined_evidence"].items()]

    if "simulation_truth" in results:
        lines += ["", "## Simulation: true values", "", "```", json.dumps(results["simulation_truth"], indent=2), "```"]
    (out_dir / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    _plots(out_dir, results, preds, y, test, example)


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


def plot_calibration(plt, out_dir: Path, preds: dict, y: np.ndarray, test: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], color=INK2, linestyle="--", linewidth=1, label="perfect calibration")
    best_skill = "M1c + rank / LP" if "M1c + rank / LP" in preds else "M1b dynamic skill"
    for name, color in (("M0 draft", BLUE), (best_skill, ORANGE), ("M3 + hidden form", AQUA)):
        cal = calibration(y[test], preds[name][test])
        ax.plot([c["predicted"] for c in cal], [c["observed"] for c in cal], marker="o", color=color, label=name)
    ax.set_xlabel("Predicted P(blue wins)")
    ax.set_ylabel("Observed frequency")
    ax.set_title("Calibration on the test games", loc="left")
    ax.legend(loc="upper left")
    _save(fig, out_dir / "calibration.png")


def plot_streak(plt, out_dir: Path, results: dict) -> None:
    rows = results["tilt_by_losing_streak_test"]
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(6, 4))
    for key, label, color, marker in (("observed_win_rate", "Observed", BLUE, "o"), ("M2", "M2 (no form)", ORANGE, "s"),
                                      ("M3", "M3 (hidden form)", AQUA, "D")):
        ax.plot(x, [r[key] for r in rows], marker=marker, color=color, label=label)
    ax.set_xticks(x, [r["losses_in_a_row"] for r in rows])
    ax.set_xlabel("Losses in a row before the game")
    ax.set_ylabel("Win rate of the player")
    ax.set_title("Win rate after a losing streak (test games)", loc="left")
    ax.legend()
    _save(fig, out_dir / "tilt_by_streak.png")


def plot_mastery(plt, out_dir: Path, effect: dict, reference: str, filename: str = "mastery.png",
                 title: str = "Effect of champion mastery",
                 xlabel: str = "Games already played on the champion") -> None:
    labels = list(effect)
    vals = [effect[k]["win_prob_points"] for k in labels]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(labels, vals, width=0.6, color=BLUE)
    for i, (label, v) in enumerate(zip(labels, vals)):
        text = "reference" if label == reference else f"{v:+.1f}"
        ax.annotate(text, (i, v), xytext=(0, 4 if v >= 0 else -13), textcoords="offset points",
                    ha="center", color=INK2)
    ax.axhline(0, color=INK2, linewidth=0.8)
    ax.margins(y=0.15)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(f"Win probability points vs {reference}")
    ax.set_title(title, loc="left")
    _save(fig, out_dir / filename)


def plot_delta_profile(plt, out_dir: Path, results: dict) -> None:
    rows = results["delta_profile"]["rows"]
    deltas = [r["delta"] for r in rows]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(deltas, [r["loglik_minus_best"] for r in rows], marker="o", color=BLUE)
    ax.axhline(-1.92, color=INK2, linestyle="--", linewidth=1)
    ax.annotate("95% interval threshold", (deltas[-1], -1.92), xytext=(0, 5), textcoords="offset points",
                ha="right", color=INK2)
    if "simulation_truth" in results:
        true_delta = results["simulation_truth"]["delta"]
        low = min(r["loglik_minus_best"] for r in rows)
        ax.axvline(true_delta, color=ORANGE, linewidth=1.5)
        ax.annotate("true delta", (true_delta, low / 2), xytext=(5, 0), textcoords="offset points", color=INK2)
    ax.set_xscale("log")
    ax.set_xticks(deltas, [f"{d:g}" for d in deltas])
    ax.set_xlabel("Tilt penalty delta (logit, fixed)")
    ax.set_ylabel("Training log-likelihood minus best")
    ax.set_title("Profile likelihood of the tilt penalty", loc="left")
    _save(fig, out_dir / "delta_profile.png")


def plot_tilt_example(plt, out_dir: Path, example: dict) -> None:
    n = len(example["smoothed"])
    k = np.arange(n) + example["first_game_index"] + 1
    fig, ax = plt.subplots(figsize=(9, 3.8))
    top = max(0.2, 1.15 * float(max(example["smoothed"].max(), example["filtered"].max())))
    for j in np.flatnonzero(example["viterbi"] == 1):
        ax.axvspan(k[j] - 0.5, k[j] + 0.5, color=GRID, linewidth=0)
    if "true" in example:
        for j in np.flatnonzero(example["true"] == 1):
            ax.plot([k[j] - 0.45, k[j] + 0.45], [top * 0.97] * 2, color=INK, linewidth=3, solid_capstyle="butt")
        ax.plot([], [], color=INK, linewidth=3, label="truly tilted (simulation)")
    ax.plot(k, example["filtered"], color=ORANGE, linewidth=1.5, linestyle="--", label="P(tilted) before the game")
    ax.plot(k, example["smoothed"], color=BLUE, label="P(tilted) given all the games")
    won = example["won"] == 1
    ax.scatter(k[won], np.full(won.sum(), -0.04 * top), marker="o", s=14, color=INK2, label="win")
    ax.scatter(k[~won], np.full((~won).sum(), -0.04 * top), marker="o", s=14, facecolors="none",
               edgecolors=INK2, label="loss")
    if example["viterbi"].any():
        ax.fill_between([], [], color=GRID, label="Viterbi: tilted")
    ax.set_ylim(-0.08 * top, top)
    ax.set_xlim(k[0] - 1, k[-1] + 1)
    ax.set_xlabel("Game number of the player")
    ax.set_ylabel("P(tilted)")
    ax.set_title("Form of one player, game by game", loc="left")
    ax.legend(ncol=3, loc="upper left", bbox_to_anchor=(0, -0.2))
    _save(fig, out_dir / "tilt_example.png")


def _plots(out_dir: Path, results: dict, preds: dict, y: np.ndarray, test: np.ndarray,
           example: dict | None = None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    plot_calibration(plt, out_dir, preds, y, test)
    plot_streak(plt, out_dir, results)
    plot_mastery(plt, out_dir, results["mastery_effect"], results["mastery_reference"],
                 xlabel="Games on the champion since the start of the data")
    lm = results.get("lifetime_mastery", {})
    if lm.get("effect"):
        plot_mastery(plt, out_dir, lm["effect"], lm["reference"], "mastery_lifetime.png",
                     "Effect of lifetime experience on the champion", "Lifetime games on the champion (estimated)")
    if "delta_profile" in results:
        plot_delta_profile(plt, out_dir, results)
    if example is not None:
        plot_tilt_example(plt, out_dir, example)
