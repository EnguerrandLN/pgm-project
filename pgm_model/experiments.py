from pathlib import Path

import numpy as np
from scipy.special import expit

from .evaluate import BLUE, INK, INK2, ORANGE, _save, auc, logloss
from .match_bn import MatchModel

PARTS = {"S": "skill", "Z": "form", "M": "mastery"}
COMBINATIONS = ((), ("S",), ("Z",), ("M",), ("S", "Z"), ("S", "M"), ("Z", "M"), ("S", "Z", "M"))
FULL_INPUTS = ("D", "S", "Z", "M")
GAMES_GRID = np.array([0, 1, 2, 3, 4, 5, 7, 10, 15, 20, 30, 50, 75, 100, 150, 200], dtype=np.float64)
TABLE_GAMES = (0, 5, 20, 100, 200)
RAMP = ("#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281")


def win_points(logit):
    return 100 * (expit(logit) - 0.5)


def network_label(parts) -> str:
    return " + ".join(["draft"] + [PARTS[k] for k in parts])


def interval(values, prefix: str = "") -> dict:
    lo, hi = np.quantile(values, [0.025, 0.975])
    return {f"{prefix}low": float(lo), f"{prefix}high": float(hi)}


def bootstrap_accuracy(y, preds: list, n_boot: int = 1000, seed: int = 0) -> list[dict]:
    correct = np.array([(p > 0.5) == (y > 0.5) for p in preds], dtype=np.float64)
    rng = np.random.default_rng(seed)
    boots = np.array([correct[:, rng.integers(0, len(y), len(y))].mean(axis=1) for _ in range(n_boot)])
    acc = correct.mean(axis=1)
    return [{"accuracy": float(acc[i]), **interval(boots[:, i]), "gain_vs_draft": float(acc[i] - acc[0]),
             **interval(boots[:, i] - boots[:, 0], "gain_")} for i in range(len(preds))]


def refit(nodes: dict, y, train, inputs, p_function: str, n_boot: int, seed: int = 0) -> list[MatchModel]:
    idx = np.flatnonzero(train)
    rng = np.random.default_rng(seed)
    return [MatchModel(inputs=inputs, p_function=p_function).fit(nodes, y, rng.choice(idx, len(idx)))
            for _ in range(n_boot)]


def permutation_importance(model: MatchModel, nodes: dict, y, test, n_repeats: int = 5, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    idx = np.flatnonzero(test)
    sub = {k: v[idx] for k, v in nodes.items()}
    yt = y[idx]
    base = model.predict(sub)
    acc = lambda p: float(np.mean((p > 0.5) == (yt > 0.5)))
    out = {}
    for part, keys in (("S", ("S",)), ("Z", ("Z",)), ("M", ("M", "M games"))):
        drops = []
        for _ in range(n_repeats):
            perm = rng.permutation(len(idx))
            p = model.predict(sub | {k: sub[k][perm] for k in keys})
            drops.append((acc(base) - acc(p), logloss(yt, p) - logloss(yt, base)))
        out[PARTS[part]] = {"accuracy_drop": float(np.mean([d[0] for d in drops])),
                            "logloss_increase": float(np.mean([d[1] for d in drops]))}
    return out


def experiment_accuracy(nodes: dict, y, train, test, p_function: str, full: MatchModel,
                        y_functions=("logistic", "random forest")) -> dict:
    rows = []
    for y_function in y_functions:
        preds = [MatchModel(inputs=("D",) + parts, p_function=p_function, y_function=y_function)
                 .fit(nodes, y, train).predict(nodes)[test] for parts in COMBINATIONS]
        for parts, p, acc in zip(COMBINATIONS, preds, bootstrap_accuracy(y[test], preds)):
            rows.append({"network": network_label(parts), "y_function": y_function, **acc,
                         "logloss": logloss(y[test], p), "auc": auc(y[test], p)})
    return {"p_function": p_function, "rows": rows, "without_refit": permutation_importance(full, nodes, y, test)}


def flip_in_real_matches(model: MatchModel, sub: dict, z_key: str, slots, lo: float, hi: float) -> np.ndarray:
    rows = np.arange(len(slots))

    def team_win(value):
        z = sub[z_key].copy()
        z[rows, slots] = value
        p = model.predict(sub | {z_key: z})
        return np.where(slots < 5, p, 1.0 - p)

    levels = [np.mean(team_win(v)) for v in (0.0, 1.0, lo, hi)]
    return 100 * np.array([levels[1] - levels[0], levels[3] - levels[2]] + levels)


def experiment_tilt(nodes: dict, test, variants: dict, n_states: int = 2000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    slots = rng.choice(np.flatnonzero(np.repeat(test, 10)), n_states, replace=False)
    states = {k: nodes[k].ravel()[slots] for k in ("S", "M", "M games")}
    games = np.flatnonzero(test)
    match_slots = rng.integers(0, 10, len(games))
    sub = {k: v[games] for k, v in nodes.items()}
    out = {"player_states": n_states, "real_matches": len(games), "variants": {}}
    for name, (z_key, model, boots) in variants.items():
        spread = np.quantile(nodes[z_key][test], [0.05, 0.95])

        def summary(m):
            p0 = m.player_function(states | {z_key: np.zeros(n_states)}).mean()
            p1 = m.player_function(states | {z_key: np.ones(n_states)}).mean()
            return np.array([p0, p1, p1 - p0])

        main = summary(model)
        boot = np.array([summary(m) for m in boots])
        flips = flip_in_real_matches(model, sub, z_key, match_slots, *spread)
        flips_boot = np.array([flip_in_real_matches(m, sub, z_key, match_slots, *spread) for m in boots])
        width = spread[1] - spread[0]
        out["variants"][name] = {
            "real_matches_win_prob_points": {"value": float(flips[0]), **interval(flips_boot[:, 0])},
            "real_matches_realistic_points": {"value": float(flips[1]), **interval(flips_boot[:, 1])},
            "real_matches_team_win_prob": {
                label: {"value": float(flips[i]), **interval(flips_boot[:, i])}
                for i, label in ((2, "Z = 0"), (3, "Z = 1"), (4, "5th percentile"), (5, "95th percentile"))},
            "normal": {"value": float(main[0]), **interval(boot[:, 0])},
            "tilted": {"value": float(main[1]), **interval(boot[:, 1])},
            "difference": {"value": float(main[2]), **interval(boot[:, 2])},
            "team_win_prob_points": {"value": float(win_points(main[2])), **interval(win_points(boot[:, 2]))},
            "p_tilted_5_and_95_percentiles": spread.tolist(),
            "realistic_win_prob_points": {"value": float(win_points(main[2] * width)),
                                          **interval(win_points(boot[:, 2] * width))},
        }
    return out


def mirrored_matches(nodes: dict, test, n_matches: int, rng) -> dict:
    games = rng.choice(np.flatnonzero(test), n_matches)
    return {"D": np.zeros(n_matches)} | {k: np.hstack([nodes[k][games, :5]] * 2) for k in ("S", "Z")}


def win_curves(model: MatchModel, base: dict, fixed: float, subsets: list, grid, side: str = "blue") -> np.ndarray:
    n = len(base["D"])
    rows = np.arange(n)[:, None]
    offset = 0 if side == "blue" else 5
    out = np.empty((len(subsets), len(grid)))
    for i, cols in enumerate(subsets):
        for j, x in enumerate(grid):
            games = np.full((n, 10), float(fixed))
            games[rows, cols + offset] = x
            p = model.predict(base | {"M games": games, "M": np.log1p(games)})
            out[i, j] = (p if side == "blue" else 1.0 - p).mean()
    return out


def experiment_mastery(nodes: dict, test, models: dict, boots: dict, n_matches: int = 500, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    base = mirrored_matches(nodes, test, n_matches, rng)
    subsets = [np.argsort(rng.random((n_matches, 5)), axis=1)[:, :k] for k in range(1, 6)]
    fixed = float(np.round(np.median(nodes["M games"][test])))
    out = {"red_team_games": fixed, "grid": GAMES_GRID.tolist(), "matches": n_matches, "functions": {}}
    for p_function, model in models.items():
        main = win_curves(model, base, fixed, subsets, GAMES_GRID)
        boot = np.array([win_curves(m, base, fixed, subsets, GAMES_GRID) for m in boots[p_function]])
        red = win_curves(model, base, fixed, subsets, GAMES_GRID, side="red")
        lo, hi = np.quantile(boot, [0.025, 0.975], axis=0)
        out["functions"][p_function] = {"win_prob": main.tolist(), "low": lo.tolist(), "high": hi.tolist(),
                                        "max_difference_red_varied_points": float(100 * np.abs(red - main).max())}
    return out


def run_experiments(nodes: dict, y, train, test, models: dict, p_function: str, n_boot: int = 200,
                    log=print) -> dict:
    order = sorted(("mastery bins", "linear"), key=lambda p: p != p_function)
    full = {p: models[f"Full model, P {p}, Y logistic"] for p in order}
    log("Experiment 1: accuracy of the eight networks")
    accuracy = experiment_accuracy(nodes, y, train, test, p_function, full[p_function])
    log(f"Experiments 2 and 3: {n_boot} refits of the match network on bootstrap samples")
    boots = {p: refit(nodes, y, train, FULL_INPUTS, p, n_boot) for p in full}
    variants = {"form HMM": ("Z", full[p_function], boots[p_function])}
    if "Z placebo" in nodes:
        inputs = ("D", "S", "Z placebo", "M")
        variants["placebo order"] = ("Z placebo", MatchModel(inputs=inputs, p_function=p_function).fit(nodes, y, train),
                                     refit(nodes, y, train, inputs, p_function, n_boot, seed=1))
    return {"refits": n_boot, "selected_p_function": p_function, "accuracy": accuracy,
            "tilt": experiment_tilt(nodes, test, variants),
            "mastery": experiment_mastery(nodes, test, full, boots)}


def _ci(v: dict, fmt: str = "{:.3f}") -> str:
    return f"{fmt.format(v['value'])} [{fmt.format(v['low'])}, {fmt.format(v['high'])}]"


def experiment_lines(ex: dict) -> list[str]:
    a = ex["accuracy"]
    lines = ["", "## Experiment 1: accuracy of each network", "",
             "The chains are learned once. For each combination, the player function (P "
             f"{a['p_function']}) and the Y function are fitted again on the training games, then evaluated on "
             "the test games. Interval: bootstrap over the test games; gain: paired with the draft alone, same "
             "Y function.", "",
             "| Network | Y function | Accuracy | 95% interval | Gain vs draft | 95% interval | Log-loss | AUC |",
             "|---|---|---|---|---|---|---|---|"]
    for r in a["rows"]:
        lines.append(f"| {r['network']} | {r['y_function']} | {r['accuracy']:.4f} | [{r['low']:.4f}, {r['high']:.4f}] "
                     f"| {r['gain_vs_draft']:+.4f} | [{r['gain_low']:+.4f}, {r['gain_high']:+.4f}] | "
                     f"{r['logloss']:.4f} | {r['auc']:.4f} |")
    logistic = {r["network"]: r for r in a["rows"] if r["y_function"] == "logistic"}
    full = logistic[network_label(("S", "Z", "M"))]
    lines += ["", "What each part brings to the full network (logistic Y), measured two ways: removed and the "
                  "network fitted again (the rows above), or kept in the fitted network with its values shuffled "
                  "between the test matches (permutation, no refit).", "",
              "| Part | Accuracy drop, refit | Accuracy drop, permutation | Log-loss increase, refit | "
              "Log-loss increase, permutation |", "|---|---|---|---|---|"]
    for part, name in PARTS.items():
        without = logistic[network_label(tuple(k for k in ("S", "Z", "M") if k != part))]
        perm = a["without_refit"][name]
        lines.append(f"| {name} | {full['accuracy'] - without['accuracy']:+.4f} | {perm['accuracy_drop']:+.4f} | "
                     f"{without['logloss'] - full['logloss']:+.4f} | {perm['logloss_increase']:+.4f} |")

    t = ex["tilt"]
    lines += ["", "## Experiment 2: form and player function", "",
              f"Player function P = w_S S + w_Z Z + w_M M (P {ex['selected_p_function']}, Y logistic) of "
              f"{t['player_states']} player states drawn from the test games (skill and mastery inferred by the "
              "filters from the real observation sequences), with Z set to 0 (normal) then 1 (tilted). "
              f"Interval: {ex['refits']} refits of the match network on bootstrap samples of the training games. "
              "Team win probability points: one player of an otherwise even match goes from normal to tilted. "
              "The forward P(tilted) of the data stays between its 5th and 95th percentile, so the last column "
              "is the change the data can actually produce.", "",
              "| Form | P normal | P tilted | Difference | Team win probability points | Realistic change (points) |",
              "|---|---|---|---|---|---|"]
    for name, v in t["variants"].items():
        lines.append(f"| {name} | {_ci(v['normal'])} | {_ci(v['tilted'])} | {_ci(v['difference'])} | "
                     f"{_ci(v['team_win_prob_points'], '{:.2f}')} | {_ci(v['realistic_win_prob_points'], '{:.2f}')} |")
    lines += ["", f"Real matches: in each of the {t['real_matches']} test matches, one player drawn at random goes "
                  "from Z = 0 to Z = 1 (or from the 5th to the 95th percentile of P(tilted)); mean change of the win "
                  "probability of their team, in points, the rest of the match unchanged.", "",
              "| Form | Team win probability, Z = 0 (%) | Team win probability, Z = 1 (%) | Z from 0 to 1 | "
              "5th to 95th percentile |", "|---|---|---|---|---|"]
    for name, v in t["variants"].items():
        levels = v.get("real_matches_team_win_prob", {})
        cells = [_ci(levels[k], "{:.2f}") if k in levels else "-" for k in ("Z = 0", "Z = 1")]
        lines.append(f"| {name} | {cells[0]} | {cells[1]} | {_ci(v['real_matches_win_prob_points'], '{:.2f}')} | "
                     f"{_ci(v['real_matches_realistic_points'], '{:.2f}')} |")

    m = ex["mastery"]
    fixed = m["red_team_games"]
    cols = [m["grid"].index(float(x)) for x in TABLE_GAMES]
    lines += ["", "## Experiment 3: champion mastery and win probability", "",
              f"{m['matches']} mirrored matches built from test games (same draft, so D = 0; same skill and form "
              f"for the blue and red player of each role). Every red player has {fixed:.0f} games on their "
              f"champion (the median of the test games); k blue players have x games, the other blue players "
              f"{fixed:.0f}. Interval: {ex['refits']} bootstrap refits.", ""]
    for p_function, f in m["functions"].items():
        lines += [f"P {p_function}, Y logistic: P(blue wins) in %", "",
                  "| Blue players varied | " + " | ".join(f"x = {x}" for x in TABLE_GAMES) + " |",
                  "|---|" + "---|" * len(TABLE_GAMES)]
        for k in range(5):
            cells = [f"{100 * f['win_prob'][k][c]:.1f} [{100 * f['low'][k][c]:.1f}, {100 * f['high'][k][c]:.1f}]"
                     for c in cols]
            lines.append(f"| {k + 1} | " + " | ".join(cells) + " |")
        lines += ["", f"Same curves with the red team varied instead: largest difference "
                      f"{f['max_difference_red_varied_points']:.2f} points (the blue side term).", ""]
    return lines


def plot_accuracy(plt, out_dir: Path, ex: dict) -> None:
    rows = ex["accuracy"]["rows"]
    y_functions = list(dict.fromkeys(r["y_function"] for r in rows))
    networks = list(dict.fromkeys(r["network"] for r in rows))
    x = np.arange(len(networks))
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(10, 7.4), sharex=True)
    for i, (yf, color, marker) in enumerate(zip(y_functions, (BLUE, ORANGE), ("o", "s"))):
        rs = [r for r in rows if r["y_function"] == yf]
        pos = x + (i - (len(y_functions) - 1) / 2) * 0.22
        for a, key, prefix in ((ax, "accuracy", ""), (ax2, "gain_vs_draft", "gain_")):
            v = np.array([r[key] for r in rs])
            err = np.array([v - [r[f"{prefix}low"] for r in rs], [r[f"{prefix}high"] for r in rs] - v])
            a.errorbar(pos, 100 * v, yerr=100 * err, fmt=marker, color=color, elinewidth=1.5, capsize=3,
                       markersize=7, label=f"Y: {yf}")
    ax2.axhline(0, color=INK2, linewidth=0.8)
    ax2.set_xticks(x, [n.replace(" + ", "\n+ ") for n in networks])
    ax.set_ylabel("Accuracy on the test games (%)")
    ax2.set_ylabel("Accuracy points over the draft alone")
    ax.set_title("Experiment 1: accuracy of each network (95% intervals)", loc="left")
    ax2.set_title("Gain over the draft alone, paired on the same test games (95% intervals)", loc="left")
    for a in (ax, ax2):
        a.grid(axis="x", visible=False)
    ax.legend(loc="upper left")
    _save(fig, out_dir / "experiment1_accuracy.png")


def _paired_bars(ax, names, get, fmt) -> None:
    x = np.arange(len(names))
    for j, (color, label) in enumerate(((BLUE, "not tilted (Z = 0)"), (ORANGE, "tilted (Z = 1)"))):
        rows = [get(n, j) for n in names]
        vals = np.array([r["value"] for r in rows])
        lo, hi = np.array([r["low"] for r in rows]), np.array([r["high"] for r in rows])
        pos = x + (j - 0.5) * 0.34
        ax.bar(pos, vals, width=0.32, color=color, label=label, yerr=[vals - lo, hi - vals],
               error_kw={"ecolor": INK2, "capsize": 3, "linewidth": 1})
        for p, v, l, h in zip(pos, vals, lo, hi):
            ax.annotate(fmt(v), (p, l if v < 0 else h), xytext=(0, -13 if v < 0 else 4),
                        textcoords="offset points", ha="center", color=INK)
    ax.axhline(0, color=INK2, linewidth=0.8)
    ax.margins(y=0.2)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)


def plot_tilt(plt, out_dir: Path, ex: dict) -> None:
    variants = ex["tilt"]["variants"]
    names = list(variants)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    _paired_bars(ax, names, lambda n, j: variants[n][("normal", "tilted")[j]], lambda v: f"{v:.2f}")
    ax.set_xticks(np.arange(len(names)), names)
    ax.set_ylabel("Player function P (logit), mean over player states")
    ax.set_title("Experiment 2: player function, not tilted vs tilted", loc="left")

    _paired_bars(ax2, names, lambda n, j: variants[n]["real_matches_team_win_prob"][f"Z = {j}"],
                 lambda v: f"{v:.1f}%")
    d = [variants[n]["real_matches_win_prob_points"] for n in names]
    ax2.set_xticks(np.arange(len(names)), [f"{n}\nZ = 0 to 1: {r['value']:+.1f} points [{r['low']:.1f}, {r['high']:.1f}]"
                                           for n, r in zip(names, d)])
    ax2.axhline(50, color=INK2, linewidth=0.8, linestyle="--")
    ax2.set_ylim(0, 65)
    ax2.set_ylabel("Win probability of the player's team (%)")
    ax2.set_title("Team win probability in the test games, 95% intervals", loc="left")
    _save(fig, out_dir / "experiment2_tilt.png")


def plot_mastery_curves(plt, out_dir: Path, ex: dict) -> None:
    m = ex["mastery"]
    grid = np.array(m["grid"])
    fixed = m["red_team_games"]
    functions = list(m["functions"])
    fig, axes = plt.subplots(1, len(functions), figsize=(5.6 * len(functions), 4.4), sharey=True, squeeze=False)
    for ax, p_function in zip(axes[0], functions):
        f = m["functions"][p_function]
        step = "post" if p_function == "mastery bins" else None
        for k in range(5):
            ax.fill_between(grid, 100 * np.array(f["low"][k]), 100 * np.array(f["high"][k]), color=RAMP[k],
                            alpha=0.18, linewidth=0, step=step)
            ax.plot(grid, 100 * np.array(f["win_prob"][k]), color=RAMP[k], marker="o", markersize=3.5,
                    drawstyle=f"steps-{step}" if step else "default", label=f"{k + 1} player{'s' if k else ''}")
        ax.axhline(50, color=INK2, linewidth=0.8)
        ax.axvline(fixed, color=INK2, linewidth=0.8, linestyle=":")
        ax.annotate(f"red players: {fixed:.0f} games", (fixed, 0.98), xycoords=("data", "axes fraction"),
                    xytext=(-4, 0), textcoords="offset points", ha="right", va="top", color=INK2)
        ax.set_xscale("symlog", linthresh=1)
        ticks = [0, 1, 5, 20, 100, 200]
        ax.set_xticks(ticks, [str(t) for t in ticks])
        ax.set_xlim(0, grid[-1] * 1.05)
        ax.set_xlabel("Games on the champion of the varied blue players")
        selected = " (selected)" if p_function == ex["selected_p_function"] else ""
        ax.set_title(f"P {p_function}{selected}, Y logistic", loc="left")
    axes[0][0].set_ylabel("P(blue wins) (%), 95% band")
    axes[0][-1].legend(title="Blue players varied", loc="lower right")
    fig.suptitle("Experiment 3: champion mastery of k blue players", x=0.01, ha="left", fontsize=11)
    _save(fig, out_dir / "experiment3_mastery.png")


def plot_experiments(plt, out_dir: Path, ex: dict) -> None:
    plot_accuracy(plt, out_dir, ex)
    plot_tilt(plt, out_dir, ex)
    plot_mastery_curves(plt, out_dir, ex)
