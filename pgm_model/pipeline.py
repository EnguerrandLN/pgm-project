import json
from pathlib import Path

import numpy as np
from scipy.special import expit, logit

from .bn import DiscreteBN
from .data import Games, time_split
from .draft import DraftModel
from .evaluate import calibration, metrics, paired_bootstrap
from .features import (
    MASTERY_LABELS,
    History,
    compute_history,
    mastery_design,
    mastery_labels,
    mastery_reference,
    own_result,
    past_winrate,
    rule_design,
    team_diff,
)
from .filtering import run_filter
from .gibbs import gibbs_tilt
from .hmm import baum_welch, fit_tilt
from .linear import fit_logistic
from .skill import StaticSkill, tune_skill_filter
from .simulate import SimTruth

BN_NAMES = ["Draft", "Skill", "Mastery", "TiltRule", "RecentForm", "Win"]


def _bins(x, fit_mask, n_bins):
    edges = np.unique(np.quantile(x[fit_mask], np.linspace(0, 1, n_bins + 1)[1:-1]))
    return np.digitize(x, edges), len(edges) + 1


def static_bn_variables(g: Games, hist: History, draft_logit: np.ndarray, fit_mask: np.ndarray):
    if np.isfinite(g.lp).mean() >= 0.5:
        lp = np.where(np.isfinite(g.lp), g.lp, np.nanmean(g.lp[fit_mask]))
        skill, skill_source = team_diff(lp), "rank / LP"
    else:
        skill, skill_source = team_diff(past_winrate(hist)), "past win rate"
    d, cd = _bins(draft_logit, fit_mask, 5)
    s, cs = _bins(skill, fit_mask, 5)
    m, cm = _bins(team_diff(np.log1p(hist.n_champ)), fit_mask, 3)
    t = (np.sign(team_diff(hist.streak >= 3)) + 1).astype(np.int64)
    f = np.digitize(team_diff(hist.prev_res == 1), [-1.5, 1.5])
    data = np.stack([d, s, m, t, f, g.y.astype(np.int64)], axis=1).astype(np.int64)
    return data, [cd, cs, cm, 3, 3, 2], skill_source


def run_static_bn(g, hist, draft_logit, fit_mask):
    data, card, skill_source = static_bn_variables(g, hist, draft_logit, fit_mask)
    fit_data = data[fit_mask]
    naive = DiscreteBN(BN_NAMES, card)
    naive.set_parents("Win", BN_NAMES[:-1])
    naive.fit(fit_data)
    learned = DiscreteBN(BN_NAMES, card)
    learned.hill_climb(fit_data, kind="bdeu", ess=10.0, max_parents=3, sinks=("Win",))
    learned.fit(fit_data)
    tilt_query = {
        name: float(learned.query("Win", {"TiltRule": v})[1])
        for name, v in (("blue has fewer players on 3+ losses", 0), ("equal", 1), ("blue has more", 2))
    }
    return {
        "skill_variable": skill_source,
        "naive_structure_bdeu": naive.score(fit_data, "bdeu"),
        "learned_structure_bdeu": learned.score(fit_data, "bdeu"),
        "learned_edges": learned.edges(),
        "p_win_given_tilt_rule": tilt_query,
        "pred_naive": naive.predict_proba(data, "Win")[:, 1],
        "pred_learned": learned.predict_proba(data, "Win")[:, 1],
    }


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


def shuffled_prev_res(g: Games, hist: History, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    flat_p = g.player.ravel()
    pr = hist.prev_res.ravel().copy()
    order = np.argsort(flat_p, kind="stable")
    bounds = np.flatnonzero(np.r_[True, flat_p[order][1:] != flat_p[order][:-1], True])
    for b, e in zip(bounds[:-1], bounds[1:]):
        idx = order[b:e]
        valid = idx[pr[idx] >= 0]
        pr[valid] = rng.permutation(pr[valid])
    return pr.reshape(hist.prev_res.shape)


def run_pipeline(g: Games, out_dir: Path | None = None, em_iter: int = 4, placebo: bool = True,
                 gibbs_games: int = 2000, truth: SimTruth | None = None, log=print) -> dict:
    hist = compute_history(g)
    sp = time_split(g)
    fit, train, test = sp["warmup"] | sp["train"], sp["train"], sp["test"]
    y = g.y
    preds: dict[str, np.ndarray] = {}
    log(f"{len(g)} games, {g.n_players} players, {g.n_champs} champions")

    log("M0: draft (log-linear model, MAP)")
    draft = DraftModel().fit(g, fit)
    d = draft.logit(g)
    preds["M0 draft"] = expit(d)

    log("M1a: static skill (Bradley-Terry, MAP)")
    preds["M1a static skill"] = expit(StaticSkill().fit(g, d, fit).logit(g, d))

    log("M1b: dynamic skill (extended Kalman filter)")
    p1, skill_trials = tune_skill_filter(g, hist, d, train)
    r1 = run_filter(g, hist, d, p1)
    preds["M1b dynamic skill"] = r1.pred

    log("M2: + champion mastery")
    ref = mastery_reference(hist, fit)
    low_labels, ref_label = mastery_labels(ref)
    Xm = mastery_design(hist, ref)
    w_m, r2 = np.zeros(Xm.shape[1]), r1
    for _ in range(2):
        off = logit(np.clip(r2.pred, 1e-9, 1 - 1e-9)) - Xm @ w_m
        w_m, _ = fit_logistic(Xm[train], y[train], off[train], l2=1.0, intercept=False)
        r2 = run_filter(g, hist, d + Xm @ w_m, p1)
    off2 = d + Xm @ w_m
    preds["M2 + mastery"] = r2.pred

    log("Baseline: + observed tilt rule (3 losses in a row) and last result")
    Xr = rule_design(hist)
    base2 = logit(np.clip(r2.pred, 1e-9, 1 - 1e-9))
    w_r, _ = fit_logistic(Xr[train], y[train], base2[train], l2=1.0, intercept=False)
    preds["M2 + tilt rule"] = expit(base2 + Xr @ w_r)

    log("M3: + hidden form (HMM, maximum likelihood with the forward pass)")
    p3, tilt_fit = fit_tilt(g, hist, off2, p1, score_mask=train)
    r3 = run_filter(g, hist, off2, p3)
    _, em_trace = baum_welch(g, hist, off2, p3, fit, n_iter=em_iter)
    preds["M3 + hidden form"] = r3.pred

    log("Static Bayesian network (discretized, BDeu structure search)")
    bn = run_static_bn(g, hist, d, fit)
    preds["Static BN (naive structure)"] = bn.pop("pred_naive")
    preds["Static BN (learned structure)"] = bn.pop("pred_learned")

    table = {name: metrics(y[test], p[test]) for name, p in preds.items()}
    gains = {
        name: paired_bootstrap(y[test], p[test], preds["M0 draft"][test])
        for name, p in preds.items() if name != "M0 draft"
    }
    gains["M3 vs M2"] = paired_bootstrap(y[test], preds["M3 + hidden form"][test], preds["M2 + mastery"][test])
    gains["M2 + tilt rule vs M2"] = paired_bootstrap(y[test], preds["M2 + tilt rule"][test], preds["M2 + mastery"][test])

    results = {
        "n_games": len(g),
        "n_players": g.n_players,
        "split": {k: int(v.sum()) for k, v in sp.items()},
        "test_metrics": table,
        "logloss_gain_vs_draft_and_controls": gains,
        "skill_filter": {"var0": p1.var0, "tau2_game": p1.tau2_game, "tau2_hour": p1.tau2_hour},
        "mastery_reference": ref_label,
        "mastery_effect": {
            label: {"logit": float(w), "win_prob_points": float(100 * (expit(w) - 0.5))}
            for label, w in zip(low_labels, w_m)
        } | {ref_label: {"logit": 0.0, "win_prob_points": 0.0}},
        "tilt_rule_logit": {"3+ losses in a row": float(w_r[0]), "won last game": float(w_r[1])},
        "hidden_form": {
            "delta": p3.delta,
            "win_prob_points_one_tilted_player": float(100 * (expit(-p3.delta) - 0.5)),
            "p_tilt_after_loss": {"from normal": float(p3.a[0, 0]), "from tilted": float(p3.a[0, 1])},
            "p_tilt_after_win": {"from normal": float(p3.a[1, 0]), "from tilted": float(p3.a[1, 1])},
            "pi0_after_break": p3.pi0,
            "fit": tilt_fit,
            "baum_welch_from_the_optimum": em_trace,
        },
        "tilt_by_losing_streak_test": tilt_table(
            g, hist, {"M2": preds["M2 + mastery"], "M3": preds["M3 + hidden form"]}, r3.pi_pre, test,
            p3.delta, truth
        ),
        "static_bn": bn,
    }

    if placebo:
        log("Placebo: previous results shuffled within each player")
        pr_shuffled = shuffled_prev_res(g, hist)
        p_pl, _ = fit_tilt(g, hist, off2, p1, score_mask=train, prev_res=pr_shuffled)
        r_pl = run_filter(g, hist, off2, p_pl, pr_shuffled)
        results["placebo"] = {
            "test_logloss": metrics(y[test], r_pl.pred[test])["logloss"],
            "gain_of_real_order_over_placebo": paired_bootstrap(y[test], r3.pred[test], r_pl.pred[test]),
            "delta": p_pl.delta,
            "p_tilt_after_loss": p_pl.a[0].tolist(),
            "p_tilt_after_win": p_pl.a[1].tolist(),
        }

    if gibbs_games:
        log("Check of the mean-field approximation with Gibbs sampling")
        idx = np.flatnonzero(train)[-gibbs_games:]
        mask = np.zeros(len(g), dtype=bool)
        mask[idx] = True
        post, mf = gibbs_tilt(g, hist, r3, off2, p3, mask, n_sweeps=200, burn=50)
        ok = np.isfinite(post) & np.isfinite(mf)
        results["gibbs_check"] = {
            "slots": int(ok.sum()),
            "correlation_gibbs_vs_mean_field": float(np.corrcoef(post[ok], mf[ok])[0, 1]),
            "mean_abs_difference": float(np.mean(np.abs(post[ok] - mf[ok]))),
        }

    if truth is not None:
        cfg = truth.config
        tz = truth.z.ravel()
        results["simulation_truth"] = {
            "delta": cfg.delta, "a_loss": list(cfg.a[0]), "a_win": list(cfg.a[1]), "pi0": cfg.pi0,
            "mastery_w_relative_to_reference": {
                MASTERY_LABELS[j]: cfg.mastery_w[j] - cfg.mastery_w[ref] for j in range(ref)
            },
            "skill_correlation_filtered_vs_true": float(np.corrcoef(r3.mu_pre[test].ravel(), truth.skill[test].ravel())[0, 1]),
            "mean_p_tilted_when_truly_tilted": float(r3.pi_post.ravel()[tz == 1].mean()),
            "mean_p_tilted_when_not_tilted": float(r3.pi_post.ravel()[tz == 0].mean()),
        }

    if out_dir is not None:
        write_outputs(Path(out_dir), results, preds, y, test)
    return results


def write_outputs(out_dir: Path, results: dict, preds: dict, y: np.ndarray, test: np.ndarray) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")

    lines = ["# Results", "", f"{results['n_games']} games, {results['n_players']} players. "
             f"Test set: the last {results['split']['test']} games.", "",
             "| Model | Log-loss | Accuracy | Brier | AUC |", "|---|---|---|---|---|"]
    for name, m in results["test_metrics"].items():
        lines.append(f"| {name} | {m['logloss']:.4f} | {m['accuracy']:.4f} | {m['brier']:.4f} | {m['auc']:.4f} |")
    lines += ["", "Log-loss gain (positive = better), 95% bootstrap interval:", "",
              "| Comparison | Gain | Interval |", "|---|---|---|"]
    for name, gnf in results["logloss_gain_vs_draft_and_controls"].items():
        label = name if " vs " in name else f"{name} vs M0 draft"
        lines.append(f"| {label} | {gnf['gain']:.4f} | [{gnf['low']:.4f}, {gnf['high']:.4f}] |")
    hf = results["hidden_form"]
    lines += ["", "## Hidden form (tilt)", "",
              f"- delta = {hf['delta']:.3f} (one tilted player: {hf['win_prob_points_one_tilted_player']:.1f} "
              "win probability points in an even game)",
              f"- P(tilted | loss): {hf['p_tilt_after_loss']['from normal']:.3f} from normal, "
              f"{hf['p_tilt_after_loss']['from tilted']:.3f} from tilted",
              f"- P(tilted | win): {hf['p_tilt_after_win']['from normal']:.3f} from normal, "
              f"{hf['p_tilt_after_win']['from tilted']:.3f} from tilted",
              f"- P(tilted) after a break: {hf['pi0_after_break']:.3f}"]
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
    lines += ["", "## Champion mastery", "", f"Reference: {results['mastery_reference']}.", "",
              "| Games on the champion | Logit | Win probability points |",
              "|---|---|---|"]
    for label, v in results["mastery_effect"].items():
        lines.append(f"| {label} | {v['logit']:.3f} | {v['win_prob_points']:.2f} |")
    bn = results["static_bn"]
    lines += ["", "## Static Bayesian network", "",
              f"- Skill variable: {bn['skill_variable']}",
              f"- BDeu score: naive structure {bn['naive_structure_bdeu']:.1f}, "
              f"learned structure {bn['learned_structure_bdeu']:.1f}",
              f"- Learned edges: {', '.join(f'{a} -> {b}' for a, b in bn['learned_edges'])}"]
    if "simulation_truth" in results:
        lines += ["", "## Simulation: true values", "", "```", json.dumps(results["simulation_truth"], indent=2), "```"]
    (out_dir / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    _plots(out_dir, results, preds, y, test)


def _plots(out_dir: Path, results: dict, preds: dict, y: np.ndarray, test: np.ndarray) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 5))
    for name in ("M0 draft", "M1b dynamic skill", "M3 + hidden form"):
        cal = calibration(y[test], preds[name][test])
        ax.plot([c["predicted"] for c in cal], [c["observed"] for c in cal], marker="o", label=name)
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1)
    ax.set_xlabel("Predicted P(blue wins)")
    ax.set_ylabel("Observed frequency")
    ax.set_title("Calibration on the test games")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "calibration.png", dpi=150)
    plt.close(fig)

    rows = results["tilt_by_losing_streak_test"]
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(x - 0.25, [r["observed_win_rate"] for r in rows], 0.25, label="Observed")
    ax.bar(x, [r["M2"] for r in rows], 0.25, label="M2 (no form)")
    ax.bar(x + 0.25, [r["M3"] for r in rows], 0.25, label="M3 (hidden form)")
    ax.set_xticks(x, [r["losses_in_a_row"] for r in rows])
    ax.set_xlabel("Losses in a row before the game")
    ax.set_ylabel("Win rate of the player")
    lo = min(min(r["observed_win_rate"], r["M2"], r["M3"]) for r in rows)
    ax.set_ylim(max(0.0, lo - 0.05), None)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "tilt_by_streak.png", dpi=150)
    plt.close(fig)

    labels = list(results["mastery_effect"])
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(labels, [results["mastery_effect"][k]["win_prob_points"] for k in labels])
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel(f"Win probability points (vs {results['mastery_reference']})")
    ax.set_title("Effect of champion mastery")
    fig.tight_layout()
    fig.savefig(out_dir / "mastery.png", dpi=150)
    plt.close(fig)
