from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from .app_export import app_data, write_app_data
from .data import Games, compute_history, own_result, time_split
from .evaluate import auc, confidence_table, describe_games, metrics, paired_bootstrap, write_outputs
from .experiments import run_experiments, win_points
from .form_checks import compare_form_variants, per_player_form
from .form_hmm import CHANNELS, LEVELS, form_sequences, infer_form, learn_form, performance_score, placebo_sequences
from .logistic import cross_fitted_draft
from .match_bn import MatchModel, select_match_model
from .mastery_ssm import computed_mastery, infer_mastery, learn_mastery
from .simulate import SimTruth
from .skill_ssm import learn_skill, run_skill

ABLATIONS = {
    "D only": ("D",),
    "D + S": ("D", "S"),
    "D + S + M": ("D", "S", "M"),
    "D + S + M + Z": ("D", "S", "M", "Z"),
    "D + S + A (computed mastery, no SSM)": ("D", "S", "A"),
    "D + S + M + Z (placebo order)": ("D", "S", "M", "Z placebo"),
}
FULL_MODELS = [(p, f) for p in ("linear", "mastery bins") for f in ("logistic", "random forest")]


def tilt_by_streak(g: Games, hist, preds: dict, z: np.ndarray, mask: np.ndarray) -> list[dict]:
    own = own_result(g)
    sel = np.repeat(mask, 10).reshape(-1, 10) & (hist.prev_res >= 0)
    blue = np.arange(10) < 5
    rows = []
    for label, cond in (("0", hist.streak == 0), ("1", hist.streak == 1), ("2", hist.streak == 2),
                        ("3+", hist.streak >= 3)):
        c = cond & sel
        row = {"losses_in_a_row": label, "n": int(c.sum()), "observed_win_rate": float(own[c].mean()),
               "p_tilted": float(z[c].mean())}
        for name, p in preds.items():
            row[name] = float(np.where(blue, p[:, None], 1.0 - p[:, None])[c].mean())
        rows.append(row)
    return rows


def episodes(path: np.ndarray, order: np.ndarray, start: np.ndarray) -> dict:
    seq = path.ravel()[order]
    begins = (seq == 1) & (start | (np.r_[0.0, seq[:-1]] == 0))
    n = int(begins.sum())
    return {"share_of_slots_decoded_tilted": float(seq.mean()), "episodes": n,
            "mean_episode_length": float(seq.sum() / n) if n else 0.0}


def selection_check(g: Games, nodes: dict, y, train, test) -> dict | None:
    if g.synced_until is None or g.complete is None:
        return None
    controls = {"tracked": np.isfinite(g.synced_until[g.player]).astype(np.float64),
                "complete": g.complete.astype(np.float64)}
    n = nodes | controls
    out = {}
    for part, before in (("controls", ("D",)), ("S", ("D",)), ("M", ("D", "S")), ("Z", ("D", "S", "M"))):
        row = {}
        for label, extra in (("without", ()), ("with", tuple(controls))):
            if part == "controls" and label == "with":
                continue
            base = before + extra
            after = base + (tuple(controls) if part == "controls" else (part,))
            p0 = MatchModel(inputs=base).fit(n, y, train).predict(n)
            p1 = MatchModel(inputs=after).fit(n, y, train).predict(n)
            row[f"{label}_controls"] = paired_bootstrap(y[test], p1[test], p0[test])
        out[part] = row
    return out


def run_pipeline(g: Games, out_dir: Path | None = None, placebo: bool = True, truth: SimTruth | None = None,
                 db_info: dict | None = None, restarts: int = 5, n_boot: int = 200, app_path: Path | None = None,
                 champ_names: dict | None = None, log=print) -> dict:
    hist = compute_history(g)
    sp = time_split(g)
    fit, train, test = sp["warmup"] | sp["train"], sp["train"], sp["test"]
    n_fit = int(fit.sum())
    y = g.y
    log(f"{len(g)} games, {g.n_players} players, {g.n_champs} champions")

    log("D: draft score (log-linear model, cross-fitted)")
    draft_model, draft = cross_fitted_draft(g, fit)

    log("S: TrueSkill state space model, EM with the extended Kalman filter and the RTS smoother")
    skill_params, skill_em = learn_skill(g, n_fit)
    skill = run_skill(g, skill_params)

    log("Z: form hidden Markov model, Baum-Welch with random restarts")
    seq = form_sequences(g, hist, n_fit)
    fit_rows = seq.order // 10 < n_fit
    form_params, form_em = learn_form(seq, fit_rows, restarts=restarts)
    form = infer_form(seq, form_params, g.player.shape)

    log("M: mastery state space model, EM with the Kalman filter and the RTS smoother")
    t_end = float(g.time[n_fit]) if n_fit < len(g) else None
    computed, mastery_info = computed_mastery(g, hist, until=t_end)
    mastery_params, mastery_em = learn_mastery(g, until=t_end)
    mastery = computed if mastery_params is None else infer_mastery(g, mastery_params)

    nodes = {"D": draft, "S": skill.m_pre, "Z": form["p_tilted_before"], "M": np.log1p(mastery),
             "A": np.log1p(computed), "M games": mastery}
    if placebo:
        log("Placebo: each emission replaced by the one of a random earlier game of the same player")
        pseq = placebo_sequences(seq)
        pparams, _ = learn_form(pseq, fit_rows, restarts=2)
        nodes["Z placebo"] = infer_form(pseq, pparams, g.player.shape)["p_tilted_before"]

    log("Match network: P, T and Y functions")
    preds, models = {"TrueSkill alone (no draft)": skill.pred}, {}
    for name, inputs in ABLATIONS.items():
        if all(k in nodes for k in inputs):
            models[name] = MatchModel(inputs=inputs).fit(nodes, y, train)
            preds[name] = models[name].predict(nodes)
    best_label, valid_scores = select_match_model(nodes, y, train)
    for p_function, y_function in FULL_MODELS:
        m = MatchModel(p_function=p_function, y_function=y_function).fit(nodes, y, train)
        name = f"Full model, {m.label}"
        models[name], preds[name] = m, m.predict(nodes)
    best = f"Full model, {best_label}"

    comparisons = {
        "D + S vs D only": ("D + S", "D only"),
        "D + S + M vs D + S": ("D + S + M", "D + S"),
        "D + S + M + Z vs D + S + M": ("D + S + M + Z", "D + S + M"),
        "SSM mastery M vs computed mastery A": ("D + S + M", "D + S + A (computed mastery, no SSM)"),
        "Real order vs placebo order": ("D + S + M + Z", "D + S + M + Z (placebo order)"),
        "Selected model vs D only": (best, "D only"),
    }
    gains = {k: paired_bootstrap(y[test], preds[a][test], preds[b][test])
             for k, (a, b) in comparisons.items() if a in preds and b in preds}
    base = preds["D only"]
    gains_vs_draft = {k: paired_bootstrap(y[test], p[test], base[test]) for k, p in preds.items() if k != "D only"}

    bins_weights = models["Full model, P mastery bins, Y logistic"].weights()
    mastery_effect = {k.replace("M: ", ""): {"logit": w, "win_prob_points": win_points(w)}
                      for k, w in bins_weights.items() if k.startswith("M: ")}
    linear = models["D + S + M + Z"].weights()

    selection = selection_check(g, nodes, y, train, test)

    lp_ok = np.isfinite(g.lp)
    skill_check = {"slots_with_lp": int(lp_ok.sum())}
    if lp_ok.sum() > 50:
        skill_check["spearman_skill_vs_lp"] = float(spearmanr(skill.m_pre[lp_ok], g.lp[lp_ok])[0])

    shown = {"D + S + M": preds["D + S + M"], "D + S + M + Z": preds["D + S + M + Z"]}
    results = {
        "data": describe_games(g, hist) | (db_info or {}),
        "split": {k: int(v.sum()) for k, v in sp.items()},
        "skill_ssm": {"params": vars(skill_params), "em": skill_em, "check": skill_check},
        "form_hmm": {
            "pi": form_params.pi.tolist(),
            "A": form_params.A.tolist(),
            "B": {c: {state: dict(zip(LEVELS[e], form_params.B[e, k, :len(LEVELS[e])].tolist()))
                      for k, state in enumerate(("normal", "tilted"))} for e, c in enumerate(CHANNELS)},
            "performance_score": performance_score(form_params).tolist(),
            "em": form_em,
            "decoding": episodes(form["viterbi"], seq.order, seq.start),
            "mean_p_tilted_before_a_game": float(form["p_tilted_before"].mean()),
            "p_tilted_before_a_game_5_and_95_percentiles": np.quantile(form["p_tilted_before"], [0.05, 0.95]).tolist(),
        },
        "mastery_ssm": {"params": None if mastery_params is None else vars(mastery_params), "em": mastery_em,
                        "computed_mastery": mastery_info},
        "match_bn": {"validation_logloss": valid_scores, "selected": best, "weights_linear": linear,
                     "one_tilted_player_win_prob_points": win_points(linear.get("Z", 0.0)),
                     "mastery_effect": mastery_effect},
        "test_metrics": {k: metrics(y[test], p[test]) for k, p in preds.items()},
        "gains": gains,
        "gains_vs_draft": gains_vs_draft,
        "selection_check": selection,
        "tilt_by_losing_streak_test": tilt_by_streak(g, hist, shown, form["p_tilted_before"], test),
        "confidence": {"full": confidence_table(y[test], preds[best][test]),
                       "draft": confidence_table(y[test], preds["D only"][test])},
    }
    results["experiments"] = run_experiments(nodes, y, train, test, models, models[best].p_function, n_boot, log)
    log("Form HMM checks: variants of Delta, per-player parameters")
    results["form_checks"] = {"variants": compare_form_variants(g, hist, n_fit, nodes, y, train, test, log=log),
                              "per_player": per_player_form(g, seq, form_params, n_fit, test)}
    if truth is not None:
        z = truth.z.ravel()
        viterbi = form["viterbi"].ravel()
        results["simulation_truth"] = {
            "true_skill_drift_q": truth.config.drift_sd ** 2,
            "true_initial_skill_var": truth.config.skill_sd ** 2,
            "corr_skill_estimate_vs_true_skill": float(np.corrcoef(skill.m_pre.ravel(), truth.skill.ravel())[0, 1]),
            "true_share_tilted": float(z.mean()),
            "auc_p_tilted_before_vs_truth": auc(z, form["p_tilted_before"].ravel()),
            "auc_p_tilted_smoothed_vs_truth": auc(z, form["p_tilted_smoothed"].ravel()),
            "viterbi_precision": float(z[viterbi == 1].mean()) if viterbi.any() else float("nan"),
            "viterbi_recall": float(viterbi[z == 1].mean()),
            "true_points_per_game": truth.config.points_per_game,
            "spearman_mastery_vs_true_lifetime_games": float(spearmanr(mastery.ravel(), truth.lifetime_games.ravel())[0]),
        }
    if out_dir is not None:
        write_outputs(Path(out_dir), results, preds, y, test, best, g, form, seq,
                      None if truth is None else truth.z)
    if app_path is not None:
        write_app_data(app_path, app_data(g, sp, hist, nodes, skill.v_pre, models, best, draft_model, results,
                                          champ_names))
    return results
