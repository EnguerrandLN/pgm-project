from pathlib import Path

import numpy as np
from scipy.special import expit, logit

from .data import (
    MASTERY_LABELS,
    Games,
    compute_history,
    mastery_design,
    mastery_labels,
    mastery_reference,
    rule_design,
    time_split,
)
from .evaluate import bic_table, describe_games, logloss, metrics, paired_bootstrap, tilt_table, write_outputs
from .filtering import fit_lp_measurement, run_filter, tune_skill_filter
from .logistic import DraftModel, StaticSkill, fit_logistic
from .simulate import SimTruth
from .static_bn import run_static_bn
from .tilt import baum_welch, decode_tilt, fit_tilt, gibbs_tilt, profile_delta, shuffled_prev_res, tilt_example


def run_pipeline(g: Games, out_dir: Path | None = None, em_iter: int = 4, placebo: bool = True,
                 gibbs_games: int = 2000, truth: SimTruth | None = None, db_info: dict | None = None,
                 profile: bool = False, log=print) -> dict:
    hist = compute_history(g)
    sp = time_split(g)
    fit, train, test = sp["warmup"] | sp["train"], sp["train"], sp["test"]
    y = g.y
    preds: dict[str, np.ndarray] = {}
    n_params: dict[str, int] = {}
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
    n_params["M1b dynamic skill"] = k_skill = 3

    log("M1c: + rank / LP as a noisy measurement of the skill")
    p1, lp_info = fit_lp_measurement(g, hist, d, p1, train)
    if lp_info["used"]:
        r1 = run_filter(g, hist, d, p1)
        preds["M1c + rank / LP"] = r1.pred
        n_params["M1c + rank / LP"] = k_skill = 6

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
    n_params["M2 + mastery"] = k2 = k_skill + Xm.shape[1]

    log("Baseline: + observed tilt rule (3 losses in a row) and last result")
    Xr = rule_design(hist)
    base2 = logit(np.clip(r2.pred, 1e-9, 1 - 1e-9))
    w_r, _ = fit_logistic(Xr[train], y[train], base2[train], l2=1.0, intercept=False)
    preds["M2 + tilt rule"] = expit(base2 + Xr @ w_r)
    n_params["M2 + tilt rule"] = k2 + 2

    log("M3: + hidden form (HMM, maximum likelihood with the forward pass)")
    p3, tilt_fit = fit_tilt(g, hist, off2, p1, score_mask=train)
    r3 = run_filter(g, hist, off2, p3)
    _, em_trace = baum_welch(g, hist, off2, p3, fit, n_iter=em_iter)
    preds["M3 + hidden form"] = r3.pred
    n_params["M3 + hidden form"] = k2 + 6

    log("Tilt decoding (forward-backward and Viterbi)")
    decoding, gamma, path = decode_tilt(g, hist, r3, p3, truth)
    example = tilt_example(g, hist, r3, gamma, path, truth)

    log("Static Bayesian network (discretized, BDeu and BIC structure search)")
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
        "data": describe_games(g, hist) | (db_info or {}),
        "split": {k: int(v.sum()) for k, v in sp.items()},
        "test_metrics": table,
        "logloss_gain_vs_draft_and_controls": gains,
        "bic_on_training_games": bic_table(y, preds, train, n_params),
        "skill_filter": {"var0": p1.var0, "tau2_game": p1.tau2_game, "tau2_hour": p1.tau2_hour},
        "lp_measurement": {k: v for k, v in lp_info.items() if k != "trials"},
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
        "tilt_decoding": decoding,
        "static_bn": bn,
    }

    if profile:
        log("Profile likelihood of the tilt penalty delta")
        rows = profile_delta(g, hist, off2, p3, train)
        best = max(r["train_loglik"] for r in rows)
        for r in rows:
            r["loglik_minus_best"] = r["train_loglik"] - best
        results["delta_profile"] = {"fitted_delta": p3.delta, "fitted_train_loglik": float(
            -logloss(y[train], r3.pred[train]) * train.sum()), "rows": rows}

    if g.complete is not None:
        full = test & g.complete.all(axis=1)
        if full.sum() >= 300:
            results["test_metrics_games_with_10_complete_histories"] = {
                name: metrics(y[full], p[full]) for name, p in preds.items()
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
        no_lp = run_filter(g, hist, d, p1.with_(lp=None))
        results["simulation_truth"] = {
            "delta": cfg.delta, "a_loss": list(cfg.a[0]), "a_win": list(cfg.a[1]), "pi0": cfg.pi0,
            "mastery_w_relative_to_reference": {
                MASTERY_LABELS[j]: cfg.mastery_w[j] - cfg.mastery_w[ref] for j in range(ref)
            },
            "skill_correlation_filtered_vs_true": float(np.corrcoef(r3.mu_pre[test].ravel(), truth.skill[test].ravel())[0, 1]),
            "skill_correlation_without_lp": float(np.corrcoef(no_lp.mu_pre[test].ravel(), truth.skill[test].ravel())[0, 1]),
            "mean_p_tilted_when_truly_tilted": float(r3.pi_post.ravel()[tz == 1].mean()),
            "mean_p_tilted_when_not_tilted": float(r3.pi_post.ravel()[tz == 0].mean()),
        }

    if out_dir is not None:
        write_outputs(Path(out_dir), results, preds, y, test, example)
    return results
