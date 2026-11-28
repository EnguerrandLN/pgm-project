import warnings

import numpy as np
import pandas as pd

with warnings.catch_warnings():
    warnings.simplefilter("ignore", FutureWarning)
    from pgmpy.causal_discovery import ExpertKnowledge, HillClimbSearch
    from pgmpy.inference import VariableElimination
    from pgmpy.models import DiscreteBayesianNetwork
    from pgmpy.parameter_estimator import DiscreteBayesianEstimator
    from pgmpy.structure_score import BDeu, BIC

from .data import Games, History, past_winrate, team_diff

NAMES = ["Draft", "Skill", "Mastery", "TiltRule", "RecentForm", "Win"]
CAUSES = NAMES[:-1]


def _bins(x, fit_mask, n_bins):
    edges = np.unique(np.quantile(x[fit_mask], np.linspace(0, 1, n_bins + 1)[1:-1]))
    return np.digitize(x, edges), len(edges) + 1


def network_variables(g: Games, hist: History, draft_logit: np.ndarray, fit_mask: np.ndarray):
    if np.isfinite(g.lp).mean() >= 0.5:
        lp = np.where(np.isfinite(g.lp), g.lp, np.nanmean(g.lp[fit_mask]))
        skill, skill_source = team_diff(lp), "rank / LP"
    else:
        skill, skill_source = team_diff(past_winrate(hist)), "past win rate"
    draft, n_draft = _bins(draft_logit, fit_mask, 5)
    skill, n_skill = _bins(skill, fit_mask, 5)
    mastery, n_mastery = _bins(team_diff(np.log1p(hist.n_champ)), fit_mask, 3)
    tilt_rule = (np.sign(team_diff(hist.streak >= 3)) + 1).astype(np.int64)
    recent_form = np.digitize(team_diff(hist.prev_res == 1), [-1.5, 1.5])
    data = pd.DataFrame({"Draft": draft, "Skill": skill, "Mastery": mastery, "TiltRule": tilt_rule,
                         "RecentForm": recent_form, "Win": g.y.astype(np.int64)})
    states = {name: list(range(k)) for name, k in zip(NAMES, [n_draft, n_skill, n_mastery, 3, 3, 2])}
    return data, states, skill_source


def learn_structure(data: pd.DataFrame, states: dict, score: str) -> list[tuple[str, str]]:
    scorer = BDeu(data, equivalent_sample_size=10, state_names=states) if score == "bdeu" else BIC(data, state_names=states)
    search = HillClimbSearch(scoring_method=scorer, max_indegree=3, return_type="dag", show_progress=False,
                             expert_knowledge=ExpertKnowledge(forbidden_edges=[("Win", c) for c in CAUSES]))
    return sorted(search.fit(data).causal_graph_.edges())


def fit_network(edges, data: pd.DataFrame, states: dict) -> DiscreteBayesianNetwork:
    model = DiscreteBayesianNetwork(edges)
    model.add_nodes_from(NAMES)
    estimator = DiscreteBayesianEstimator(state_names=states, prior_type="BDeu", equivalent_sample_size=1)
    model.add_cpds(*estimator.fit(model, data).parameters_)
    return model


def p_blue_wins(model: DiscreteBayesianNetwork, evidence: dict) -> float:
    return float(VariableElimination(model).query(["Win"], evidence=evidence, show_progress=False).values[1])


def predict(model: DiscreteBayesianNetwork, data: pd.DataFrame) -> np.ndarray:
    keys, inverse = np.unique(data[CAUSES].to_numpy(), axis=0, return_inverse=True)
    probs = np.array([p_blue_wins(model, dict(zip(CAUSES, map(int, k)))) for k in keys])
    return probs[inverse.ravel()]


def run_static_bn(g: Games, hist: History, draft_logit: np.ndarray, fit_mask: np.ndarray) -> dict:
    data, states, skill_source = network_variables(g, hist, draft_logit, fit_mask)
    fit_data = data[fit_mask]
    naive_edges = [(c, "Win") for c in CAUSES]
    bdeu_edges = learn_structure(fit_data, states, "bdeu")
    bic_edges = learn_structure(fit_data, states, "bic")
    naive = fit_network(naive_edges, fit_data, states)
    learned = fit_network(bdeu_edges, fit_data, states)
    bdeu = BDeu(fit_data, equivalent_sample_size=10, state_names=states)
    bic = BIC(fit_data, state_names=states)
    top_mastery = len(states["Mastery"]) - 1
    combos = {
        "blue: more players on 3+ losses and lower mastery": {"TiltRule": 2, "Mastery": 0},
        "blue: fewer players on 3+ losses and higher mastery": {"TiltRule": 0, "Mastery": top_mastery},
        "blue: weaker draft, more players on 3+ losses": {"Draft": 0, "TiltRule": 2},
    }
    return {
        "skill_variable": skill_source,
        "naive_structure_bdeu": bdeu.score(naive),
        "learned_structure_bdeu": bdeu.score(learned),
        "naive_structure_bic": bic.score(naive),
        "learned_structure_bic": bic.score(learned),
        "learned_edges": bdeu_edges,
        "learned_edges_with_bic": bic_edges,
        "p_blue_win_by_bin": {c: [p_blue_wins(learned, {c: v}) for v in states[c]] for c in CAUSES},
        "p_blue_win_combined_evidence": {k: p_blue_wins(learned, e) for k, e in combos.items()},
        "pred_naive": predict(naive, data),
        "pred_learned": predict(learned, data),
    }
