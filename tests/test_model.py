import dataclasses
import itertools
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).parent.parent))

from pgm_data.db import connect
from pgm_model.data import (
    ROLES,
    Games,
    calibrate_points_per_game,
    compute_history,
    first_use,
    lifetime_experience,
    load_games,
    own_result,
    team_diff,
)
from pgm_model.experiments import bootstrap_accuracy, mirrored_matches, win_curves
from pgm_model.evaluate import confidence_table
from pgm_model.form_hmm import (
    HMMParams,
    Sequences,
    baum_welch,
    form_sequences,
    forward_backward,
    placebo_sequences,
    random_params,
    viterbi,
)
from pgm_model.kalman import SSMParams, build_chains, fit_ssm, kalman_filter, rts_smoother
from pgm_model.logistic import cross_fitted_draft, fit_logistic
from pgm_model.mastery_ssm import learn_mastery
from pgm_model.match_bn import MatchModel
from pgm_model.simulate import SimConfig, simulate
from pgm_model.skill_ssm import SkillParams, run_skill

PI = np.array([0.7, 0.3])
A = np.array([[0.8, 0.2], [0.4, 0.6]])


def enumerate_hmm(lik, start, pi, a, u=None):
    n = len(lik)
    a = a[None] if a.ndim == 2 else a
    u = np.zeros(n, dtype=int) if u is None else u
    total, marg, xi = 0.0, np.zeros((n, 2)), np.zeros(a.shape)
    best, best_p = None, -1.0
    for zs in itertools.product((0, 1), repeat=n):
        p = 1.0
        for k in range(n):
            p *= (pi[zs[k]] if start[k] else a[u[k], zs[k - 1], zs[k]]) * lik[k, zs[k]]
        total += p
        marg[np.arange(n), zs] += p
        for k in range(1, n):
            if not start[k]:
                xi[u[k], zs[k - 1], zs[k]] += p
        if p > best_p:
            best, best_p = np.array(zs), p
    return marg / total, xi / total, np.log(total), best


def sample_hmm(rng, n_chains, length, pi, a, B):
    obs, start = [], []
    for _ in range(n_chains):
        state = rng.choice(2, p=pi)
        for k in range(length):
            if k > 0:
                state = rng.choice(2, p=a[state])
            start.append(k == 0)
            obs.append([rng.choice(3, p=B[0, state]), rng.choice(2, p=B[1, state, :2]), rng.choice(3, p=B[2, state])])
    return np.array(obs, dtype=np.int64), np.array(start), None


def gaussian_chain_posterior(y, p: SSMParams):
    n = len(y)
    mean, var = np.empty(n), np.empty(n)
    mean[0], var[0] = p.mu0, p.var0
    for k in range(1, n):
        mean[k] = p.a * mean[k - 1] + p.b
        var[k] = p.a ** 2 * var[k - 1] + p.q
    cov = np.empty((n, n))
    for i in range(n):
        for j in range(n):
            lo, hi = min(i, j), max(i, j)
            cov[i, j] = p.a ** (hi - lo) * var[lo]
    seen = np.flatnonzero(np.isfinite(y))
    H = np.zeros((len(seen), n))
    H[np.arange(len(seen)), seen] = p.c
    S = H @ cov @ H.T + p.r * np.eye(len(seen))
    K = cov @ H.T @ np.linalg.inv(S)
    resid = y[seen] - H @ mean
    loglik = -0.5 * (len(seen) * np.log(2 * np.pi) + np.linalg.slogdet(S)[1] + resid @ np.linalg.solve(S, resid))
    return mean + K @ resid, cov - K @ H @ cov, loglik


def test_logistic_map_recovers_weights():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20000, 3))
    off = rng.normal(size=20000)
    w, b = np.array([0.8, -0.5, 0.3]), 0.2
    y = (rng.random(20000) < expit(X @ w + b + off)).astype(float)
    w_hat, b_hat = fit_logistic(X, y, off, l2=1e-3)
    assert np.allclose(w_hat, w, atol=0.06)
    assert abs(b_hat - b) < 0.06


def test_cross_fitted_draft_logit_ignores_the_results_of_its_own_block():
    g, _ = simulate(SimConfig(n_players=300, n_games=2000, seed=3))
    fit = np.arange(len(g)) < 1600
    block = np.array_split(np.flatnonzero(fit), 5)[2]
    _, d = cross_fitted_draft(g, fit)
    y = g.y.copy()
    y[block] = 1 - y[block]
    _, d_flipped = cross_fitted_draft(dataclasses.replace(g, y=y), fit)
    assert np.allclose(d[block], d_flipped[block])
    assert not np.allclose(d[~fit], d_flipped[~fit])


def test_simulation_and_history_are_consistent():
    g, truth = simulate(SimConfig(n_players=300, n_games=1500, seed=1))
    assert g.player.shape == g.champ.shape == truth.z.shape == (1500, 10)
    assert all(len(set(row)) == 10 for row in g.player)
    assert all(len(set(row)) == 10 for row in g.champ)
    assert np.all(np.diff(g.time) >= 0)

    hist = compute_history(g)
    own = own_result(g)
    last, count, streak, champ_count = {}, {}, {}, {}
    for k in range(len(g)):
        for s in range(10):
            i, c = g.player[k, s], g.champ[k, s]
            assert hist.prev_res[k, s] == last.get(i, -1)
            assert hist.n_games[k, s] == count.get(i, 0)
            assert hist.streak[k, s] == streak.get(i, 0)
            assert hist.n_champ[k, s] == champ_count.get((i, c), 0)
        for s in range(10):
            i, won = g.player[k, s], int(own[k, s])
            last[i] = won
            count[i] = count.get(i, 0) + 1
            streak[i] = 0 if won else streak.get(i, 0) + 1
            champ_count[(i, g.champ[k, s])] = champ_count.get((i, g.champ[k, s]), 0) + 1


@pytest.fixture
def crawler_db():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "pgm.db"
        conn = connect(path)
        day = 1_788_998_400_000
        games = [("EUW1_2", day + 7_200_000, 200, 0), ("EUW1_1", day + 3_600_000, 100, 0),
                 ("EUW1_3", day + 9_000_000, 100, 1)]
        for mid, t, winner, remake in games:
            conn.execute("INSERT INTO matches (match_id, game_creation, game_start, winning_team, ended_early) "
                         "VALUES (?, ?, ?, ?, ?)", (mid, t - 60_000, t, winner, remake))
            for team in (100, 200):
                for role in reversed(ROLES):
                    puuid = f"{'b' if team == 100 else 'r'}-{role}"
                    conn.execute("INSERT INTO participants (match_id, puuid, team_id, position, champion_id, win) "
                                 "VALUES (?, ?, ?, ?, ?, ?)",
                                 (mid, puuid, team, role, 10 * ROLES.index(role) + team // 100, int(team == winner)))
        conn.execute("INSERT INTO ladder_snapshots (snapshot_date, puuid, tier, league_points) "
                     "VALUES ('2026-09-09', 'b-TOP', 'MASTER', 120)")
        conn.execute("INSERT INTO population_players (puuid, tier, enrolled_at, synced_until) "
                     "VALUES ('b-TOP', 'MASTER', 0, ?)", ((day + 5_000_000) // 1000,))
        conn.commit()
        conn.close()
        yield path


def test_loader_reads_a_crawler_database(crawler_db):
    g = load_games(crawler_db)
    assert len(g) == 2
    assert g.y.tolist() == [1, 0]
    assert g.time[1] - g.time[0] == pytest.approx(1.0)
    assert [g.player_ids[i] for i in g.player[0]] == [f"b-{r}" for r in ROLES] + [f"r-{r}" for r in ROLES]
    assert g.lp[0, 0] == 120 and g.lp[1, 0] == 120
    assert np.isnan(g.lp[0, 1:]).all()
    assert g.lp_new[:, 0].tolist() == [True, False]
    assert g.complete[:, 0].tolist() == [True, False]
    assert not g.complete[:, 1:].any()


def test_first_use_flags_each_snapshot_once():
    player = np.array([[0, 1], [0, 1], [1, 0]])
    key = np.array([[5.0, 5.0], [5.0, 6.0], [6.0, 7.0]])
    valid = np.array([[True, False], [True, True], [True, True]])
    assert first_use(player, key, valid).tolist() == [[True, False], [False, True], [False, True]]


def test_mastery_snapshots_give_the_lifetime_games_on_the_champion():
    g, truth = simulate(SimConfig(n_players=300, n_games=6000, snapshot_days=(1.5, 3.0), seed=3))
    calib = calibrate_points_per_game(g, min_pairs=50)
    assert calib["used"]
    assert calib["points_per_game"] == pytest.approx(truth.config.points_per_game, rel=0.03)
    experience = lifetime_experience(g, compute_history(g), calib["points_per_game"])
    after = np.isfinite(experience)
    assert after.mean() > 0.3
    assert not after[g.time < 24 * 1.5].any()
    assert np.corrcoef(experience[after], truth.lifetime_games[after])[0, 1] > 0.97


def test_forward_backward_and_viterbi_match_enumeration():
    rng = np.random.default_rng(0)
    lik = rng.uniform(0.1, 0.9, (7, 2))
    start = np.array([True, False, False, True, False, False, False])
    gamma, xi, loglik, _, _ = forward_backward(lik, start, PI, A)
    marg, xi_exact, loglik_exact, best = enumerate_hmm(lik, start, PI, A)
    assert np.allclose(gamma, marg)
    assert np.allclose(xi, xi_exact[0])
    assert loglik == pytest.approx(loglik_exact)
    assert viterbi(lik, start, PI, A).tolist() == best.tolist()


def test_transitions_that_depend_on_the_previous_game_match_enumeration():
    rng = np.random.default_rng(3)
    lik = rng.uniform(0.1, 0.9, (7, 2))
    start = np.array([True, False, False, True, False, False, False])
    stack = rng.dirichlet([1.0, 1.0], size=(2, 2))
    u = np.array([0, 1, 0, 0, 0, 1, 1])
    gamma, xi, loglik, _, _ = forward_backward(lik, start, PI, stack, u)
    marg, xi_exact, loglik_exact, best = enumerate_hmm(lik, start, PI, stack, u)
    assert np.allclose(gamma, marg)
    assert np.allclose(xi, xi_exact)
    assert loglik == pytest.approx(loglik_exact)
    assert viterbi(lik, start, PI, stack, u).tolist() == best.tolist()


def test_shared_parameters_as_prior_pull_a_single_player_toward_them():
    rng = np.random.default_rng(4)
    obs, start, _ = sample_hmm(rng, 1, 40, PI, A, np.array([[[0.6, 0.3, 0.1], [0.1, 0.3, 0.6]],
                                                             [[0.5, 0.5, 0.0], [0.5, 0.5, 0.0]],
                                                             [[0.1, 0.3, 0.6], [0.6, 0.3, 0.1]]]))
    shared = random_params(np.random.default_rng(5))
    own, _ = baum_welch(obs, start, shared, n_iter=50)
    pulled, _ = baum_welch(obs, start, shared, n_iter=50, toward=shared, strength=1e6)
    assert np.allclose(pulled.A, shared.A, atol=1e-3) and np.allclose(pulled.B, shared.B, atol=1e-3)
    assert not np.allclose(own.B, shared.B, atol=1e-3)


def test_forward_prediction_uses_only_the_previous_games():
    rng = np.random.default_rng(1)
    lik = rng.uniform(0.1, 0.9, (5, 2))
    start = np.array([True, False, False, False, False])
    predicted = forward_backward(lik, start, PI, A)[3]
    changed = lik.copy()
    changed[3:] = rng.uniform(0.1, 0.9, (2, 2))
    assert np.allclose(predicted[:4], forward_backward(changed, start, PI, A)[3][:4])
    assert np.allclose(predicted[0], PI)


def test_baum_welch_increases_the_likelihood_and_recovers_the_transitions():
    rng = np.random.default_rng(2)
    B = np.zeros((3, 2, 3))
    B[0] = [[0.2, 0.3, 0.5], [0.6, 0.3, 0.1]]
    B[1, :, :2] = [[0.45, 0.55], [0.6, 0.4]]
    B[2] = [[0.5, 0.3, 0.2], [0.1, 0.3, 0.6]]
    obs, start, _ = sample_hmm(rng, 400, 30, PI, A, B)
    p, trace = baum_welch(obs, start, random_params(rng))
    assert np.all(np.diff(trace) > -1e-6)
    if p.B[0, 1, 0] < p.B[0, 0, 0]:
        p = HMMParams(pi=p.pi[::-1], A=p.A[::-1, ::-1], B=p.B[:, ::-1, :])
    assert np.allclose(p.A, A, atol=0.05)
    assert np.allclose(p.B[0], B[0], atol=0.05)


def test_form_sequences_start_a_session_after_a_break():
    g, _ = simulate(SimConfig(n_players=300, n_games=1500, seed=4))
    hist = compute_history(g)
    seq = form_sequences(g, hist, n_fit=1200)
    flat_player = g.player.ravel()[seq.order]
    assert np.all(np.diff(flat_player) >= 0)
    assert np.array_equal(seq.first, np.r_[True, flat_player[1:] != flat_player[:-1]])
    assert np.array_equal(seq.start, seq.first | (hist.gap.ravel()[seq.order] > 2.0))
    assert np.array_equal(seq.obs[:, 1], own_result(g).ravel()[seq.order])
    assert set(np.unique(seq.obs[:, [0, 2]])) <= {-1, 0, 1, 2}


def test_placebo_uses_only_earlier_games_of_the_same_player():
    first = np.array([True, False, False, False, True, False, False])
    obs = np.repeat(np.arange(7)[:, None], 3, axis=1)
    seq = Sequences(order=np.arange(7), obs=obs, start=first.copy(), first=first)
    for seed in range(20):
        picked = placebo_sequences(seq, seed).obs[:, 0]
        assert np.all(picked <= np.arange(7))
        assert np.all(picked >= np.array([0, 0, 0, 0, 4, 4, 4]))


def test_kalman_filter_and_rts_smoother_match_the_exact_gaussian_posterior():
    p = SSMParams(a=0.9, b=0.5, c=2.0, q=0.3, r=0.5, mu0=1.0, var0=2.0)
    y = np.array([1.0, np.nan, 3.0, 2.5, np.nan, 4.0])
    chains = build_chains(np.zeros(len(y), dtype=np.int64))
    m_pre, v_pre, m_post, v_post, ll = kalman_filter(chains.prev, y, p.a, p.b, p.c, p.q, p.r, p.mu0, p.var0)
    m_s, v_s, lag = rts_smoother(chains.next, m_pre, v_pre, m_post, v_post, p.a)
    mean, cov, ll_exact = gaussian_chain_posterior(y, p)
    assert np.allclose(m_s, mean)
    assert np.allclose(v_s, np.diag(cov))
    assert np.allclose(lag[:-1], np.diag(cov, 1))
    assert ll == pytest.approx(ll_exact)


def test_ssm_em_increases_the_likelihood_and_recovers_the_parameters():
    rng = np.random.default_rng(5)
    true = SSMParams(a=0.95, b=0.0, c=1.5, q=0.2, r=0.3, mu0=0.5, var0=1.0)
    n_chains, length = 400, 40
    x = np.empty((n_chains, length))
    x[:, 0] = rng.normal(true.mu0, np.sqrt(true.var0), n_chains)
    for k in range(1, length):
        x[:, k] = true.a * x[:, k - 1] + rng.normal(0, np.sqrt(true.q), n_chains)
    y = (true.c * x + rng.normal(0, np.sqrt(true.r), x.shape)).ravel()
    chains = build_chains(np.repeat(np.arange(n_chains), length))
    p, trace = fit_ssm(y, chains, SSMParams(a=0.5, c=1.5, q=1.0, r=1.0, mu0=0.0, var0=0.5), fixed=("b", "c"))
    assert np.all(np.diff(trace) > -1e-6)
    assert p.a == pytest.approx(true.a, abs=0.02)
    assert p.q == pytest.approx(true.q, rel=0.15)
    assert p.r == pytest.approx(true.r, rel=0.15)


def test_trueskill_filter_carries_each_skill_to_the_next_game():
    player = np.tile(np.arange(10), (2, 1))
    g = Games(time=np.array([0.0, 1.0]), y=np.array([1, 0], dtype=np.int8), player=player, champ=player.copy(),
              lp=np.full((2, 10), np.nan), n_players=10, n_champs=10)
    p = SkillParams(a=0.9, q=0.01, var0=0.2)
    res = run_skill(g, p)
    assert res.pred[0] == pytest.approx(0.5)
    assert np.all(res.m_post[0, :5] > 0) and np.all(res.m_post[0, 5:] < 0)
    assert np.allclose(res.m_pre[1], p.a * res.m_post[0])
    assert np.allclose(res.v_pre[1], p.a ** 2 * res.v_post[0] + p.q)


def test_trueskill_tracks_the_simulated_skills():
    g, truth = simulate(SimConfig(n_players=300, n_games=6000, seed=6))
    res = run_skill(g, SkillParams(a=1.0, q=4e-4, var0=0.12))
    late = slice(3000, None)
    assert np.corrcoef(res.m_pre[late].ravel(), truth.skill[late].ravel())[0, 1] > 0.5


def test_mastery_ssm_learns_the_points_per_game():
    g, truth = simulate(SimConfig(n_players=300, n_games=6000, snapshot_days=(1.5, 3.0), seed=3))
    p, info = learn_mastery(g)
    assert info["used"]
    assert p.c == pytest.approx(truth.config.points_per_game, rel=0.05)


def test_match_model_features_are_team_differences_or_team_sums():
    n = 4
    rng = np.random.default_rng(7)
    nodes = {"D": rng.normal(size=n), "S": rng.normal(size=(n, 10)), "Z": rng.random((n, 10)),
             "M": rng.random((n, 10)), "M games": rng.integers(0, 200, (n, 10)).astype(float)}
    X = MatchModel(y_function="logistic").features(nodes)
    assert np.allclose(X[:, 1], nodes["S"][:, :5].sum(axis=1) - nodes["S"][:, 5:].sum(axis=1))
    X = MatchModel(y_function="random forest").features(nodes)
    assert np.allclose(X[:, 1:3], np.c_[nodes["S"][:, :5].sum(axis=1), nodes["S"][:, 5:].sum(axis=1)])
    X = MatchModel(p_function="mastery bins").features(nodes)
    assert X.shape == (n, 1 + 2 + 4)


def random_nodes(rng, n):
    games = rng.integers(0, 300, (n, 10)).astype(float)
    return {"D": rng.normal(size=n), "S": rng.normal(size=(n, 10)), "Z": rng.random((n, 10)),
            "M": np.log1p(games), "M games": games}


def test_player_function_gives_the_logit_of_the_match_network():
    rng = np.random.default_rng(8)
    nodes = random_nodes(rng, 3000)
    y = (rng.random(3000) < 0.5).astype(float)
    m = MatchModel(p_function="mastery bins").fit(nodes, y, np.ones(3000, dtype=bool))
    w = m.weights()
    logit = w["D"] * nodes["D"] + team_diff(m.player_function(nodes)) + w["blue side"]
    assert np.allclose(expit(logit), m.predict(nodes))


def test_mastery_curves_start_even_and_grow_with_the_number_of_players():
    rng = np.random.default_rng(9)
    nodes = random_nodes(rng, 20000)
    y = (rng.random(20000) < expit(0.3 * team_diff(nodes["M"]))).astype(float)
    model = MatchModel(p_function="linear").fit(nodes, y, np.ones(20000, dtype=bool))
    base = mirrored_matches(nodes, np.ones(20000, dtype=bool), 50, rng)
    subsets = [np.argsort(rng.random((50, 5)), axis=1)[:, :k] for k in range(1, 6)]
    curves = win_curves(model, base, 10.0, subsets, np.array([0.0, 10.0, 200.0]))
    assert np.allclose(curves[:, 1], expit(model.weights()["blue side"]))
    assert np.all(np.diff(curves[:, 2]) > 0) and np.all(np.diff(curves[:, 0]) < 0)
    red = win_curves(model, base, 10.0, subsets, np.array([0.0, 10.0, 200.0]), side="red")
    assert np.allclose(red[:, 1], expit(-model.weights()["blue side"]))
    assert np.all(np.diff(red[:, 2]) > 0)


def test_bootstrap_accuracy_is_paired_with_the_draft():
    rng = np.random.default_rng(10)
    y = (rng.random(500) < 0.5).astype(float)
    p = rng.random(500)
    rows = bootstrap_accuracy(y, [p, p, 1 - p], n_boot=200)
    assert rows[0]["accuracy"] == np.mean((p > 0.5) == (y > 0.5))
    assert rows[1]["gain_vs_draft"] == rows[1]["gain_low"] == rows[1]["gain_high"] == 0.0
    assert rows[2]["gain_low"] <= rows[2]["gain_vs_draft"] <= rows[2]["gain_high"]


def test_confidence_table_covers_every_game_and_merges_the_rare_tail():
    rng = np.random.default_rng(11)
    p = rng.uniform(0.25, 0.75, 5000)
    y = (rng.random(5000) < p).astype(float)
    rows = confidence_table(y, p, min_games=150)
    assert sum(r["games"] for r in rows) == 5000
    assert rows[-1]["to"] is None and all(r["games"] >= 150 for r in rows[:-1])
    assert all(r["low"] <= r["favourite_won"] <= r["high"] for r in rows)
