import dataclasses
import itertools
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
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
    mastery_design,
    mastery_labels,
    own_result,
)
from pgm_model.filtering import FilterParams, run_filter
from pgm_model.logistic import cross_fitted_draft, fit_logistic
from pgm_model.simulate import SimConfig, simulate
from pgm_model.static_bn import CAUSES, fit_network, learn_structure, p_blue_wins, predict
from pgm_model.tilt import _gibbs, forward_backward, viterbi

A = np.array([[0.1, 0.6], [0.05, 0.3]])
PI0 = 0.2


def enumerate_chain(lik0, lik1, r, reset, a, pi0):
    n = len(lik0)
    total, marg, trans = 0.0, np.zeros(n), np.zeros((2, 2, 2))
    best, best_p = None, -1.0
    for zs in itertools.product((0, 1), repeat=n):
        p = 1.0
        for k in range(n):
            q = pi0 if reset[k] else a[r[k], zs[k - 1]]
            p *= (q if zs[k] else 1.0 - q) * (lik1[k] if zs[k] else lik0[k])
        total += p
        marg += p * np.array(zs)
        for k in range(1, n):
            if not reset[k]:
                trans[r[k], zs[k - 1], zs[k]] += p
        if p > best_p:
            best, best_p = np.array(zs), p
    return marg / total, trans / total, np.log(total), best


def random_chain(rng, n, resets=()):
    lik0 = rng.uniform(0.2, 0.8, n)
    lik1 = rng.uniform(0.2, 0.8, n)
    r = rng.integers(0, 2, n).astype(np.int64)
    reset = np.zeros(n, dtype=bool)
    reset[[0, *resets]] = True
    return lik0, lik1, r, reset


def test_logistic_map_recovers_weights():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20000, 3))
    off = rng.normal(size=20000)
    w, b = np.array([0.8, -0.5, 0.3]), 0.2
    y = (rng.random(20000) < expit(X @ w + b + off)).astype(float)
    w_hat, b_hat = fit_logistic(X, y, off, l2=1e-3)
    assert np.allclose(w_hat, w, atol=0.06)
    assert abs(b_hat - b) < 0.06


def test_forward_backward_matches_enumeration():
    rng = np.random.default_rng(1)
    chains = [random_chain(rng, 6, resets=(3,)), random_chain(rng, 4)]
    lik0, lik1, r, reset = (np.concatenate(x) for x in zip(*chains))
    bounds = np.array([0, 6, 10])
    gamma, trans, start, loglik = forward_backward(lik0, lik1, r, reset, bounds, A, PI0)
    exp_trans, exp_loglik = np.zeros((2, 2, 2)), 0.0
    for (l0, l1, rr, rs), b, e in zip(chains, bounds[:-1], bounds[1:]):
        marg, tr, ll, _ = enumerate_chain(l0, l1, rr, rs, A, PI0)
        assert np.allclose(gamma[b:e], marg)
        exp_trans += tr
        exp_loglik += ll
    assert np.allclose(trans, exp_trans)
    assert np.isclose(loglik, exp_loglik)
    assert np.isclose(start.sum(), reset.sum())


def test_viterbi_matches_enumeration():
    rng = np.random.default_rng(2)
    for _ in range(5):
        lik0, lik1, r, reset = random_chain(rng, 8, resets=(5,))
        *_, best = enumerate_chain(lik0, lik1, r, reset, A, PI0)
        assert np.array_equal(viterbi(lik0, lik1, r, reset, A, PI0), best)


def test_gibbs_matches_forward_backward_on_one_free_chain():
    rng = np.random.default_rng(3)
    n_games, delta = 6, 1.2
    y = rng.integers(0, 2, n_games).astype(np.int64)
    base = rng.normal(0.0, 0.5, n_games)
    scale = rng.uniform(0.7, 1.0, n_games)
    n_slots = n_games * 10
    f = np.arange(n_games) * 10
    free = np.zeros(n_slots, dtype=bool)
    free[f] = True
    prev_f = np.full(n_slots, -1, np.int64)
    next_f = np.full(n_slots, -1, np.int64)
    prev_f[f[1:]] = f[:-1]
    next_f[f[:-1]] = f[1:]
    r = np.zeros(n_slots, np.int64)
    r[f] = rng.integers(0, 2, n_games)
    reset = np.zeros(n_slots, dtype=bool)
    reset[f[[0, 3]]] = True
    z = np.zeros(n_slots, np.int64)

    post = _gibbs(y, base, scale, np.arange(n_games, dtype=np.int64), delta, A, PI0,
                  r, reset, prev_f, next_f, free, z, 40000, 2000, 0)

    q = np.stack([expit((base - delta * v) * scale) for v in (0, 1)])
    lik = np.where(y == 1, q, 1.0 - q)
    gamma, *_ = forward_backward(lik[0], lik[1], r[f], reset[f], np.array([0, n_games]), A, PI0)
    assert np.allclose(post[f], gamma, atol=0.02)


def random_network_data(n=20000, seed=4):
    rng = np.random.default_rng(seed)
    states = {"Draft": [0, 1], "Skill": [0, 1], "Mastery": [0, 1], "TiltRule": [0, 1, 2], "RecentForm": [0, 1, 2],
              "Win": [0, 1]}
    data = pd.DataFrame({k: rng.integers(0, len(v), n) for k, v in states.items()})
    data["Win"] = (rng.random(n) < np.where(data["Draft"] == 1, 0.7, 0.4)).astype(int)
    return data, states


def test_static_network_predicts_the_dirichlet_posterior_mean():
    data, states = random_network_data()
    model = fit_network([(c, "Win") for c in CAUSES], data, states)
    row = {"Draft": 1, "Skill": 0, "Mastery": 1, "TiltRule": 2, "RecentForm": 0}
    same = np.all([data[k] == v for k, v in row.items()], axis=0)
    configs = np.prod([len(states[c]) for c in CAUSES])
    expected = (data["Win"][same].sum() + 1 / (2 * configs)) / (same.sum() + 1 / configs)
    assert p_blue_wins(model, row) == pytest.approx(expected)
    pred = predict(model, data)
    assert pred[np.flatnonzero(same)[0]] == pytest.approx(expected)


def test_structure_search_finds_the_true_parent_of_win():
    data, states = random_network_data()
    assert learn_structure(data, states, "bdeu") == [("Draft", "Win")]
    assert learn_structure(data, states, "bic") == [("Draft", "Win")]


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


def test_mastery_bins_above_the_reference_are_merged():
    g, _ = simulate(SimConfig(n_players=200, n_games=600, seed=2))
    hist = compute_history(g)
    X = mastery_design(hist, ref=1)
    assert X.shape == (600, 1)
    assert mastery_labels(1) == (["0 games"], "1+ games")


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


def test_lp_snapshot_is_a_linear_gaussian_measurement_of_skill():
    player = np.arange(20).reshape(2, 10)
    lp = np.full((2, 10), np.nan)
    lp[0, 0] = 1.0
    g = Games(time=np.array([0.0, 1.0]), y=np.array([1, 0], dtype=np.int8), player=player,
              champ=player.copy(), lp=lp, n_players=20, n_champs=20, lp_new=np.isfinite(lp))
    res = run_filter(g, compute_history(g), np.zeros(2), FilterParams(var0=0.2, tau2_game=0.0, lp=(0.0, 1.0, 0.2)))
    assert res.mu_pre[0, 0] == pytest.approx(0.5)
    assert res.var_pre[0, 0] == pytest.approx(0.1)
    assert res.mu_pre[0, 1] == 0.0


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
