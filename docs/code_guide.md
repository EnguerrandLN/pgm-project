# How the code works

One file per step of the plan. Read them in this order:

| Step | File | What it does |
|---|---|---|
| 0 | `pgm_model/data.py` | loads the games, computes what is known before each game |
| 1 | `pgm_model/logistic.py` | M0 draft model and M1a static skill (logistic regressions) |
| 2 | `pgm_model/static_bn.py` | version 1: static Bayesian network, with pgmpy |
| 3-6 | `pgm_model/filtering.py` | version 2: the dynamic model, filtered game by game |
| 5-6 | `pgm_model/tilt.py` | learning and decoding the hidden form, Gibbs check |
| 7 | `pgm_model/evaluate.py` | metrics, tables and figures |
| | `pgm_model/simulate.py` | a simulated league with known true values |
| | `pgm_model/pipeline.py` | runs all the steps in order (start here for the big picture) |

`pipeline.py` is the best entry point: `run_pipeline` reads like the plan, one block per model.

## Step 0: data (`data.py`)

`load_games` reads the SQLite database and returns a `Games` object: numpy arrays with one row
per game, sorted by time, and 10 columns per game.

| Field | Shape | Content |
|---|---|---|
| `time` | (n,) | start of the game, in hours |
| `y` | (n,) | 1 if blue wins |
| `player`, `champ` | (n, 10) | player and champion numbers; slots 0-4 blue, 5-9 red, in the order TOP, JUNGLE, MIDDLE, BOTTOM, UTILITY |
| `lp` | (n, 10) | LP in the ladder snapshot of the day before (NaN if none) |
| `lp_new` | (n, 10) | True the first time a player's snapshot is used |
| `complete` | (n, 10) | True if the player's history is complete at that time |

`compute_history` then gives, for every slot, what is known before the game, from earlier games
only: previous result (`prev_res`, -1 for a first game), time since the previous game (`gap`),
losses in a row (`streak`), games played (`n_games`), wins, and games already played on this
champion (`n_champ`). `SIGN` is +1 for blue slots and -1 for red slots, so
`team_diff(x) = sum of blue x - sum of red x`.

Lifetime experience on a champion (`calibrate_points_per_game`, `lifetime_experience`): the
mastery snapshots give the points of each player on each champion at a few dates. For a game at
time t, take the last snapshot before t; the experience is the points at that snapshot divided by
the points one ranked game brings (rounded), plus the games on the champion between the snapshot
and t. Nothing after t is used. The points per game are estimated on players with two snapshots
and a complete history between them: points gained / games played on the champion.

## Step 1: draft and static skill (`logistic.py`)

Both are logistic regressions estimated by MAP (a Gaussian prior on each weight is an L2 penalty):

$$P(\text{blue wins}) = \sigma\Big(b + \sum_{\text{slots}} \text{side} \cdot \theta_{\text{champion}, \text{role}} + \sum_{\text{lanes}} \text{matchup}_{\text{lane}, c_1, c_2}\Big)$$

`DraftModel` builds the sparse design matrix (one column per champion at a role, one per lane
matchup seen in the data) and picks the penalty on the most recent 20% of the fitting games.
`StaticSkill` (M1a) adds one fixed skill per player on top of the draft (Bradley-Terry).
`fit_logistic` is reused for the mastery and tilt rule weights.

`cross_fitted_draft`: the draft model has about a thousand weights, so on the games it was
fitted on its predictions are too confident (on the real data, log-loss 0.666 on its own
training games against 0.693 on new games). Every later model is fitted on top of the draft
logit, and would learn from that overconfident term. So the fitting games are split into 5
blocks in time order and each block gets the logit of a draft model fitted without it; the test
games get the model fitted on all the fitting games.

## Step 2: static Bayesian network (`static_bn.py`)

All variables are observed and discretized: draft score (5 bins), skill (rank / LP, or past win
rate when LP is missing, 5 bins), mastery (3 bins), number of players on 3+ losses (blue fewer,
equal, blue more), number of players who won their last game, and the result. Everything is a
blue minus red difference, so the tables stay small.

The pgmpy calls:

- `learn_structure`: `HillClimbSearch` with the `BDeu` or `BIC` score; edges leaving `Win` are
  forbidden (the result cannot cause the draft).
- `fit_network`: `DiscreteBayesianEstimator`, Dirichlet (BDeu) prior, posterior mean of each table.
- `p_blue_wins`, `predict`: `VariableElimination` queries, P(Win | evidence).

The naive structure has every variable pointing to `Win`; the learned structure is compared with
it by score and by test log-loss.

## Steps 3 to 6: the dynamic model (`filtering.py`)

The model, for player i in their k-th game:

- skill: $S_{i,k} = S_{i,k-1} + \varepsilon$, with variance `tau2_game` per game and `tau2_hour`
  per hour of break; a new player starts at $N(0, \text{var0})$;
- rank: $L = \alpha + \beta S + \text{noise}$ (only when a new ladder snapshot exists);
- form: $Z_{i,k} \in \{0, 1\}$ (normal, tilted), with
  $P(Z_{i,k} = 1 \mid Z_{i,k-1} = z, R_{i,k-1} = r) = a[r, z]$ where r is the previous result
  (0 loss, 1 win), and $P(Z = 1) = \pi_0$ after a break of more than 2 hours or for a first game;
- result: $P(Y = 1) = \sigma\big(D + M + \sum_{\text{blue}} (S_i - \delta Z_i) - \sum_{\text{red}} (S_i - \delta Z_i)\big)$
  where D is the draft logit and M the mastery term (the `offset`).

The ten players of a game are linked through the result, so exact inference is out of reach.
`_joint_filter` keeps one Gaussian belief on the skill and one probability of being tilted per
player (a structured mean-field approximation), and processes the games in time order. For each
game:

1. **Predict each player** (first loop): add the drift to the skill variance (never above `var0`),
   use the ladder snapshot if there is a new one (linear Kalman update), and get
   `p_tilted` = P(tilted now) from the previous posterior and the transition `a` (forward step of
   the HMM).
2. **Team strength**: `team_logit` = offset + blue skills - red skills, `total_var` = sum of the
   ten skill variances.
3. **Tilt balance**: `_tilt_balance` gives the distribution of
   K = (tilted blue players) - (tilted red players), from -5 to 5, by adding the players one at a
   time (convolution of ten Bernoulli variables).
4. **Win probability**: `_p_blue_wins` averages $\sigma((\text{team\_logit} - \delta K) \cdot \text{scale})$
   over K, with $\text{scale} = 1/\sqrt{1 + \pi \cdot \text{total\_var} / 8}$ (probit approximation:
   the uncertainty on the skills pulls the prediction toward 50%). This is `pred`.
5. **Update the form** (second loop): for each player, the probability of the observed result if
   the player is normal (`lik0`) or tilted (`lik1`), the nine other players' tilt being averaged out, then
   Bayes' rule gives `pi_post`.
6. **Update the skills** (third loop): extended Kalman filter step for a logistic observation,
   $\mu \mathrel{+}= \text{side} \cdot \text{var} \cdot (y - p) / (1 + p(1-p)\,\text{total\_var})$ and
   $\text{var} \mathrel{-}= p(1-p)\,\text{var}^2 / (1 + p(1-p)\,\text{total\_var})$.
   A surprising win raises the skills of the winners and lowers those of the losers, more for
   players whose skill is still uncertain.

`run_filter` returns, for every slot: `pred` (P(blue wins), per game), `mu_pre` and `var_pre`
(skill before the game), `pi_pre` (P(tilted) before the game), `lik0` and `lik1`, `pi_post`
(P(tilted) after seeing the result). With `delta = 0` the form is switched off and the filter is
the dynamic skill model M1b.

`tune_skill_filter` picks `var0`, `tau2_game`, `tau2_hour` by grid search on the training
log-loss. `fit_lp_measurement` estimates $\alpha, \beta$ and the LP noise by regressing the
snapshots on the filtered skills (a factor analysis with one factor), then tunes the noise.

## Steps 5 and 6: learning and decoding the form (`tilt.py`)

- `fit_tilt`: maximum likelihood of $\delta$, $a$ and $\pi_0$: Nelder-Mead on the log-loss of
  the filter's one-step-ahead predictions on the training games.
- `profile_delta`: the same with $\delta$ fixed on a grid; shows how well $\delta$ is identified.
- `build_chains`: regroups the slots player by player (one HMM chain per player).
- `forward_backward`: P(tilted at game k | all the games of the player), with `lik0` and `lik1`
  as emission probabilities; also returns the expected transition counts.
- `baum_welch`: EM on the transitions: E step = `forward_backward`, M step = expected counts
  ratio with a Beta(1, 1) prior.
- `viterbi`: most likely sequence of states of one player.
- `decode_tilt`, `tilt_example`: episodes over all players, and one player for the figure.
- `shuffled_prev_res`: placebo, each player's previous results shuffled among their games.
- `gibbs_tilt`: Gibbs sampling of the tilt of every player of a set of games at once, with the
  exact coupling through the results (skills fixed at their filtered means); compared with the
  mean-field values to check the approximation.

## Step 7: evaluation (`evaluate.py`)

`metrics` (log-loss, accuracy, Brier score, AUC), `paired_bootstrap` (gain in log-loss between
two models on the same test games, with a 95% interval), `calibration`, then the tables
(`describe_games`, `tilt_table`, `bic_table`), `write_outputs` (`results.md`, `results.json`)
and the figures.

## Simulation (`simulate.py`)

Generates games from the model itself, with known true values: players with a drifting skill and
a two-state form, favourite champions, mastery effects, matchmaking on a noisy rating, daily
ladder snapshots. Running the whole pipeline on it checks that each estimate comes back to the
truth before trusting it on real data.

## Why the code looks like this

- The functions with `@njit` are compiled by numba: a run goes through hundreds of thousands of
  games hundreds of times (fitting the tilt calls the filter for each trial value), which would
  take hours in plain Python. Compiled functions only take numpy arrays, hence the index loops.
- The filter handles skill and form together because a loss must be split between "weaker than
  thought" and "tilted" (explaining away); filtering them separately would count it twice.
