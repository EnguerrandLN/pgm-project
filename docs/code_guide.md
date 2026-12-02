# Code guide

Every program of the repository, what it does and which part of the graph it implements. The
graph is [final_graph.png](final_graph.png) (source: [final_graph.drawio](final_graph.drawio)).

## Map

| File | Part of the graph | Role |
|---|---|---|
| `config.py` | | paths, Riot API routing, collection settings |
| `crawl.py` | | entry point 1: collects the games into `data/pgm.db` |
| `pgm_data/client.py` | | Riot API client: rate limits, retries, API key |
| `pgm_data/crawler.py` | | follows the Master+ population and downloads every game |
| `pgm_data/db.py` | | SQLite schema and queries |
| `pgm_data/mastery.py` | observation A(i,c,n) | champion mastery snapshots |
| `run_model.py` | | entry point 2: learns the graph, runs the experiments, writes the results |
| `pgm_model/pipeline.py` | whole graph | learning then inference, one block per box (start reading here) |
| `pgm_model/data.py` | observed nodes | loads the games, computes what is known before each game |
| `pgm_model/logistic.py` | D(n) | draft score |
| `pgm_model/kalman.py` | TrueSkill, Mastery SSM | Kalman filter, RTS smoother and EM for a 1-D state space model |
| `pgm_model/skill_ssm.py` | TrueSkill box: S(i,n), S_B(n), S_R(n) | skill chain |
| `pgm_model/form_hmm.py` | Form HMM box: Z(i,n), Delta(i,n), G, Y, D | form chain |
| `pgm_model/mastery_ssm.py` | Mastery SSM box: M(i,c,n), A(i,c,n) | mastery chain |
| `pgm_model/match_bn.py` | Match BN box: P(i,n), T_B(n), Y(n) | combines the nodes into the match prediction |
| `pgm_model/experiments.py` | Match BN | experiments 1, 2 and 3 of the report |
| `pgm_model/form_checks.py` | Form HMM | role of Delta, shared or per-player parameters |
| `pgm_model/evaluate.py` | | metrics, bootstrap intervals, `results.md`, figures |
| `pgm_model/simulate.py` | whole graph | a simulated league with known true values |
| `pgm_model/app_export.py` | Draft, Match BN | writes the data of the demo |
| `app/index.html` | Draft, Match BN | the demo: prediction of a game, what-if changes |
| `tests/test_crawler.py` | | tests of the data collection |
| `tests/test_model.py` | | tests of the inference and learning algorithms |

## How a run goes

`python run_model.py` calls `pipeline.run_pipeline`, which follows the learning and inference
plan of the graph:

1. `data.load_games` reads the database; `data.time_split` sorts the games by time and cuts them
   into warm-up (30%), training (50%) and test (20%).
2. D: `logistic.cross_fitted_draft`.
3. S: `skill_ssm.learn_skill` (EM), then `skill_ssm.run_skill` (filter): skill before each game.
4. Z: `form_hmm.learn_form` (Baum-Welch), then `form_hmm.infer_form`: P(tilted) before each game.
5. M: `mastery_ssm.learn_mastery` (EM), then `mastery_ssm.infer_mastery` (filter): lifetime games
   on the champion before each game.
6. Match BN: `match_bn.MatchModel` fitted on the training games for several sets of parents and
   several functions; `match_bn.select_match_model` picks the functions on a validation set.
7. `experiments.run_experiments` and the `form_checks` functions.
8. `evaluate.write_outputs`: `results.md`, `results.json` and the figures.

The chains (steps 3 to 5) are learned on the warm-up and training games, the match network on the
training games, and everything is evaluated on the test games. Inference before game n only uses
what is known before game n: the filters (Kalman, forward), never the smoothers, which are only
used inside EM.

## Data collection

### `config.py`

Paths (`data/pgm.db`, `results/`, `.env`), the EUW and Europe API hosts, the ranked solo queue,
the first day of the histories (`POPULATION_SINCE`), how often a player is synced again (12 h) and
how often the mastery is taken again (7 days).

### `crawl.py`

```sh
python crawl.py                            # from POPULATION_SINCE
python crawl.py --since 2026-09-10         # first day of the histories
python crawl.py --max-matches 1000         # stop at 1000 matches in the database
python crawl.py --mastery-snapshot         # champion mastery of every tracked player, then stop
python crawl.py --import-mastery other.db  # copy mastery snapshots from another database
```

Reads the API key from `.env`, starts the crawler and writes the log to `crawler.log`.

### `pgm_data/client.py`

`RiotApiClient`: one method per endpoint used (match ids of a player, a match, the Master,
Grandmaster and Challenger ladders, the champion mastery of a player). `RateLimiter` spaces the
requests according to the limits that Riot sends back in the headers; after a 429 the client
waits the time Riot asks for. Network errors and 5xx answers are retried with an exponential
backoff. A 401 or 403 raises `ApiKeyError` (expired key); `key_is_valid` tests a key on a cheap
endpoint.

### `pgm_data/crawler.py`

`PopulationCrawler` follows a closed population: every Master, Grandmaster and Challenger player
of EUW. Once a day it takes a snapshot of the ladder and enrolls the new players; a player who
drops to Diamond stays tracked. For each player it downloads every ranked solo game since
`POPULATION_SINCE`, oldest first, then syncs the player again every 12 hours. `synced_until` only
moves once the whole history is stored, so a player's sequence has no gap. When the key expires,
`wait_for_new_key` pauses the crawler until a new key is pasted in `.env` (checked every minute),
or until the same key is accepted again (checked every 5 minutes).

### `pgm_data/db.py`

The SQLite schema (WAL mode, so the database can be read while the crawler writes) and the
queries of the crawler.

| Table | Content |
|---|---|
| `population_players` | tracked players; all their games started before `synced_until` are stored |
| `ladder_snapshots` | daily ladder snapshot: tier, LP, season wins and losses |
| `matches` | one row per game: start, end, duration, patch, winner, remake, surrender |
| `participants` | one row per player and game: champion, role, result, end-of-game statistics |
| `bans` | 10 rows per game |
| `raw_matches` | full Match-V5 answer, `json.loads(zlib.decompress(json_zlib))` |
| `mastery_snapshots` | one row per player and snapshot: time, source (`api` or `import`), full answer |
| `champion_mastery` | one row per player, snapshot and champion: mastery points, level, last game |

Pitfalls: exclude remakes (`ended_early = 1`); a player's sequence is complete only for games
with `game_start < synced_until * 1000`; end-of-game statistics are never known before the game,
so they are never inputs of the prediction (only emissions of the form HMM); the API does not say
which players queue together.

### `pgm_data/mastery.py`

The API only gives the current mastery points of a player on each champion, so they cannot be
fetched for the past. `snapshot_mastery` stores them for every tracked player whose last snapshot
is older than 7 days; `import_mastery` copies snapshots from another database. These snapshots
are the observation A(i,c,n) of the mastery SSM.

## Models

### `pgm_model/data.py` (observed nodes)

`load_games` returns a `Games` object: numpy arrays with one row per game, sorted by time, and 10
columns per game (slots 0-4 blue, 5-9 red, in the order TOP, JUNGLE, MIDDLE, BOTTOM, UTILITY):
`time` (hours), `y` (1 if blue wins), `player`, `champ`, `lp`, `gold`, `deaths`, `minutes`,
`complete` (the player's history is complete at that game) and the mastery snapshots.
`compute_history` gives for every slot what is known before the game, from earlier games only:
previous result, time since the previous game (Delta), losses in a row, games played, games
already played on this champion.

### `pgm_model/logistic.py` (D)

$$D(n) = b + \sum_{\text{slots}} \text{side} \cdot \theta_{\text{champion}, \text{role}} + \sum_{\text{lanes}} \text{matchup}_{\text{lane}, c_1, c_2}$$

estimated by MAP (a Gaussian prior on each weight is an L2 penalty, `fit_logistic`). The model has
about a thousand weights, so on its own training games its predictions are too confident.
`cross_fitted_draft` splits the training games into 5 blocks in time order and gives each block
the score of a model fitted without it; the test games get the model fitted on all the training
games.

### `pgm_model/kalman.py` (shared by the TrueSkill and mastery chains)

$$x_n = A x_{n-1} + b + w_n, \quad w_n \sim N(0, Q); \qquad y_n = C x_n + v_n, \quad v_n \sim N(0, R); \qquad x_1 \sim N(\mu_0, \Sigma_0)$$

- `kalman_filter` (the forward pass of the E step, and the inference):
  time update $\hat x_{n|n-1} = A \hat x_{n-1|n-1} + b$, $P_{n|n-1} = A^2 P_{n-1|n-1} + Q$;
  measurement update $K = P_{n|n-1} C / (C^2 P_{n|n-1} + R)$,
  $\hat x_{n|n} = \hat x_{n|n-1} + K (y_n - C \hat x_{n|n-1})$, $P_{n|n} = (1 - K C) P_{n|n-1}$.
  A missing $y_n$ skips the measurement update.
- `rts_smoother` (the backward pass of the E step): $J_n = P_{n|n} A / P_{n+1|n}$,
  $\hat x_{n|T} = \hat x_{n|n} + J_n (\hat x_{n+1|T} - \hat x_{n+1|n})$,
  $P_{n|T} = P_{n|n} + J_n^2 (P_{n+1|T} - P_{n+1|n})$, $P_{n+1,n|T} = J_n P_{n+1|T}$, which give
  $\langle x_n \rangle$, $\langle x_n^2 \rangle$ and $\langle x_{n+1} x_n \rangle$.
- `m_step_dynamics`, `m_step_emission` (M step, summed over all the chains since they share the
  parameters): $A = \sum \langle x_{n+1} x_n \rangle / \sum \langle x_n^2 \rangle$,
  $Q = \text{mean}(\langle x_{n+1}^2 \rangle - 2A \langle x_{n+1} x_n \rangle + A^2 \langle x_n^2 \rangle)$,
  $C = \sum y_n \langle x_n \rangle / \sum \langle x_n^2 \rangle$,
  $R = \text{mean}(y_n^2 - 2 C y_n \langle x_n \rangle + C^2 \langle x_n^2 \rangle)$,
  $\mu_0$, $\Sigma_0$ from the first state of each chain.
- `fit_ssm`: E step then M step until the log-likelihood stops increasing; `fixed` keeps some
  parameters at their starting value.
- `build_chains`: for each slot, the previous and next slot of the same chain (same player, or
  same player and champion), so all the chains are filtered in one pass over the games.

### `pgm_model/skill_ssm.py` (TrueSkill box)

$$S(i,n) = A_s S(i,n-1) + w, \quad w \sim N(0, Q_s); \qquad P(Y_n = 1) = \sigma(S_B(n) - S_R(n)), \quad S_B(n) = \sum_{i \in \text{blue}} S(i,n)$$

The observation is a logistic function of the ten skills, so the Kalman filter is linearized
around the current estimate (extended Kalman filter, `_trueskill_filter`). For each game:

1. time update of the ten players ($\mu_0 = 0$ and variance $\Sigma_0$ for a first game);
2. team difference $d = \sum_{\text{blue}} \hat S - \sum_{\text{red}} \hat S$ and total variance
   $V = \sum P$;
3. prediction $p = \sigma(d / \sqrt{1 + \pi V / 8})$ (uncertain skills pull it toward 50%);
4. measurement update: $\hat S \mathrel{+}= \text{side} \cdot P (y - p) / (1 + p(1-p) V)$,
   $P \mathrel{-}= p(1-p) P^2 / (1 + p(1-p) V)$. A surprising win raises the winners and lowers
   the losers, more for players whose skill is still uncertain.

`learn_skill` runs EM (this filter, the RTS smoother on each player's chain, the M step for
$A_s$, $Q_s$, $\Sigma_0$) from 3 starting points. The E step is approximate, so the one-step-ahead
log-likelihood is monitored and the best iteration is kept. `run_skill` is the filter alone; its
`m_pre` is the skill before the game, the node S(i,n) used by the match network.

### `pgm_model/form_hmm.py` (Form HMM box)

Two states (0 normal, 1 tilted), one chain per player, in sessions: a gap Delta over 2 hours
starts a new session, drawn from $\pi_z$; inside a session $P(Z_n = j \mid Z_{n-1} = i) = A_z[i, j]$.
Three emissions, independent given the state (the three arrows of the graph):
$P(G, Y, D \mid Z) = B_G[Z, G] \, B_Y[Z, Y] \, B_D[Z, D]$.

- `form_sequences`: gold/min and deaths/min are standardized within (role, result), minus the
  player's average over their previous games (shrunk toward 0 with 5 pseudo-games), then cut in
  terciles of the training games (low, middle, high), so the two states cannot separate supports
  from carries, wins from losses or good from bad players. The result is the player's own.
  `variant` chooses how Delta enters (see `form_checks.py`): with an input $u_n$, $A_z$ becomes
  one matrix per input value, $P(Z_n = j \mid Z_{n-1} = i, u_n) = A_z[u_n, i, j]$ (input-output
  HMM); for "Delta + previous result", $u_n$ is the result of the previous game.
- `forward_backward` (with scaling so long chains do not underflow):
  $\alpha_n(j) \propto \big(\sum_i \alpha_{n-1}(i) A_{ij}\big) b_j(o_n)$,
  $\beta_n(i) \propto \sum_j A_{ij} b_j(o_{n+1}) \beta_{n+1}(j)$,
  $\gamma_n(i) = \alpha_n(i)\beta_n(i)$, $\xi_n(i,j) \propto \alpha_n(i) A_{ij} b_j(o_{n+1}) \beta_{n+1}(j)$.
  It also returns `predicted` $= P(Z_n \mid o_1, \dots, o_{n-1})$, the forward prediction used
  before the game.
- `m_step`: $\pi_i$ = mean of $\gamma$ at the session starts, $A_{ij} = \sum \xi(i,j) / \sum_j \sum \xi(i,j)$
  (one matrix per input value), $B[i,k] = \sum_n \gamma_n(i) \delta(o_n = k) / \sum_n \gamma_n(i)$,
  with one pseudo-count; `toward` and `strength` add other parameters as pseudo-counts (a
  Dirichlet prior, used for per-player parameters).
- `baum_welch`, `learn_form`: EM from 5 random starting points, the best final log-likelihood is
  kept. The state with the lower gold and higher deaths is called tilted.
- `viterbi`: the most likely sequence of states (0/1 decoding).
- `infer_form`: P(tilted) before each game (forward), given all the games (forward-backward),
  and the Viterbi path. P(tilted) before the game is the node Z(i,n) used by the match network.
- `placebo_sequences`: each emission replaced by the one of a random earlier (or the same) game
  of the same player. It keeps what is known about the player and removes the order of the games:
  if the real order does not beat it, the form is not short-term.
- `predictive_loglik`: $\log P(o_n \mid o_1, \dots, o_{n-1})$ for each game.

### `pgm_model/mastery_ssm.py` (Mastery SSM box)

One chain per player-champion pair, one state per game on the champion plus one after the last
game: M(i,c,n) = lifetime games on the champion. Between two states the player plays one game, so
$A_m = 1$, $b_m = 1$, $Q_m = 0$. Observation A(i,c,n): the mastery points at a snapshot taken
before the game, $y = C_m M + v$, $v \sim N(0, R_m)$, so $C_m$ is the number of mastery points per
game. The experience before the first game in the data is $M_1 \sim N(0, \Sigma_0)$: with
$\mu_0 = 0$, before any snapshot the estimate is the number of games seen since the start of the
data, and the first snapshot corrects it. `learn_mastery` runs `fit_ssm` on the players with a
complete history (games missing between two snapshots would bias $C_m$), with the snapshots taken
before the test period only (`until`), from 3 starting points, with $C_m$ started from the points
gained over the games played between two snapshots.
`infer_mastery` is the Kalman filter. `computed_mastery` is the direct computation (points /
points per game + games since the snapshot), kept to measure what the SSM adds.

### `pgm_model/match_bn.py` (Match BN box)

$P(i,n) = f(S, Z, M)$, $T_B(n) = \sum_{i \in \text{blue}} P(i,n)$, $Y_n = g(T_B, T_R, D)$.
`MatchModel` takes the parents (any subset of D, S, Z, M) and a pair of functions:

- P linear and Y logistic: $P = w_S S + w_Z P(\text{tilted}) + w_M \log(1 + M)$ and
  $P(Y=1) = \sigma(w_D D + T_B - T_R + b)$, a logistic regression on the team differences;
- P with mastery bins: $w_M \log(1 + M)$ replaced by one weight per bin of lifetime games
  (0, 1-4, 5-19, 20-99, reference 100+);
- Y random forest: the team sums of each component (blue and red separately) and D go into a
  random forest (scikit-learn) instead of the logistic regression.

`player_function` returns P(i,n) of each slot (logistic Y). T as an average instead of a sum
gives the same predictions (it divides every weight by 5). `select_match_model` fits the four
pairs on the first 80% of the training games and keeps the best log-loss on the last 20%.

## Running, experiments and checks

### `run_model.py`

```sh
python run_model.py --simulate           # simulated league (results/simulated)
python run_model.py                      # data/pgm.db (results/real)
python run_model.py --since 2026-09-10 --until 2026-11-01
python run_model.py --db other.db --out results/other --n-boot 50 --restarts 3
```

`--n-boot`: refits of the match network for the error bars of experiments 2 and 3 (200);
`--restarts`: starting points of the form HMM (5); `--no-placebo` skips the placebo HMM;
`--app app/data.js` also writes the data of the demo.

### `pgm_model/pipeline.py`

`run_pipeline` (see "How a run goes"). It also fits the comparison models of the gains table:

| Model | Parents of the match network |
|---|---|
| D only | D |
| D + S | D, S |
| D + S + M | D, S, M |
| D + S + M + Z | D, S, M, Z |
| D + S + A | D, S, computed mastery instead of the mastery SSM |
| D + S + M + Z (placebo order) | Z from the HMM learned on the placebo sequences |
| Full model, P ..., Y ... | D, S, Z, M with each of the four pairs of functions |
| TrueSkill alone | the prediction of the skill chain, without the draft |

`selection_check` measures how much of each gain comes from the selection of the tracked players
(the Master+ ladder at the end of the period, who won more than the others): the gains of S, M and
Z again, with two indicators added to both networks (the player is tracked, their history is
complete at that game). These indicators are known only after the period, so they are never inputs
of the graph.

### `pgm_model/experiments.py`

The chains are learned once and their parameters are shared by all the players (as in TrueSkill
or an HMM learned on many sequences); what is specific to each player is the hidden state, which
the filters infer from that player's games. So the experiments only fit the match network again.

- Experiment 1 (research question 1), `experiment_accuracy`: the 8 networks draft, + skill,
  + form, + mastery, + skill + form, + skill + mastery, + form + mastery, + all three, each with
  the logistic and the random forest Y function. Removing a parent of P changes the network, so
  its weights are learned again (leave-one-covariate-out). `bootstrap_accuracy` resamples the test
  games once for all the networks: interval of each accuracy and paired interval of the gain over
  the draft. `permutation_importance` gives the other answer, without refitting: each part of the
  fitted full network is shuffled between the test matches.
- Experiment 2 (research question 2), `experiment_tilt`: `MatchModel.player_function` for player
  states drawn from the test games with Z = 0 then Z = 1; `flip_in_real_matches`: in each real
  test match, one random player goes from Z = 0 to Z = 1 (and from the 5th to the 95th percentile
  of P(tilted)), change of the win probability of their team. Both for the form HMM and the
  placebo HMM.
- Experiment 3 (research question 3), `experiment_mastery`: `mirrored_matches` copies the skill
  and form of each blue player to the red player of the same role and sets D = 0, so the teams
  only differ by their mastery; `win_curves` gives k = 1 to 5 blue players x games on their
  champion, the others the median number, and averages P(blue wins); the same with the red team
  varied checks the side.
- `refit`: the match network fitted on bootstrap samples of the training games, the error bars
  of experiments 2 and 3 (uncertainty of the learned weights).

### `pgm_model/form_checks.py`

- `compare_form_variants`: the form HMM without Delta (one chain per player), with Delta (new
  session after 2 hours), with Delta and the previous result in the transitions, and with Delta,
  the previous result and the gap (under or over 1 hour). Each one is compared on the next game
  of the test games, $\log \sum_z P(Z_n = z \mid o_{<n}) P(o_n \mid z)$ minus the same without
  hidden state (bootstrap over the players), and on the match prediction (D + S + M + Z against
  D + S + M).
- `per_player_form`: Baum-Welch on each player alone, without and with the shared parameters as
  a prior of increasing strength, compared with the shared parameters on the next game.

### `pgm_model/evaluate.py`

`metrics` (log-loss, accuracy, Brier score, AUC), `paired_bootstrap` (log-loss gain between two
models on the same test games, 95% interval), `calibration`, `confidence_table` (test games grouped
by the probability given to the favourite, 1 point wide, with how often the favourite won and a
Wilson interval), `report_lines` and `write_outputs` (`results.md`, `results.json`), and the
figures:

| Output | Produced by | Research question |
|---|---|---|
| `results.md`, `results.json` | `evaluate.write_outputs` | all |
| `gains.png` | `evaluate.plot_gains` | 1 |
| `calibration.png` | `evaluate.plot_calibration` | 1 |
| `confidence.png` | `evaluate.plot_confidence` | 1: how often the favourite wins at each predicted probability |
| `selection_check.png` | `evaluate.plot_selection` | 1, 3: gains with and without the selection indicators |
| `em_convergence.png` | `evaluate.plot_em` | learning of the chains |
| `tilt_by_streak.png` | `evaluate.plot_streak` | 2 |
| `tilt_example.png` | `evaluate.plot_tilt_example` | 2 |
| `mastery.png` | `evaluate.plot_mastery` | 3 |
| `experiment1_accuracy.png` | `experiments.plot_accuracy` | 1 |
| `experiment2_tilt.png` | `experiments.plot_tilt` | 2 |
| `experiment3_mastery.png` | `experiments.plot_mastery_curves` | 3 |
| `form_variants.png` | `form_checks.plot_form_checks` | 2 |

### `pgm_model/simulate.py`

`simulate` generates a league with the structure of the graph and known true values: a skill per
player with a random walk, a two-state form whose transitions depend on the previous result and
that lowers gold and raises deaths, favourite champions and mastery points, champion strengths,
and matchmaking on a noisy rating. `SimTruth` keeps the true skills, states and lifetime games,
so `run_model.py --simulate` checks that each box recovers them (section "Simulation: true
values" of `results.md`).

## Demo

### `pgm_model/app_export.py`

`run_model.py --app app/data.js` calls `app_data` at the end of the pipeline. It writes, as a
JavaScript file so the page also opens from the disk: the draft model ($\theta$ of each champion at
each role, the lane matchup weights, the bias), the weights of four match networks (draft, + skill,
+ mastery, full graph with the selected P function), the champion names and their popularity by
role, the distribution of the skill and of P(tilted) on the test games, and 800 random test games
with, for each player, the nodes before the game (S and its standard deviation, P(tilted), lifetime
games on the champion) and their recent history (previous result, losses in a row, time since the
previous game). It holds no player or match identifier. Each game also carries the probability
given by Python, which the page checks against its own computation.

### `app/index.html`

A single page without dependencies. It recomputes everything from the exported weights:
D(n) from the champions, the player function P(i,n) of each network, T_B - T_R and the logistic Y,
so any change of champion, games on the champion, skill or P(tilted) gives a new prediction at once.
Panels: the probability of each side and the real result; the probability given by each of the four
networks ("the graph, box by box"); the terms of the full network (draft, skill, mastery, form, side)
in win probability points; the largest draft terms. Filters select the games the model got right or
wrong, the confident predictions or the games with a first game on a champion.

## Tests

`python -m pytest` runs both files.

- `tests/test_crawler.py`: one ladder snapshot per day, full histories in chronological order,
  pagination, no gap when the API fails in the middle of a history, a player leaving the ladder
  stays tracked, the key pause and resume, mastery snapshots and their import.
- `tests/test_model.py`: forward-backward and Viterbi equal brute-force enumeration (with and
  without inputs); the forward prediction only uses earlier games; Baum-Welch never decreases the
  likelihood and recovers the transitions; the Kalman filter and RTS smoother equal the exact
  Gaussian posterior; SSM EM recovers its parameters; the TrueSkill filter tracks simulated skills;
  the mastery SSM learns the points per game; the cross-fitted draft never sees the results of its
  own block; the placebo only uses earlier games; the player function gives the logit of the match
  network; the mastery curves start even and grow with the number of players.

## Why the code looks like this

- The functions with `@njit` are compiled by numba: the chains go through about two million slots
  at each EM iteration, which would take minutes per iteration in plain Python. Compiled functions
  only take numpy arrays, hence the index loops.
- The filters process the slots in time order; `prev` and `next` (from `build_chains`) give the
  previous and next slot of the same chain, so all the chains are filtered in one pass.
