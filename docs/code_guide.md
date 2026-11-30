# How the code works

One file per box of the graph (`docs/final_graph.drawio`). Read them in this order:

| Box | File | What it does |
|---|---|---|
| Data | `pgm_model/data.py` | loads the games, computes what is known before each game |
| Draft score D | `pgm_model/logistic.py` | log-linear draft model, cross-fitted |
| Shared | `pgm_model/kalman.py` | Kalman filter, RTS smoother and EM M step for a 1-D state space model |
| TrueSkill S | `pgm_model/skill_ssm.py` | skill chain: extended Kalman filter, EM |
| Form HMM Z | `pgm_model/form_hmm.py` | emissions, forward-backward, Viterbi, Baum-Welch, placebo |
| Mastery SSM M | `pgm_model/mastery_ssm.py` | mastery chain: Kalman filter on the mastery points, EM |
| Match BN | `pgm_model/match_bn.py` | P, T and Y functions, choice of the best pair |
| Evaluation | `pgm_model/evaluate.py` | metrics, tables and figures |
| Simulation | `pgm_model/simulate.py` | a simulated league with known true values |
| Everything | `pgm_model/pipeline.py` | learning then inference, in the order of the plan (start here) |

`pipeline.py` is the best entry point: `run_pipeline` follows the learning and inference plan,
one block per box.

## Data (`data.py`)

`load_games` reads the SQLite database and returns a `Games` object: numpy arrays with one row
per game, sorted by time, and 10 columns per game (slots 0-4 blue, 5-9 red, in the order TOP,
JUNGLE, MIDDLE, BOTTOM, UTILITY): `time` (hours), `y` (1 if blue wins), `player`, `champ`, `lp`,
`gold`, `deaths`, `minutes`, and the mastery snapshots (`mastery`: player, time, champion, points).

`compute_history` gives for every slot what is known before the game, from earlier games only:
previous result, time since the previous game (Delta), losses in a row, games played, and games
already played on this champion since the start of the data.

A chain is the list of the slots of one player (or of one player-champion pair) in time order.
`kalman.build_chains` returns, for each slot, the previous and the next slot of the same chain.

## D: draft score (`logistic.py`)

$$D(n) = b + \sum_{\text{slots}} \text{side} \cdot \theta_{\text{champion}, \text{role}} + \sum_{\text{lanes}} \text{matchup}_{\text{lane}, c_1, c_2}$$

estimated by MAP (a Gaussian prior on each weight is an L2 penalty). The model has about a
thousand weights, so on its own training games its predictions are too confident.
`cross_fitted_draft` splits the training games into 5 blocks in time order and gives each block
the score of a model fitted without it; the test games get the model fitted on all the training
games.

## Shared: state space model in 1 dimension (`kalman.py`)

$$x_n = A x_{n-1} + b + w_n, \quad w_n \sim N(0, Q); \qquad y_n = C x_n + v_n, \quad v_n \sim N(0, R); \qquad x_1 \sim N(\mu_0, \Sigma_0)$$

- `kalman_filter` (the E step's forward pass, and the inference):
  time update $\hat x_{n|n-1} = A \hat x_{n-1|n-1} + b$, $P_{n|n-1} = A^2 P_{n-1|n-1} + Q$;
  measurement update $K = P_{n|n-1} C / (C^2 P_{n|n-1} + R)$,
  $\hat x_{n|n} = \hat x_{n|n-1} + K (y_n - C \hat x_{n|n-1})$, $P_{n|n} = (1 - K C) P_{n|n-1}$.
  A missing $y_n$ (NaN) skips the measurement update. It also returns the log-likelihood.
- `rts_smoother` (the E step's backward pass): $J_n = P_{n|n} A / P_{n+1|n}$,
  $\hat x_{n|T} = \hat x_{n|n} + J_n (\hat x_{n+1|T} - \hat x_{n+1|n})$,
  $P_{n|T} = P_{n|n} + J_n^2 (P_{n+1|T} - P_{n+1|n})$, and $P_{n+1,n|T} = J_n P_{n+1|T}$.
  From them: $\langle x_n \rangle$, $\langle x_n^2 \rangle = P_{n|T} + \hat x_{n|T}^2$,
  $\langle x_{n+1} x_n \rangle = P_{n+1,n|T} + \hat x_{n+1|T} \hat x_{n|T}$.
- `m_step_dynamics`, `m_step_emission` (M step, the formulas of the slides, summed over all the
  chains since they share the parameters):
  $A = \sum \langle x_{n+1} x_n \rangle / \sum \langle x_n^2 \rangle$ (with $b$: a 2 by 2 linear system),
  $Q = \text{mean}(\langle x_{n+1}^2 \rangle - 2A \langle x_{n+1} x_n \rangle + A^2 \langle x_n^2 \rangle)$,
  $C = \sum y_n \langle x_n \rangle / \sum \langle x_n^2 \rangle$,
  $R = \text{mean}(y_n^2 - 2 C y_n \langle x_n \rangle + C^2 \langle x_n^2 \rangle)$,
  $\mu_0$, $\Sigma_0$ = mean and variance of the first state of each chain.
- `fit_ssm`: E step then M step until the log-likelihood stops increasing; `fixed` keeps some
  parameters at their starting value.

## S: TrueSkill (`skill_ssm.py`)

$$S(i,n) = A_s S(i,n-1) + w, \quad w \sim N(0, Q_s); \qquad P(Y_n = 1) = \sigma(S_B(n) - S_R(n)), \quad S_B(n) = \sum_{i \in \text{blue}} S(i,n)$$

The observation is a logistic function of the ten skills, so the Kalman filter is linearized
around the current estimate (extended Kalman filter, `_trueskill_filter`). For each game:

1. time update of each of the ten players (as above, $\mu_0 = 0$ and variance $\Sigma_0$ for a
   first game);
2. team difference $d = \sum_{\text{blue}} \hat S - \sum_{\text{red}} \hat S$ and total variance
   $V = \sum P$;
3. prediction $p = \sigma(d / \sqrt{1 + \pi V / 8})$ (the uncertainty on the skills pulls the
   prediction toward 50%);
4. measurement update of each player: $\hat S \mathrel{+}= \text{side} \cdot P (y - p) / (1 + p(1-p) V)$,
   $P \mathrel{-}= p(1-p) P^2 / (1 + p(1-p) V)$. A surprising win raises the winners and lowers
   the losers, more for players whose skill is still uncertain.

`learn_skill` runs EM: this filter, the RTS smoother on each player's chain, the M step for
$A_s$, $Q_s$, $\Sigma_0$. The E step is approximate, so the one-step-ahead log-likelihood is
monitored and the best iteration of the best restart is kept. Inference (`run_skill`) is the
filter alone: `m_pre` is the skill before the game.

## Z: form HMM (`form_hmm.py`)

Two states (0 normal, 1 tilted), one chain per player, in sessions: a gap Delta over 2 hours
starts a new session, drawn from $\pi_z$; inside a session $P(Z_n = j \mid Z_{n-1} = i) = A_z[i, j]$.
Three emissions, independent given the state (the three arrows of the graph):
$P(G, Y, D \mid Z) = B_G[Z, G] \, B_Y[Z, Y] \, B_D[Z, D]$.

- `form_sequences`: gold/min and deaths/min are standardized within (role, result), minus the
  player's average over their previous games (shrunk toward 0 with 5 pseudo-games), then cut in
  terciles of the training games: low, middle, high. The result is the player's own (win/loss).
- `forward_backward` (the slide algorithm, with scaling so long chains do not underflow):
  $\alpha_n(j) \propto \big(\sum_i \alpha_{n-1}(i) A_{ij}\big) b_j(o_n)$,
  $\beta_n(i) \propto \sum_j A_{ij} b_j(o_{n+1}) \beta_{n+1}(j)$,
  $\gamma_n(i) = \alpha_n(i)\beta_n(i)$, $\xi_n(i,j) \propto \alpha_n(i) A_{ij} b_j(o_{n+1}) \beta_{n+1}(j)$.
  It also returns `predicted` = $P(Z_n \mid o_1, \dots, o_{n-1})$, the forward prediction used
  before the game.
- `m_step`: $\pi_i = $ mean of $\gamma$ at the session starts, $A_{ij} = \sum \xi(i,j) / \sum_j \sum \xi(i,j)$,
  $B[i,k] = \sum_n \gamma_n(i) \delta(o_n = k) / \sum_n \gamma_n(i)$, with one pseudo-count.
- `baum_welch`, `learn_form`: EM until convergence, from 5 random starting points; the best final
  log-likelihood is kept. The state with the lower gold and higher deaths is called tilted.
- `viterbi`: the most likely sequence of states, for the 0/1 decoding.
- `infer_form`: P(tilted) before each game (forward), given all the games (forward-backward),
  and the Viterbi path.
- `placebo_sequences`: each emission replaced by the one of a random earlier or same game of the
  same player (no information from the future).

## M: mastery SSM (`mastery_ssm.py`)

One chain per player-champion pair, one state per game on the champion plus one after the last
game: $M$ = lifetime games on the champion. Between two states the player plays one game, so
$A_m = 1$, $b_m = 1$, $Q_m = 0$. Observation: the mastery points at a snapshot taken before the
game, $y = C_m M + v$, $v \sim N(0, R_m)$, so $C_m$ is the number of mastery points per game.
The experience before the first game in the data is $M_1 \sim N(0, \Sigma_0)$: with $\mu_0 = 0$,
before any snapshot the estimate is the number of games seen since the start of the data, and the
first snapshot corrects it (a learned $\mu_0$ would give every unknown pair the population mean,
about a hundred games, and lose what the games seen say). `learn_mastery` runs `fit_ssm` on the
players with a complete history (3 restarts, $C_m$ started from the points gained / games played
between two snapshots) and learns $C_m$, $R_m$, $\Sigma_0$; `infer_mastery` is the Kalman filter:
the expected lifetime games before each game, from the snapshots taken before it.
`computed_mastery` is the direct computation (points / points per game + games since the
snapshot), kept to measure what the SSM adds.

## Match BN (`match_bn.py`)

$P(i,n) = f(S, Z, M)$, $T_B(n) = \sum_{i \in \text{blue}} P(i,n)$, $Y_n = g(T_B, T_R, D)$.
`MatchModel` takes the inputs (any subset of D, S, Z, M) and a pair of functions:

- P linear and Y logistic: $P = w_S S + w_Z P(\text{tilted}) + w_M \log(1 + M)$ and
  $P(Y=1) = \sigma(w_D D + T_B - T_R + b)$, which is a logistic regression on the team differences;
- P with mastery bins: $w_M \log(1 + M)$ replaced by one weight per bin of lifetime games
  (0, 1-4, 5-19, 20-99, reference 100+);
- Y random forest: the team sums of each component (blue and red separately) and D go into a
  random forest (scikit-learn) instead of the logistic regression.

T as an average instead of a sum gives the same predictions (it divides every weight by 5).
`select_match_model` fits the four pairs on the first 80% of the training games and keeps the
best log-loss on the last 20%.

## Evaluation (`evaluate.py`)

`metrics` (log-loss, accuracy, Brier score, AUC), `paired_bootstrap` (gain in log-loss between
two models on the same test games, with a 95% interval), `calibration`, `write_outputs`
(`results.md`, `results.json`) and the figures.

## Why the code looks like this

- The functions with `@njit` are compiled by numba: the chains go through about a million slots
  at each EM iteration, which would take minutes per iteration in plain Python. Compiled
  functions only take numpy arrays, hence the index loops.
- The filters process the slots in time order; `prev` and `next` (from `build_chains`) give the
  previous and next slot of the same chain, so all the chains are filtered in one pass.
