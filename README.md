# Draft, Skill, Mastery or Form? A probabilistic graphical model of League of Legends games

Team 03 project for M1522.001300 Probabilistic Graphical Models (Seoul National University, Fall 2026).
Enguerrand Le Niliot, Wassim Smati, Matheo Vaz, Mikael Tom.

We predict the winner of a ranked game before it starts and measure what each factor adds:
the draft, the long-term skill of the players, their mastery of the picked champion and their
short-term form (tilt). The proposal is in [docs/proposal_team_03.pdf](docs/proposal_team_03.pdf).

## Research questions

1. How much do skill, champion mastery and short-term form improve a prediction made from the draft alone?
2. Does tilt, a temporary drop in performance after losses, exist once skill is accounted for?
3. How much does playing a champion one has rarely played cost?

## Model

The graph (`docs/final_graph.drawio`) has four boxes. Each chain is learned on its own
observations with the EM algorithm of the course, then the match network combines what the
chains infer before the game.

| Box | Nodes | Model | Learning | Inference | Module |
|---|---|---|---|---|---|
| Draft score | D(n) | log-linear model: champion at its role, lane matchups | MAP (L2 logistic regression), cross-fitted | | `logistic.py` |
| TrueSkill | S(i,n), S_B(n), S_R(n) | state space model: S(i,n) = A_s S(i,n-1) + noise(Q_s); the result Y(n) is observed through S_B(n) - S_R(n) | EM: extended Kalman filter and RTS smoother (E step), closed form A_s, Q_s, Sigma0 (M step), 3 restarts | extended Kalman filter | `skill_ssm.py`, `kalman.py` |
| Form HMM | Z(i,n), Delta(i,n), G(i,n), Y(n), D(i,n) | hidden Markov model with 2 states (normal, tilted); a gap Delta over 2 hours starts a new session from pi_z; emissions gold/min, result, deaths/min | Baum-Welch (EM), 5 random restarts | forward algorithm (P(tilted) before the game), forward-backward and Viterbi for decoding | `form_hmm.py` |
| Mastery SSM | M(i,c,n), A(i,c,n) | state space model: M = lifetime games of player i on champion c, + 1 per game; observation = mastery points at a snapshot = C_m M + noise(R_m) | EM: Kalman filter and RTS smoother, closed form C_m, R_m, Sigma0, 3 restarts | Kalman filter | `mastery_ssm.py`, `kalman.py` |
| Match BN | P(i,n), T_B(n), Y(n) | P = f(S, Z, M), T = sum over the team, Y = g(T_B, T_R, D) | candidate functions: P linear or with mastery bins, Y logistic regression or random forest; the best on a validation set | | `match_bn.py` |

Choices made when coding the graph:

- Inference before game n only uses what is known before game n: the filters (Kalman, forward),
  never the smoothers. The smoothers are only used inside EM, on the training games.
- The skill is observed through the results (TrueSkill), not through the LP: the Riot API only
  gives the current ladder, so the LP of past games is unknown. The observation is a logistic
  function of S_B - S_R, so the Kalman filter is linearized (extended Kalman filter); its noise
  fixes the unit of the skill, so there is no C_s or R_s to learn.
- Gold/min and deaths/min depend on the role and on the result of the game. They are compared
  with the same role and result, then with the player's own average over their previous games,
  and cut in three levels (low, middle, high). Otherwise the two states would separate supports
  from carries, wins from losses, or good from bad players, instead of normal from tilted.
  Tilted is the state with the lower gold and higher deaths.
- Mastery: the count of games is exact, so an SSM observing it degenerates (R_m goes to 0). The
  noisy measurement is the mastery points, observed at each snapshot. A_m = 1, b_m = 1 game per
  game and Q_m = 0 because M counts games; EM learns C_m (mastery points per game), R_m and the
  spread Sigma0 of the experience before the first game in the data. Its mean mu0 is set to 0:
  before any snapshot the estimate is then the games seen since the start of the data, and the
  first snapshot corrects it. C_m is initialised with the ratio points gained / games played
  between two snapshots.
- Placebo for the form: each emission is replaced by the one of a random earlier (or the same)
  game of the same player. This keeps what is known about the player and removes the order of
  the games; if the real order does not beat it, the form is not short-term.

## Repository layout

```
config.py          paths, API routing and collection settings
crawl.py           data collection (entry point)
run_model.py       model fitting and comparison (entry point)
pgm_data/          Riot API client, crawler and SQLite schema
pgm_model/         models, inference, simulation and evaluation (see docs/code_guide.md)
tests/             unit tests (pytest)
docs/              proposal, figures, code guide, results on the simulated league
setup.ps1          setup for Windows
setup.sh           setup for macOS / Linux
```

## Setup

Python 3.11 or later.

Windows (PowerShell, from the repository folder):

```powershell
.\setup.ps1
.\.venv\Scripts\Activate.ps1
```

If PowerShell refuses to run the script, run once
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

macOS / Linux:

```sh
sh setup.sh
. .venv/bin/activate
```

The script creates a virtual environment in `.venv`, installs `requirements.txt` and creates your
local `.env` file from `.env.example`.

## Riot API key

1. Log in on https://developer.riotgames.com and copy your key (it starts with `RGAPI-`).
2. Paste it in `.env`, after `RIOT_API_KEY=`.

Rules:

- `.env` is ignored by git. Never commit a key, never paste it in an issue or a chat:
  a key pushed once stays readable in the history.
- A development key expires every 24 hours. When it expires, the crawler pauses by itself;
  paste the new key in `.env` and it resumes within a minute, no restart needed. If Riot
  rejects a key that is in fact valid (for example a key saved just after its creation), the
  crawler tests it again every 5 minutes and resumes once it is accepted.
  For a collection over several weeks, a personal key from the developer portal avoids this.
- One crawler per key: two crawlers sharing a key split its rate limit and slow each other down.

## Data collection

```sh
python crawl.py                     # from the default start date in config.py
python crawl.py --since 2026-09-10  # choose the first day of the histories
python crawl.py --max-matches 1000  # stop at 1000 matches in the database
python crawl.py --mastery-snapshot  # champion mastery of every tracked player, then stop
python crawl.py --import-mastery other.db  # copy mastery snapshots from another database
```

The crawler follows a closed population: every Master, Grandmaster and Challenger player of the
EUW server (about 11,000 players). Once a day it takes a snapshot of the ladder and enrolls new
players; a player who drops to Diamond stays tracked. For each player it downloads every ranked
solo game since the start date, in chronological order and without gaps, then resyncs every
12 hours. Since these players mostly play together, almost every game also comes with the
history of the 9 other players. It stops cleanly with Ctrl+C and resumes where it stopped.

Champion mastery: the API only gives the current mastery points of a player on each champion
(all queues, since the account was created), so past values cannot be fetched later. The crawler
takes them again for every tracked player whose last snapshot is more than 7 days old (about
11,000 requests, so 4 hours on a development key, during which no game is downloaded); new
players get one when they are enrolled. `--mastery-snapshot` takes one by hand for every player
not fetched in the last 20 hours. The model turns the snapshots into the number of games already
played on the champion before each game (see the mastery SSM above).

The data goes to `data/pgm.db` (SQLite in WAL mode, so it can be read while the crawler runs):

```python
import sqlite3
conn = sqlite3.connect("file:data/pgm.db?mode=ro", uri=True)
```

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

Pitfalls:

- Remakes: exclude `ended_early = 1`.
- Player sequences: only use games with `game_start < synced_until * 1000`.
- End-of-game statistics are never available before the game: do not use them as model inputs.
- The API does not say which players queue together (duos).

Size: about 11 KB per game, so about 1 GB for 100,000 games.

## Running the models

```sh
python run_model.py --simulate                  # simulated league with known true values
python run_model.py                             # games of data/pgm.db
python run_model.py --since 2026-09-10 --until 2026-11-01
```

Run the simulated version first: the simulated league is generated with known true values
(skill with drift, two-state form that lowers gold and raises deaths, mastery points, champion
strengths, matchmaking on a noisy rating), so the estimates can be checked against the truth. The
results of the simulated league are in [docs/results/simulated](docs/results/simulated).
Results go to `results/simulated` or `results/real` (ignored by git). The loader also reads any
other SQLite database with the same `matches` and `participants` columns.

Games are sorted by time and split into warm-up (30%), training (50%) and test (20%). The three
chains are learned on the warm-up and training games, the match network on the training games
(its candidate functions are compared on the last 20% of them), and everything is evaluated on
the test games.

| File | Content |
|---|---|
| `results.md` | learned parameters of each box, test metrics, gains, form after losing streaks |
| `results.json` | every number, for the report |
| `em_convergence.png` | log-likelihood at each EM iteration, for each chain and each restart |
| `gains.png` | test log-loss gain of each part of the graph, with 95% intervals |
| `calibration.png` | predicted against observed win rate |
| `tilt_by_streak.png` | win rate and P(tilted) after 0, 1, 2 and 3+ losses in a row |
| `mastery.png` | effect of the lifetime games on the champion |
| `tilt_example.png` | P(tilted) of one player game by game, with the Viterbi path |

The models compared on the test games (each one is the match network with some of its inputs):

| Model | Inputs |
|---|---|
| D only | draft score |
| D + S | + TrueSkill |
| D + S + M | + mastery SSM |
| D + S + M + Z | + form HMM |
| D + S + A | computed mastery instead of the mastery SSM |
| D + S + M + Z (placebo order) | form HMM learned on the placebo sequences |
| Full model, P ..., Y ... | the four candidate pairs of functions for P and Y |
| TrueSkill alone | the skill chain's own prediction, without the draft |

How each file works, with the equations: [docs/code_guide.md](docs/code_guide.md).

Points to keep in mind when reading the results:

- The dynamic models need complete game sequences. On a database collected game by game (a few
  games per player), the skill and form estimates are not meaningful; only the draft is.
- EM is run from several starting points (restarts) and the best final log-likelihood is kept;
  for the TrueSkill chain the E step is approximate (linearized), so its log-likelihood is the
  one-step-ahead predictive log-likelihood and the best iteration is kept.
- Only players with a complete history are used to learn the mastery SSM: games missing between
  two snapshots would bias the points per game.

## Privacy

The data comes from the Riot Games API and refers to real players. The database is never
committed (see `.gitignore`) and is shared between us privately, not on GitHub. Reports and
figures only show aggregated results, never player identifiers.

## Working together

- Pull before you start, work on a branch (`git checkout -b my-feature`), open a pull request.
- Run the tests before pushing: `python -m pytest`. The model tests check the inference
  algorithms against brute-force enumeration (HMM) and the exact Gaussian posterior (Kalman
  filter and RTS smoother) on small cases, and that EM never decreases the likelihood.
- Code, comments and documents in English.
