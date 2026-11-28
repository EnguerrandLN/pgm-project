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

![Model](docs/model_graph.png)

Skill and form are hidden and linked to the previous game of the same player; rank and LP are a
noisy measurement of skill. The pieces of the model and the course chapters they rely on:

| Part | Model | Course | Method |
|---|---|---|---|
| Draft | log-linear model (champion at its role, lane matchups) | lec09 | MAP estimation (L2 logistic regression) |
| Skill | state space model, `S_k = S_{k-1} + noise` | lec15-16 | extended Kalman filter |
| Mastery | effect per number of games played on the champion | lec07-08 | MAP estimation |
| Form | hidden Markov model with 2 states (normal, tilted) | lec10, lec17 | forward-backward, Baum-Welch (EM), Viterbi |
| Loops between players | one chain per player, coupled through the results | lec12, lec14 | filtering with a structured mean-field approximation, checked with Gibbs sampling |
| Static baseline | discrete Bayesian network (the static version of the graph) | lec05, lec07-08, lec11 | BDeu and BIC structure search, Dirichlet parameters, variable elimination (pgmpy) |
| Model comparison | all of the above | lec11 | held-out log-likelihood, BIC |

Baselines to beat: the draft alone, the observed rule "tilted after 3 losses in a row" instead of
the hidden form, and the static model where skill is the rank.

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
  paste the new key in `.env` and it resumes within a minute, no restart needed.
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
played on the champion before each game (see below).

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

Run the simulated version first: the simulated league is generated from the model itself
(hidden skill with drift, two-state form, mastery, champion strengths, matchmaking on a noisy
rating, daily ladder snapshots), so the estimates can be checked against the true values. The
results of the simulated league are in [docs/results/simulated](docs/results/simulated).
Results go to `results/simulated` or `results/real` (ignored by git). A run on 80,000 games takes
about 15 minutes, 30 with `--profile-delta` (profile likelihood of the tilt penalty). The loader
also reads any other SQLite database with the same `matches` and `participants` columns.

| File | Content |
|---|---|
| `results.md` | all the tables below |
| `results.json` | every number, for the report |
| `calibration.png` | predicted against observed win rate |
| `tilt_by_streak.png` | win rate after 0, 1, 2 and 3+ losses in a row, observed and predicted |
| `mastery.png` | effect of the number of games already played on the champion |
| `tilt_example.png` | P(tilted) of one player game by game, with the Viterbi path |

Games are sorted by time and split into warm-up (30%), training (50%) and test (20%). The models
are fitted on the past only and compared on the test games:

| Model | Adds | Module |
|---|---|---|
| M0 | draft: champion at its role and lane matchups | `logistic.py` |
| M1a | static skill per player (Bradley-Terry) | `logistic.py` |
| M1b | dynamic skill, extended Kalman filter | `filtering.py` |
| M1c | rank / LP of the day before as a noisy linear measurement of the skill | `filtering.py` |
| M2 | champion mastery, one effect per bin of games played on the champion since the start of the data | `data.py`, `pipeline.py` |
| M2b | lifetime experience on the champion, estimated from the mastery snapshots | `data.py`, `pipeline.py` |
| M2 + rule | observed rule "3 losses in a row" and last result | `data.py`, `pipeline.py` |
| M3 | hidden form (HMM), filtered jointly with the skill | `filtering.py`, `tilt.py` |
| Static BN | discrete Bayesian network, naive and learned (BDeu, BIC) structure | `static_bn.py` |

How each file works, with the equations: [docs/code_guide.md](docs/code_guide.md).

The report gives:

- the test log-loss, accuracy, Brier score and AUC of each model, and the log-loss gains with
  paired bootstrap intervals;
- the BIC of the filtered models on the training games;
- the mastery effects in win probability points;
- the tilt parameters, the win rate after a losing streak, the decoded tilt episodes
  (forward-backward and Viterbi) and, on simulated data, how well they match the true episodes;
- the structure of the static network and P(blue wins | evidence) by variable elimination;
- two checks of the form model: a placebo where each player's results are shuffled (any gain
  left is not tilt), and Gibbs sampling on 2,000 games to check the mean-field approximation
  used by the filter.

Points to keep in mind when reading the results:

- The tilt penalty and the tilt frequency trade off against each other: from team results alone,
  "rare but strong" and "frequent but weak" fit almost equally well. Their product, the expected
  penalty delta * P(tilted), is what the data identify, so it is the number to report.
- The highest mastery bins, when they hold less than 1% of the slots, are merged into the bin below.
- Lifetime games on a champion before a game = mastery points at the last snapshot taken before
  the game / points per ranked game, rounded, + games on the champion since that snapshot. The
  points per game are calibrated on players with two snapshots and a complete history between
  them. Points also come from other queues, so this counts games in "ranked game equivalents".
  M2b is skipped until such a calibration is possible.
- The skill variance of a player never goes above its initial value `var0`, so `var0` also sets
  how much a single game moves the skill (like the K factor of Elo). It is tuned on the training
  games, for prediction: the best value for prediction is smaller than the true spread of skills.
- The dynamic models need complete game sequences. On a database collected game by game (a few
  games per player), the skill, mastery and tilt estimates are not meaningful; only the draft is.
- The Riot API only gives the current ladder, so the rank / LP of the day before exists only for
  games played after the first snapshot of the crawler. Before that, M1c is skipped and the static
  network uses the past win rate as its skill variable.
- Each LP snapshot is used once per player. Its noise is tuned on the training games: the gap
  between LP and skill persists from one day to the next, so the tuned noise is larger than the
  day-to-day noise.

## Privacy

The data comes from the Riot Games API and refers to real players. The database is never
committed (see `.gitignore`) and is shared between us privately, not on GitHub. Reports and
figures only show aggregated results, never player identifiers.

## Working together

- Pull before you start, work on a branch (`git checkout -b my-feature`), open a pull request.
- Run the tests before pushing: `python -m pytest`. The model tests check the inference
  algorithms against brute-force enumeration on small cases.
- Code, comments and documents in English.
