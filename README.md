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
| Static baseline | discrete Bayesian network (the static version of the graph) | lec05, lec07-08, lec11 | BDeu structure search, Dirichlet parameters, variable elimination |
| Model comparison | all of the above | lec11 | held-out log-likelihood, BIC |

Baselines to beat: the draft alone, the observed rule "tilted after 3 losses in a row" instead of
the hidden form, and the static model where skill is the rank.

## Repository layout

```
config.py          paths, API routing and collection settings
crawl.py           data collection (entry point)
pgm_data/          Riot API client, crawler and SQLite schema
pgm_model/         models (work in progress)
tests/             unit tests (pytest)
docs/              proposal and figures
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
```

The crawler follows a closed population: every Master, Grandmaster and Challenger player of the
EUW server (about 11,000 players). Once a day it takes a snapshot of the ladder and enrolls new
players; a player who drops to Diamond stays tracked. For each player it downloads every ranked
solo game since the start date, in chronological order and without gaps, then resyncs every
12 hours. Since these players mostly play together, almost every game also comes with the
history of the 9 other players. It stops cleanly with Ctrl+C and resumes where it stopped.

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

Pitfalls:

- Remakes: exclude `ended_early = 1`.
- Player sequences: only use games with `game_start < synced_until * 1000`.
- End-of-game statistics are never available before the game: do not use them as model inputs.
- The API does not say which players queue together (duos).

Size: about 11 KB per game, so about 1 GB for 100,000 games.

## Privacy

The data comes from the Riot Games API and refers to real players. The database is never
committed (see `.gitignore`) and is shared between us privately, not on GitHub. Reports and
figures only show aggregated results, never player identifiers.

## Working together

- Pull before you start, work on a branch (`git checkout -b my-feature`), open a pull request.
- Run the tests before pushing: `python -m pytest`.
- Code, comments and documents in English.
