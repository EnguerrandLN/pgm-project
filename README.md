# Draft, Skill, Mastery or Form? A probabilistic graphical model of League of Legends games

Team 03, M1522.001300 Probabilistic Graphical Models, Seoul National University, Fall 2026:
Enguerrand Le Niliot, Wassim Smati, Matheo Vaz, Mikael Tom.

We predict the winner of a ranked game before it starts and measure what each factor adds: the
draft, the skill of the players, their mastery of the picked champion and their short-term form
(tilt). The data is about 230,000 ranked solo games of the Master, Grandmaster and Challenger
players of the EUW server (September to December 2026), collected with the Riot API. The proposal
is [docs/proposal_team_03.pdf](docs/proposal_team_03.pdf).

## The model

![Graph of the model](docs/final_graph.png)

Yellow nodes are observed, green nodes are inferred before the game and passed to the match
network. Each chain is learned with the EM algorithm; the parameters of a chain are shared by all
the players, and each player has their own hidden states.

| Box | Hidden nodes | Model | Learning | Inference before game n | Code |
|---|---|---|---|---|---|
| Draft | | D(n): log-linear model of the champions at their role and the lane matchups | MAP, cross-fitted | | `logistic.py` |
| TrueSkill | S(i,n) | state space model; the result Y(n) is observed through S_B(n) - S_R(n) | EM: extended Kalman filter and RTS smoother | extended Kalman filter | `skill_ssm.py`, `kalman.py` |
| Form HMM | Z(i,n) | 2 states (normal, tilted); emissions gold/min, result, deaths/min; a gap Delta over 2 h starts a new session | Baum-Welch | forward algorithm | `form_hmm.py` |
| Mastery SSM | M(i,c,n) | lifetime games on the champion, observed through the mastery points A(i,c,n) | EM: Kalman filter and RTS smoother | Kalman filter | `mastery_ssm.py`, `kalman.py` |
| Match BN | P(i,n), T(n) | P = f(S, Z, M), T = sum over the team, Y = g(T_B, T_R, D) | logistic regression or random forest, chosen on a validation set | | `match_bn.py` |

Every program, its equations and its place in the graph: [docs/code_guide.md](docs/code_guide.md).

## Results

Real data, test games (the last 20% in time), from [docs/results/real](docs/results/real):

| Question | Result |
|---|---|
| 1. What do skill, mastery and form add to the draft? | accuracy 54.2% with the draft alone, 56.8% with the four parts; mastery brings most of it (+2.2 points), skill +0.8, form nothing |
| 2. Does tilt exist once skill is accounted for? | the HMM finds a good and a bad state but no persistence; it predicts the next match no better than the placebo order |
| 3. What does playing a rarely played champion cost? | 0 games on the champion: -7.2 win probability points against 100+ games; 5 players with 0 games against 26: 25% to win |

Figures: [experiment 1](docs/results/real/experiment1_accuracy.png),
[experiment 2](docs/results/real/experiment2_tilt.png),
[experiment 3](docs/results/real/experiment3_mastery.png),
[form HMM variants](docs/results/real/form_variants.png); every number is in
[results.md](docs/results/real/results.md).

[docs/results/simulated](docs/results/simulated) holds the same outputs on a simulated league
whose true values are known (skill, form, mastery): it checks that each box recovers them.

Every box is learned on the games before the test period only. Limitation: the tracked players
are those of the Master+ ladder at the end of November, so they won more than the others over the
whole period; part of the skill and mastery gains comes from this selection: with two indicators
that absorb it, the log-loss gain of mastery goes from 0.0073 to 0.0029 and that of skill from
0.0020 to 0.0015 ([selection check](docs/results/real/selection_check.png)). The predicted probabilities are
calibrated: when the model gives the favourite 70%, it wins about 70% of the time
([success rate by confidence](docs/results/real/confidence.png)).

## Demo

Open [app/index.html](app/index.html) in a browser (double-click, no install needed). It shows 800
games of the test period that the model never saw: the draft, and for each player their skill,
their experience on the champion and their form. It gives the prediction of the full network, how
it moves when each box of the graph is added, the terms that tip the balance and the draft details.
Every player can be changed (champion, games on it, skill, P(tilted)) and the prediction is
recomputed at once. Champion images come from Riot's Data Dragon, so they need an internet
connection. The data of the page, `app/data.js`, is written by `python run_model.py --app app/data.js`.

## Quick start

Python 3.11 or later.

```powershell
.\setup.ps1                     # Windows; on macOS / Linux: sh setup.sh
.\.venv\Scripts\Activate.ps1    # macOS / Linux: . .venv/bin/activate
python -m pytest                # tests
python run_model.py --simulate  # simulated league, results in results/simulated
python run_model.py             # data/pgm.db, results in results/real
```

The setup script creates `.venv`, installs `requirements.txt` and creates `.env` from
`.env.example`. If PowerShell refuses to run it: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

Data: the database is not in the repository (3.7 GB, identifiers of real players). Download
`pgm_<date>.zip` from the team Google Drive and unzip it into `data/pgm.db`. To collect more
games, put a Riot API key in `.env` and run `python crawl.py` (see the code guide).

## Repository

```
config.py           settings: paths, Riot API routing, collection
crawl.py            entry point 1: data collection into data/pgm.db
run_model.py        entry point 2: learns the graph, runs the experiments, writes the results
pgm_data/           Riot API client, crawler, database schema, champion mastery
pgm_model/          one file per box of the graph, the pipeline, the experiments, the evaluation
app/                the demo: index.html and its data (data.js)
tests/              tests of the crawler and of the inference and learning algorithms
docs/
  code_guide.md     every program, its equations and its place in the graph
  final_graph.*     the graph (draw.io source and image)
  proposal_team_03.pdf
  results/real/       results.md, results.json and figures on the real games
  results/simulated/  the same on the simulated league
```

`data/`, `results/`, `.env` and `crawler.log` stay on each computer (ignored by git).

## Experiments

| Experiment | Question | Setup | Figure |
|---|---|---|---|
| 1. Accuracy of each network | 1 | the 8 networks draft + any subset of skill, form, mastery; the player function and the Y function are fitted again for each one | `experiment1_accuracy.png` |
| 2. Tilt and the player function | 2 | P(i,n) with Z = 0 then Z = 1; one random player tilted in each real test match; the same with the placebo HMM | `experiment2_tilt.png` |
| 3. Mastery of k players | 3 | mirrored matches; k = 1 to 5 blue players with x games on their champion, the others with the median | `experiment3_mastery.png` |
| Form HMM checks | 2 | with or without Delta, transitions that depend on the previous result, shared or per-player parameters | `form_variants.png` |

## Riot API key

- Get it on https://developer.riotgames.com and paste it in `.env` after `RIOT_API_KEY=`.
- `.env` is ignored by git: never commit a key or paste it in a chat.
- A development key expires every 24 hours: the crawler pauses, then resumes within a minute
  once a new key is in `.env`, without restart.
- One crawler per key: two crawlers on the same key share its rate limit.

## Privacy

The data refers to real players. The database is never committed and is only shared within the
team. Reports and figures only show aggregated results, never player identifiers.

## Working together

- Pull before you start, work on a branch, open a pull request.
- Run `python -m pytest` before pushing.
- Code, comments and documents in English.
