# Results

## Data

- games: 80000
- players: 3000
- champions: 60
- days covered: 66.71
- blue win rate: 0.5177
- games per player median: 266
- games per player p90: 314
- games per player max: 393
- players with 20 games or more: 3000
- slots with a previous game: 0.9962
- slots after a break over 2h: 0.2798
- slots after 0 1 2 3plus losses: 0.5, 0.2478, 0.1238, 0.1284
- slots first game on the champion: 0.1811
- slots with rank lp: 0.9858
- slots with a new lp snapshot: 0.1822

## Prediction of the test games

Split in time order: warm-up 24000, training 40000, test 16000 games.

| Model | Log-loss | Accuracy | Brier | AUC |
|---|---|---|---|---|
| M0 draft | 0.6763 | 0.5784 | 0.2417 | 0.6018 |
| M1a static skill | 0.6765 | 0.5759 | 0.2418 | 0.6033 |
| M1b dynamic skill | 0.6739 | 0.5813 | 0.2406 | 0.6093 |
| M2 + mastery | 0.6709 | 0.5851 | 0.2391 | 0.6179 |
| M2 + tilt rule | 0.6709 | 0.5850 | 0.2391 | 0.6183 |
| M3 + hidden form | 0.6696 | 0.5884 | 0.2385 | 0.6210 |
| Static BN (naive structure) | 0.6807 | 0.5756 | 0.2436 | 0.5990 |
| Static BN (learned structure) | 0.6767 | 0.5757 | 0.2419 | 0.6031 |

Log-loss gain (positive = better), 95% bootstrap interval:

| Comparison | Gain | Interval |
|---|---|---|
| M1a static skill vs M0 draft | -0.0002 | [-0.0020, 0.0016] |
| M1b dynamic skill vs M0 draft | 0.0024 | [0.0013, 0.0035] |
| M2 + mastery vs M0 draft | 0.0054 | [0.0038, 0.0071] |
| M2 + tilt rule vs M0 draft | 0.0055 | [0.0037, 0.0073] |
| M3 + hidden form vs M0 draft | 0.0067 | [0.0049, 0.0085] |
| Static BN (naive structure) vs M0 draft | -0.0044 | [-0.0068, -0.0019] |
| Static BN (learned structure) vs M0 draft | -0.0004 | [-0.0019, 0.0011] |
| M3 vs M2 | 0.0013 | [0.0004, 0.0022] |
| M2 + tilt rule vs M2 | 0.0000 | [-0.0005, 0.0007] |

## Model selection on the training games (BIC)

One-step-ahead log-likelihood of the filtered models on the training games, the draft model taken as given. The draft and static skill models are left out: they are fitted on these games at once, so their log-likelihood is in-sample. Negative delta BIC = better than M1b.

| Model | Log-likelihood | Parameters | Delta BIC vs M1b |
|---|---|---|---|
| M1b dynamic skill | -26845.4 | 3 | 0.0 |
| M2 + mastery | -26685.9 | 6 | -287.3 |
| M2 + tilt rule | -26655.3 | 8 | -327.3 |
| M3 + hidden form | -26618.0 | 12 | -359.5 |

## Skill

- Kalman filter: initial variance 0.01, drift per game 0.0, drift per hour 0.0001
- Rank / LP not used: no gain on the training games

## Champion mastery

Reference: 20+ games.

| Games on the champion | Logit | Win probability points |
|---|---|---|
| 0 games | -0.176 | -4.39 |
| 1-4 games | -0.070 | -1.74 |
| 5-19 games | -0.003 | -0.08 |
| 20+ games | 0.000 | 0.00 |

## Hidden form (tilt)

- delta = 0.336 (one tilted player: -8.3 win probability points in an even game)
- P(tilted | loss): 0.169 from normal, 0.738 from tilted
- P(tilted | win): 0.000 from normal, 0.215 from tilted
- P(tilted) after a break: 0.000
- Observed rule on top of M2: 3+ losses in a row -0.023, won last game 0.043 (logit)
- Placebo (results shuffled within each player): test log-loss 0.6702, gain of the real order 0.0006 [-0.0001, 0.0013], delta = 1.165
- Gibbs check on 20000 slots: correlation 0.968, mean absolute difference 0.016

delta and the tilt frequency trade off against each other; their product, the expected penalty delta * P(tilted), is the identified quantity.

| Losses in a row | n | Observed | M2 | M3 | P(tilted) | Penalty (logit) | True penalty |
|---|---|---|---|---|---|---|---|
| 0 | 79956 | 0.503 | 0.500 | 0.506 | 0.012 | 0.0039 | 0.0188 |
| 1 | 39731 | 0.501 | 0.501 | 0.498 | 0.126 | 0.0425 | 0.0548 |
| 2 | 19835 | 0.492 | 0.501 | 0.494 | 0.180 | 0.0604 | 0.0717 |
| 3+ | 20478 | 0.493 | 0.497 | 0.487 | 0.210 | 0.0706 | 0.0789 |

### Profile likelihood of delta

For each fixed delta, the transitions are fitted again by maximum likelihood on the training games. A flat profile means the data cannot tell a rare strong tilt from a frequent weak one.

| delta | Log-likelihood minus best | Mean P(tilted) | Expected penalty | P(tilted | loss, normal) |
|---|---|---|---|---|
| 0.10 | -5.2 | 0.311 | 0.0311 | 0.583 |
| 0.20 | 0.0 | 0.206 | 0.0411 | 0.279 |
| 0.40 | -2.1 | 0.092 | 0.0368 | 0.136 |
| 0.80 | -6.3 | 0.041 | 0.0331 | 0.067 |
| 1.60 | -15.0 | 0.021 | 0.0331 | 0.033 |
| 3.20 | -25.5 | 0.011 | 0.0359 | 0.020 |

### Decoding (forward-backward and Viterbi)

- share of slots decoded tilted: 0
- episodes: 0
- mean episode length: 0
- mean smoothed p tilted: 0.08697
- slots with smoothed p tilted over 0.5: 5.875e-05
- true share tilted: 0.1061
- true episodes: 49226
- true mean episode length: 1.724
- true share tilted in top 10pct smoothed: 0.3058
- auc smoothed p tilted vs truth: 0.7612
- auc filtered p tilted vs truth: 0.7556
- viterbi precision: nan
- viterbi recall: 0

## Static Bayesian network

- Skill variable: rank / LP
- BDeu score: naive structure -448986.7, learned -441857.5
- BIC score: naive structure -448657.6, learned -441926.2
- Edges learned with BDeu: Draft -> Win, Mastery -> Win, RecentForm -> Skill, Skill -> Mastery, TiltRule -> RecentForm, TiltRule -> Skill
- Edges learned with BIC: Draft -> Win, Mastery -> Win, RecentForm -> Skill, RecentForm -> TiltRule, Skill -> Mastery, Skill -> TiltRule

P(blue wins | one variable), from the lowest to the highest bin of the blue minus red difference (variable elimination in the learned network):

- Draft: 0.381, 0.458, 0.528, 0.574, 0.653
- Skill: 0.519, 0.519, 0.518, 0.519, 0.519
- Mastery: 0.476, 0.517, 0.563
- TiltRule: 0.519, 0.519, 0.519
- RecentForm: 0.519, 0.519, 0.519

Combined evidence:

- blue: more players on 3+ losses and lower mastery: 0.476
- blue: fewer players on 3+ losses and higher mastery: 0.563
- blue: weaker draft, more players on 3+ losses: 0.381

## Simulation: true values

```
{
  "delta": 0.4,
  "a_loss": [
    0.15,
    0.7
  ],
  "a_win": [
    0.02,
    0.4
  ],
  "pi0": 0.03,
  "mastery_w_relative_to_reference": {
    "0 games": -0.25,
    "1-4 games": -0.1,
    "5-19 games": -0.03
  },
  "skill_correlation_filtered_vs_true": 0.7426328228086062,
  "skill_correlation_without_lp": 0.738876102070866,
  "mean_p_tilted_when_truly_tilted": 0.18863646770528306,
  "mean_p_tilted_when_not_tilted": 0.0748932016322868
}
```
