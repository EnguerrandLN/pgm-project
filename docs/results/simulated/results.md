# Results

## Data

- games: 80000
- players: 3000
- champions: 60
- days covered: 66.72
- blue win rate: 0.5178
- games per player median: 266
- games per player p90: 313
- games per player max: 389
- players with 20 games or more: 3000
- slots with a previous game: 0.9962
- slots after a break over 2h: 0.2836
- slots after 0 1 2 3plus losses: 0.5, 0.2478, 0.1242, 0.128
- slots first game on the champion: 0.1814
- slots with rank lp: 0.9859
- slots with a new lp snapshot: 0.1827

## Prediction of the test games

Split in time order: warm-up 24000, training 40000, test 16000 games.

| Model | Log-loss | Accuracy | Brier | AUC |
|---|---|---|---|---|
| M0 draft | 0.6794 | 0.5736 | 0.2431 | 0.5954 |
| M1a static skill | 0.6791 | 0.5724 | 0.2430 | 0.5988 |
| M1b dynamic skill | 0.6768 | 0.5773 | 0.2419 | 0.6027 |
| M2 + mastery | 0.6736 | 0.5837 | 0.2404 | 0.6118 |
| M2b + lifetime mastery | 0.6734 | 0.5839 | 0.2403 | 0.6121 |
| M2b + tilt rule | 0.6726 | 0.5817 | 0.2399 | 0.6139 |
| M3 + hidden form | 0.6716 | 0.5849 | 0.2395 | 0.6160 |
| Static BN (naive structure) | 0.6821 | 0.5713 | 0.2443 | 0.5929 |
| Static BN (learned structure) | 0.6783 | 0.5771 | 0.2426 | 0.5972 |

Log-loss gain (positive = better), 95% bootstrap interval:

| Comparison | Gain | Interval |
|---|---|---|
| M1a static skill vs M0 draft | 0.0003 | [-0.0017, 0.0022] |
| M1b dynamic skill vs M0 draft | 0.0026 | [0.0014, 0.0038] |
| M2 + mastery vs M0 draft | 0.0058 | [0.0041, 0.0074] |
| M2b + lifetime mastery vs M0 draft | 0.0060 | [0.0043, 0.0076] |
| M2b + tilt rule vs M0 draft | 0.0067 | [0.0048, 0.0084] |
| M3 + hidden form vs M0 draft | 0.0077 | [0.0057, 0.0094] |
| Static BN (naive structure) vs M0 draft | -0.0027 | [-0.0052, -0.0003] |
| Static BN (learned structure) vs M0 draft | 0.0011 | [-0.0004, 0.0027] |
| M2b vs M2 | 0.0002 | [-0.0002, 0.0006] |
| M3 vs M2b | 0.0017 | [0.0009, 0.0025] |
| M2b + tilt rule vs M2b | 0.0007 | [0.0001, 0.0014] |

## Model selection on the training games (BIC)

One-step-ahead log-likelihood of the filtered models on the training games, the draft model taken as given. The draft and static skill models are left out: they are fitted on these games at once, so their log-likelihood is in-sample. Negative delta BIC = better than M1b.

| Model | Log-likelihood | Parameters | Delta BIC vs M1b |
|---|---|---|---|
| M1b dynamic skill | -27001.2 | 3 | 0.0 |
| M2 + mastery | -26857.5 | 6 | -255.6 |
| M2b + lifetime mastery | -26840.3 | 10 | -247.6 |
| M2b + tilt rule | -26805.7 | 12 | -295.6 |
| M3 + hidden form | -26790.4 | 16 | -283.9 |

## Skill

- Kalman filter: initial variance 0.01, drift per game 0.0, drift per hour 0.0001
- Rank / LP not used: no gain on the training games

## Champion mastery

Reference: 20+ games.

| Games on the champion | Logit | Win probability points |
|---|---|---|
| 0 games | -0.173 | -4.31 |
| 1-4 games | -0.067 | -1.68 |
| 5-19 games | -0.009 | -0.22 |
| 20+ games | 0.000 | 0.00 |

## Lifetime experience on the champion (mastery points)

- 800 mastery points per ranked game (median 800), calibrated on 82855 player-champion pairs (3000 players) between two snapshots
- Share of the training slots with a snapshot before the game: 0.852
- Lifetime games = points at the last snapshot before the game / points per game (rounded) + games on the champion since that snapshot

Reference: 100+ games.

| Lifetime games on the champion | Logit | Win probability points |
|---|---|---|
| 0 games | -0.211 | -5.26 |
| 1-4 games | -0.102 | -2.55 |
| 5-19 games | -0.030 | -0.76 |
| 20-99 games | -0.019 | -0.48 |
| 100+ games | 0.000 | 0.00 |

## Hidden form (tilt)

- delta = 0.694 (one tilted player: -16.7 win probability points in an even game)
- P(tilted | loss): 0.090 from normal, 0.497 from tilted
- P(tilted | win): 0.001 from normal, 0.500 from tilted
- P(tilted) after a break: 0.025
- Observed rule on top of the mastery model: 3+ losses in a row -0.006, won last game 0.052 (logit)
- Placebo (results shuffled within each player): test log-loss 0.6721, gain of the real order 0.0005 [-0.0000, 0.0009], delta = 1.846
- Gibbs check on 20000 slots: correlation 0.887, mean absolute difference 0.019

delta and the tilt frequency trade off against each other; their product, the expected penalty delta * P(tilted), is the identified quantity.

| Losses in a row | n | Observed | M2 | M3 | P(tilted) | Penalty (logit) | True penalty |
|---|---|---|---|---|---|---|---|
| 0 | 79967 | 0.506 | 0.500 | 0.506 | 0.023 | 0.0160 | 0.0187 |
| 1 | 39484 | 0.498 | 0.500 | 0.496 | 0.081 | 0.0561 | 0.0555 |
| 2 | 19838 | 0.491 | 0.500 | 0.494 | 0.102 | 0.0708 | 0.0720 |
| 3+ | 20711 | 0.488 | 0.498 | 0.490 | 0.112 | 0.0775 | 0.0812 |

### Profile likelihood of delta

For each fixed delta, the transitions are fitted again by maximum likelihood on the training games. A flat profile means the data cannot tell a rare strong tilt from a frequent weak one.

| delta | Log-likelihood minus best | Mean P(tilted) | Expected penalty | P(tilted | loss, normal) |
|---|---|---|---|---|
| 0.10 | -10.9 | 0.317 | 0.0317 | 0.679 |
| 0.20 | -2.8 | 0.227 | 0.0455 | 0.330 |
| 0.40 | -1.1 | 0.152 | 0.0607 | 0.158 |
| 0.80 | 0.0 | 0.040 | 0.0317 | 0.076 |
| 1.60 | -1.8 | 0.018 | 0.0288 | 0.039 |
| 3.20 | -5.0 | 0.011 | 0.0358 | 0.025 |

### Decoding (forward-backward and Viterbi)

- share of slots decoded tilted: 0
- episodes: 0
- mean episode length: 0
- mean smoothed p tilted: 0.05808
- slots with smoothed p tilted over 0.5: 0
- true share tilted: 0.1047
- true episodes: 48717
- true mean episode length: 1.72
- true share tilted in top 10pct smoothed: 0.2931
- auc smoothed p tilted vs truth: 0.7555
- auc filtered p tilted vs truth: 0.7531
- viterbi precision: nan
- viterbi recall: 0

## Static Bayesian network

- Skill variable: rank / LP
- BDeu score: naive structure -449377.7, learned -442220.9
- BIC score: naive structure -449046.0, learned -442289.5
- Edges learned with BDeu: Draft -> Win, Mastery -> Win, RecentForm -> Skill, Skill -> Mastery, TiltRule -> RecentForm, TiltRule -> Skill
- Edges learned with BIC: Draft -> Win, Mastery -> Win, RecentForm -> Skill, TiltRule -> RecentForm, TiltRule -> Skill

P(blue wins | one variable), from the lowest to the highest bin of the blue minus red difference (variable elimination in the learned network):

- Draft: 0.393, 0.475, 0.518, 0.565, 0.640
- Skill: 0.518, 0.518, 0.518, 0.518, 0.518
- Mastery: 0.474, 0.517, 0.562
- TiltRule: 0.518, 0.518, 0.518
- RecentForm: 0.518, 0.518, 0.518

Combined evidence:

- blue: more players on 3+ losses and lower mastery: 0.474
- blue: fewer players on 3+ losses and higher mastery: 0.562
- blue: weaker draft, more players on 3+ losses: 0.393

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
  "mastery_w_by_lifetime_games": {
    "0 games": -0.25,
    "1-4 games": -0.1,
    "5-19 games": -0.03,
    "20+ games": 0.0
  },
  "skill_correlation_filtered_vs_true": 0.7306023435531069,
  "skill_correlation_without_lp": 0.7298263914924612,
  "mean_p_tilted_when_truly_tilted": 0.10525670068236895,
  "mean_p_tilted_when_not_tilted": 0.052555122212311414
}
```
