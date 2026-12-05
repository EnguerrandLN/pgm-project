# Results

## Data

- games: 234749
- players: 90691
- champions: 173
- days covered: 83.58
- blue win rate: 0.473
- games per player median: 3
- games per player p90: 69
- games per player max: 1025
- players with 20 games or more: 20302
- slots with a previous game: 0.9614
- slots after a break over 2h: 0.4135
- slots after 0 1 2 3plus losses: 0.504, 0.2553, 0.1235, 0.1172
- slots first game on the champion: 0.2233
- slots with rank lp: 0.01783
- slots with a complete history: 0.2334
- matches stored: 237573
- remakes excluded: 2701
- population players: 12106
- population players synced: 1977
- ladder snapshot days: 5
- first ladder snapshot: 2026-11-28

Split in time order: warm-up 70424, training 117375, test 46950 games. The three chains are learned on the warm-up and training games, the match network on the training games, and everything is evaluated on the test games.

## S: skill (TrueSkill state space model)

- S(i,n) = A_s S(i,n-1) + noise(Q_s), S(i,1) ~ N(0, Sigma0); P(Y=1) = sigmoid(S_blue - S_red)
- A_s = 0.9782, Q_s = 0.000978, Sigma0 = 0.0383
- EM: 3 restarts, final log-likelihood -129844.1, -129964.6, -129854.0 (iterations 37, 58, 100)
- Check: rank correlation between the skill before the game and the LP, 0.264 on 41864 slots

## Z: form (hidden Markov model)

- pi_z (start of a session: first game or more than 2 hours since the last one): normal 0.659, tilted 0.341
- A_z: P(tilted | normal before) = 0.333, P(tilted | tilted before) = 0.395
- EM: 5 restarts, final log-likelihood -5400694.5, -5400883.0, -5400921.5, -5400816.5, -5400808.4 (iterations 58, 51, 73, 136, 65)
- P(tilted) before a game (forward): mean 0.348, 5th to 95th percentile 0.335 to 0.383

| Emission | Level | P(level / normal) | P(level / tilted) |
|---|---|---|---|
| gold | low | 0.218 | 0.549 |
| gold | middle | 0.348 | 0.306 |
| gold | high | 0.434 | 0.145 |
| result | loss | 0.511 | 0.480 |
| result | win | 0.489 | 0.520 |
| deaths | low | 0.457 | 0.102 |
| deaths | middle | 0.358 | 0.287 |
| deaths | high | 0.185 | 0.611 |

Viterbi decoding: share of slots decoded tilted 0.3116, episodes 563043, mean episode length 1.299

## M: champion mastery (state space model)

- Hidden M(i,c,n) = lifetime games of player i on champion c before game n; at each game on the champion M(n+1) = A_m M(n) + b_m + noise(Q_m)
- Observation: mastery points at a snapshot taken before game n = C_m M(i,c,n) + noise(R_m), so C_m is the number of mastery points per game
- A_m = 1.0000, b_m = 1.000, C_m = 1250.5, Q_m = 0.0000, R_m = 1e+06 (sd 1000 points), mu0 = 0.00, Sigma0 = 70772.5 (sd 266.0 games)
- Learned on 746 players with a complete history (21645 snapshots)
- EM: 3 restarts, final log-likelihood -306053.3, -306155.1, -305926.9 (iterations 5, 5, 5)

## Match network (P, T, Y)

Validation log-loss (last 20% of the training games) of the candidate functions:

- P linear, Y logistic: 0.6763
- P linear, Y random forest: 0.6770
- P mastery bins, Y logistic: 0.6760
- P mastery bins, Y random forest: 0.6798

Selected: Full model, P mastery bins, Y logistic.

Weights of the linear model (P = w_S S + w_Z P(tilted) + w_M M, T = sum over the team, Y = sigmoid(w_D D + T_blue - T_red + blue side)):

- D: 0.6902
- S: 1.0877
- M: 0.0477
- Z: -0.3841
- blue side: 0.0045
- One player surely tilted instead of surely normal: -9.49 win probability points (compare with the spread of P(tilted) above)

Mastery effect (P with mastery bins), reference: 100+ games:

| Lifetime games on the champion | Logit | Win probability points |
|---|---|---|
| 0 games | -0.291 | -7.22 |
| 1-4 games | -0.203 | -5.05 |
| 5-19 games | -0.126 | -3.14 |
| 20-99 games | -0.067 | -1.67 |

## Prediction of the test games

| Model | Log-loss | Accuracy | Brier | AUC |
|---|---|---|---|---|
| TrueSkill alone (no draft) | 0.6907 | 0.5273 | 0.2488 | 0.5358 |
| D only | 0.6874 | 0.5420 | 0.2471 | 0.5535 |
| D + S | 0.6854 | 0.5504 | 0.2461 | 0.5641 |
| D + S + M | 0.6781 | 0.5705 | 0.2426 | 0.5943 |
| D + S + M + Z | 0.6781 | 0.5708 | 0.2425 | 0.5944 |
| D + S + A (computed mastery, no SSM) | 0.6773 | 0.5701 | 0.2422 | 0.5967 |
| D + S + M + Z (placebo order) | 0.6780 | 0.5715 | 0.2425 | 0.5946 |
| Full model, P linear, Y logistic | 0.6781 | 0.5708 | 0.2425 | 0.5944 |
| Full model, P linear, Y random forest | 0.6784 | 0.5695 | 0.2427 | 0.5931 |
| Full model, P mastery bins, Y logistic | 0.6778 | 0.5686 | 0.2424 | 0.5943 |
| Full model, P mastery bins, Y random forest | 0.6814 | 0.5621 | 0.2442 | 0.5829 |

Log-loss gain (positive = better), paired bootstrap 95% interval:

| Comparison | Gain | Interval |
|---|---|---|
| D + S vs D only | 0.0020 | [0.0015, 0.0026] |
| D + S + M vs D + S | 0.0073 | [0.0061, 0.0086] |
| D + S + M + Z vs D + S + M | 0.0000 | [-0.0000, 0.0001] |
| SSM mastery M vs computed mastery A | -0.0008 | [-0.0016, -0.0001] |
| Real order vs placebo order | -0.0001 | [-0.0003, 0.0001] |
| Selected model vs D only | 0.0096 | [0.0083, 0.0109] |

Gain over the draft alone:

| Comparison | Gain | Interval |
|---|---|---|
| TrueSkill alone (no draft) | -0.0033 | [-0.0044, -0.0022] |
| D + S | 0.0020 | [0.0015, 0.0026] |
| D + S + M | 0.0093 | [0.0080, 0.0107] |
| D + S + M + Z | 0.0093 | [0.0080, 0.0107] |
| D + S + A (computed mastery, no SSM) | 0.0101 | [0.0089, 0.0114] |
| D + S + M + Z (placebo order) | 0.0094 | [0.0080, 0.0108] |
| Full model, P linear, Y logistic | 0.0093 | [0.0080, 0.0107] |
| Full model, P linear, Y random forest | 0.0090 | [0.0080, 0.0100] |
| Full model, P mastery bins, Y logistic | 0.0096 | [0.0083, 0.0109] |
| Full model, P mastery bins, Y random forest | 0.0060 | [0.0052, 0.0067] |

## Selection check

The tracked players are those of the Master+ ladder at the end of the period, so they won more than the others. Two indicators absorb this selection: tracked (the player is in the ladder at a snapshot) and complete (their history is complete at that game). They are known only after the period, so they are not inputs of the graph; they only check how much of each gain is selection. The two indicators alone add 0.0124 [0.0113, 0.0136] to the draft.

| Part added | Gain without the indicators | Gain with the indicators |
|---|---|---|
| skill (to D) | 0.0020 [0.0015, 0.0026] | 0.0014 [0.0010, 0.0019] |
| mastery (to D + S) | 0.0073 [0.0061, 0.0086] | 0.0029 [0.0021, 0.0037] |
| form (to D + S + M) | 0.0000 [-0.0000, 0.0001] | 0.0001 [-0.0000, 0.0002] |

## Form and losing streaks (test games)

| Losses in a row | n | Observed win rate | Without Z | With Z | Mean P(tilted) |
|---|---|---|---|---|---|
| 0 | 234148 | 0.505 | 0.503 | 0.503 | 0.349 |
| 1 | 116487 | 0.497 | 0.500 | 0.500 | 0.349 |
| 2 | 58062 | 0.495 | 0.497 | 0.498 | 0.349 |
| 3+ | 57143 | 0.494 | 0.493 | 0.493 | 0.348 |

## Success rate by confidence (test games)

Test games grouped by the probability given to the favourite; how often the favourite won.

| Probability of the favourite | Games | Mean prediction | Favourite won | 95% interval |
|---|---|---|---|---|
| 50 to 51% | 4072 | 50.5% | 49.6% | [48.1, 51.2] |
| 51 to 52% | 4017 | 51.5% | 52.3% | [50.8, 53.8] |
| 52 to 53% | 3878 | 52.5% | 51.0% | [49.4, 52.6] |
| 53 to 54% | 3859 | 53.5% | 53.6% | [52.1, 55.2] |
| 54 to 55% | 3644 | 54.5% | 53.2% | [51.6, 54.8] |
| 55 to 56% | 3417 | 55.5% | 54.6% | [53.0, 56.3] |
| 56 to 57% | 3258 | 56.5% | 56.2% | [54.5, 57.9] |
| 57 to 58% | 3059 | 57.5% | 57.4% | [55.7, 59.2] |
| 58 to 59% | 2725 | 58.5% | 59.3% | [57.4, 61.1] |
| 59 to 60% | 2497 | 59.5% | 60.9% | [59.0, 62.8] |
| 60 to 61% | 2087 | 60.5% | 60.3% | [58.2, 62.4] |
| 61 to 62% | 1895 | 61.5% | 61.5% | [59.3, 63.6] |
| 62 to 63% | 1650 | 62.5% | 58.8% | [56.5, 61.2] |
| 63 to 64% | 1422 | 63.5% | 62.7% | [60.1, 65.1] |
| 64 to 65% | 1103 | 64.5% | 64.3% | [61.4, 67.1] |
| 65 to 66% | 993 | 65.5% | 66.1% | [63.1, 68.9] |
| 66 to 67% | 835 | 66.5% | 68.5% | [65.3, 71.6] |
| 67 to 68% | 638 | 67.5% | 69.6% | [65.9, 73.0] |
| 68 to 69% | 509 | 68.5% | 67.6% | [63.4, 71.5] |
| 69 to 70% | 391 | 69.5% | 69.6% | [64.8, 73.9] |
| 70 to 71% | 305 | 70.5% | 70.5% | [65.1, 75.3] |
| 71 to 72% | 197 | 71.5% | 67.0% | [60.2, 73.2] |
| 72 to 73% | 158 | 72.5% | 73.4% | [66.0, 79.7] |
| 73% or more | 341 | 75.2% | 72.7% | [67.8, 77.2] |

## Experiment 1: accuracy of each network

The chains are learned once. For each combination, the player function (P mastery bins) and the Y function are fitted again on the training games, then evaluated on the test games. Interval: bootstrap over the test games; gain: paired with the draft alone, same Y function.

| Network | Y function | Accuracy | 95% interval | Gain vs draft | 95% interval | Log-loss | AUC |
|---|---|---|---|---|---|---|---|
| draft | logistic | 0.5420 | [0.5373, 0.5466] | +0.0000 | [+0.0000, +0.0000] | 0.6874 | 0.5535 |
| draft + skill | logistic | 0.5504 | [0.5456, 0.5546] | +0.0083 | [+0.0045, +0.0117] | 0.6854 | 0.5641 |
| draft + form | logistic | 0.5427 | [0.5381, 0.5471] | +0.0007 | [-0.0003, +0.0017] | 0.6874 | 0.5535 |
| draft + mastery | logistic | 0.5642 | [0.5596, 0.5688] | +0.0221 | [+0.0178, +0.0266] | 0.6807 | 0.5843 |
| draft + skill + form | logistic | 0.5506 | [0.5459, 0.5548] | +0.0085 | [+0.0049, +0.0119] | 0.6854 | 0.5642 |
| draft + skill + mastery | logistic | 0.5698 | [0.5650, 0.5743] | +0.0278 | [+0.0234, +0.0326] | 0.6778 | 0.5942 |
| draft + form + mastery | logistic | 0.5644 | [0.5601, 0.5692] | +0.0224 | [+0.0180, +0.0270] | 0.6807 | 0.5845 |
| draft + skill + form + mastery | logistic | 0.5686 | [0.5638, 0.5731] | +0.0265 | [+0.0220, +0.0314] | 0.6778 | 0.5943 |
| draft | random forest | 0.5353 | [0.5306, 0.5398] | +0.0000 | [+0.0000, +0.0000] | 0.6897 | 0.5441 |
| draft + skill | random forest | 0.5459 | [0.5413, 0.5502] | +0.0106 | [+0.0061, +0.0148] | 0.6864 | 0.5591 |
| draft + form | random forest | 0.5417 | [0.5370, 0.5462] | +0.0063 | [+0.0022, +0.0102] | 0.6876 | 0.5529 |
| draft + mastery | random forest | 0.5574 | [0.5530, 0.5622] | +0.0221 | [+0.0176, +0.0265] | 0.6829 | 0.5763 |
| draft + skill + form | random forest | 0.5472 | [0.5427, 0.5514] | +0.0119 | [+0.0077, +0.0161] | 0.6859 | 0.5619 |
| draft + skill + mastery | random forest | 0.5628 | [0.5581, 0.5672] | +0.0275 | [+0.0231, +0.0322] | 0.6812 | 0.5834 |
| draft + form + mastery | random forest | 0.5585 | [0.5538, 0.5630] | +0.0232 | [+0.0186, +0.0275] | 0.6830 | 0.5763 |
| draft + skill + form + mastery | random forest | 0.5621 | [0.5573, 0.5665] | +0.0268 | [+0.0220, +0.0313] | 0.6814 | 0.5829 |

What each part brings to the full network (logistic Y), measured two ways: removed and the network fitted again (the rows above), or kept in the fitted network with its values shuffled between the test matches (permutation, no refit).

| Part | Accuracy drop, refit | Accuracy drop, permutation | Log-loss increase, refit | Log-loss increase, permutation |
|---|---|---|---|---|
| skill | +0.0042 | +0.0096 | +0.0029 | +0.0055 |
| form | -0.0013 | -0.0008 | +0.0000 | +0.0001 |
| mastery | +0.0180 | +0.0331 | +0.0076 | +0.0163 |

## Experiment 2: form and player function

Player function P = w_S S + w_Z Z + w_M M (P mastery bins, Y logistic) of 2000 player states drawn from the test games (skill and mastery inferred by the filters from the real observation sequences), with Z set to 0 (normal) then 1 (tilted). Interval: 200 refits of the match network on bootstrap samples of the training games. Team win probability points: one player of an otherwise even match goes from normal to tilted. The forward P(tilted) of the data stays between its 5th and 95th percentile, so the last column is the change the data can actually produce.

| Form | P normal | P tilted | Difference | Team win probability points | Realistic change (points) |
|---|---|---|---|---|---|
| form HMM | -0.086 [-0.095, -0.079] | -0.496 [-0.776, -0.263] | -0.410 [-0.689, -0.180] | -10.11 [-16.58, -4.50] | -0.49 [-0.83, -0.22] |
| placebo order | -0.086 [-0.093, -0.079] | -0.422 [-0.543, -0.274] | -0.336 [-0.456, -0.188] | -8.31 [-11.22, -4.68] | -0.81 [-1.10, -0.45] |

Real matches: in each of the 46950 test matches, one player drawn at random goes from Z = 0 to Z = 1 (or from the 5th to the 95th percentile of P(tilted)); mean change of the win probability of their team, in points, the rest of the match unchanged.

| Form | Team win probability, Z = 0 (%) | Team win probability, Z = 1 (%) | Z from 0 to 1 | 5th to 95th percentile |
|---|---|---|---|---|
| form HMM | 53.47 [51.53, 55.80] | 43.58 [39.31, 47.17] | -9.89 [-16.49, -4.36] | -0.48 [-0.80, -0.21] |
| placebo order | 54.92 [52.77, 56.68] | 46.82 [45.67, 48.22] | -8.10 [-11.01, -4.54] | -0.78 [-1.07, -0.44] |

## Experiment 3: champion mastery and win probability

500 mirrored matches built from test games (same draft, so D = 0; same skill and form for the blue and red player of each role). Every red player has 26 games on their champion (the median of the test games); k blue players have x games, the other blue players 26. Interval: 200 bootstrap refits.

P mastery bins, Y logistic: P(blue wins) in %

| Blue players varied | x = 0 | x = 5 | x = 20 | x = 100 | x = 200 |
|---|---|---|---|---|---|
| 1 | 44.6 [44.1, 45.0] | 48.7 [48.3, 49.1] | 50.1 [49.8, 50.5] | 51.8 [51.3, 52.3] | 51.8 [51.3, 52.3] |
| 2 | 39.1 [38.5, 39.8] | 47.2 [46.7, 47.7] | 50.1 [49.8, 50.5] | 53.5 [52.7, 54.1] | 53.5 [52.7, 54.1] |
| 3 | 33.9 [33.1, 34.9] | 45.7 [45.0, 46.5] | 50.1 [49.8, 50.5] | 55.1 [54.1, 56.0] | 55.1 [54.1, 56.0] |
| 4 | 29.1 [28.0, 30.2] | 44.3 [43.3, 45.3] | 50.1 [49.8, 50.5] | 56.8 [55.5, 58.0] | 56.8 [55.5, 58.0] |
| 5 | 24.7 [23.5, 25.9] | 42.8 [41.5, 44.0] | 50.1 [49.8, 50.5] | 58.4 [56.9, 59.9] | 58.4 [56.9, 59.9] |

Same curves with the red team varied instead: largest difference 0.27 points (the blue side term).

P linear, Y logistic: P(blue wins) in %

| Blue players varied | x = 0 | x = 5 | x = 20 | x = 100 | x = 200 |
|---|---|---|---|---|---|
| 1 | 46.2 [45.8, 46.5] | 48.3 [48.0, 48.7] | 49.8 [49.4, 50.2] | 51.7 [51.3, 52.1] | 52.5 [52.1, 52.9] |
| 2 | 42.3 [41.8, 42.7] | 46.5 [46.2, 46.9] | 49.5 [49.2, 49.9] | 53.3 [52.9, 53.6] | 54.9 [54.5, 55.3] |
| 3 | 38.5 [37.9, 39.0] | 44.7 [44.3, 45.1] | 49.2 [48.9, 49.5] | 54.8 [54.4, 55.2] | 57.2 [56.8, 57.7] |
| 4 | 34.9 [34.1, 35.5] | 43.0 [42.5, 43.4] | 48.9 [48.6, 49.2] | 56.4 [55.9, 56.8] | 59.6 [59.0, 60.1] |
| 5 | 31.4 [30.5, 32.1] | 41.2 [40.7, 41.6] | 48.6 [48.3, 48.9] | 57.9 [57.4, 58.4] | 61.9 [61.2, 62.5] |

Same curves with the red team varied instead: largest difference 0.23 points (the blue side term).


## Form HMM: does Delta help, shared or per-player parameters

Each variant is learned on the warm-up and training games. Next game: log-likelihood of the gold, result and deaths levels of the next game given the previous games (forward algorithm), minus the same without hidden state (each emission drawn from its frequency), in thousandths of a nat per game, on the test games of the players with a complete history (143576 games, 1964 players, intervals: bootstrap over the players). Match: log-loss gain of D + S + M + Z over D + S + M.

| Variant | Next game (1e-3 nat) | Match log-loss gain | P(tilted) 5th to 95th percentile |
|---|---|---|---|
| no Delta | +16.32 [+15.05, +17.48] | 0.0001 [-0.0000, 0.0003] | 0.663 to 0.686 |
| Delta | +16.69 [+15.40, +17.85] | 0.0000 [-0.0000, 0.0001] | 0.335 to 0.383 |
| Delta + previous result | +16.72 [+15.43, +17.88] | 0.0001 [-0.0000, 0.0002] | 0.431 to 0.479 |
| Delta + previous result + gap | +16.74 [+15.43, +17.90] | 0.0001 [-0.0001, 0.0002] | 0.355 to 0.406 |

Transitions of 'Delta + previous result' inside a session:

| Previous game | P(tilted / normal before) | P(tilted / tilted before) |
|---|---|---|
| after a loss | 0.429 | 0.494 |
| after a win | 0.420 | 0.485 |

Transitions of 'Delta + previous result + gap' inside a session:

| Previous game | P(tilted / normal before) | P(tilted / tilted before) |
|---|---|---|
| after a loss, gap under 1 h | 0.355 | 0.423 |
| after a loss, gap 1 to 2 h | 0.363 | 0.405 |
| after a win, gap under 1 h | 0.348 | 0.416 |
| after a win, gap 1 to 2 h | 0.354 | 0.397 |

Per-player parameters ('Delta' variant): Baum-Welch on the training games of each of the 1944 players with at least 30 of them, started from the shared parameters; the prior adds the shared parameters as pseudo-counts. Gain of the next game log-likelihood over the shared parameters, thousandths of a nat per game:

- own parameters: -23.29 [-26.33, -20.36]
- own parameters, prior of strength 10: -5.21 [-7.23, -3.37]
- own parameters, prior of strength 50: +3.52 [+2.26, +4.82]
- own parameters, prior of strength 200: +4.70 [+3.99, +5.43]
