# Results

## Data

- games: 190861
- players: 76572
- champions: 173
- days covered: 82.61
- blue win rate: 0.4723
- games per player median: 3
- games per player p90: 66
- games per player max: 998
- players with 20 games or more: 16652
- slots with a previous game: 0.9599
- slots after a break over 2h: 0.4207
- slots after 0 1 2 3plus losses: 0.5041, 0.2556, 0.1236, 0.1167
- slots first game on the champion: 0.2271
- slots with rank lp: 0.01331
- slots with a complete history: 0.2144
- matches stored: 193131
- remakes excluded: 2150
- population players: 11858
- population players synced: 1446
- ladder snapshot days: 4
- first ladder snapshot: 2026-11-28

Split in time order: warm-up 57258, training 95430, test 38173 games. The three chains are learned on the warm-up and training games, the match network on the training games, and everything is evaluated on the test games.

## S: skill (TrueSkill state space model)

- S(i,n) = A_s S(i,n-1) + noise(Q_s), S(i,1) ~ N(0, Sigma0); P(Y=1) = sigmoid(S_blue - S_red)
- A_s = 0.9779, Q_s = 0.000977, Sigma0 = 0.0381
- EM: 3 restarts, final log-likelihood -105583.7, -105683.2, -105594.9 (iterations 38, 61, 100)
- Check: rank correlation between the skill before the game and the LP, 0.258 on 25396 slots

## Z: form (hidden Markov model)

- pi_z (start of a session: first game or more than 2 hours since the last one): normal 0.659, tilted 0.341
- A_z: P(tilted | normal before) = 0.332, P(tilted | tilted before) = 0.392
- EM: 5 restarts, final log-likelihood -4390958.4, -4391095.4, -4391123.0, -4391045.5, -4391043.9 (iterations 58, 50, 74, 137, 64)
- P(tilted) before a game (forward): mean 0.348, 5th to 95th percentile 0.335 to 0.381

| Emission | Level | P(level / normal) | P(level / tilted) |
|---|---|---|---|
| gold | low | 0.218 | 0.549 |
| gold | middle | 0.348 | 0.305 |
| gold | high | 0.434 | 0.145 |
| result | loss | 0.510 | 0.480 |
| result | win | 0.490 | 0.520 |
| deaths | low | 0.457 | 0.102 |
| deaths | middle | 0.358 | 0.287 |
| deaths | high | 0.185 | 0.612 |

Viterbi decoding: share of slots decoded tilted 0.3115, episodes 459729, mean episode length 1.293

## M: champion mastery (state space model)

- Hidden M(i,c,n) = lifetime games of player i on champion c before game n; at each game on the champion M(n+1) = A_m M(n) + b_m + noise(Q_m)
- Observation: mastery points at a snapshot taken before game n = C_m M(i,c,n) + noise(R_m), so C_m is the number of mastery points per game
- A_m = 1.0000, b_m = 1.000, C_m = 1128.5, Q_m = 0.0000, R_m = 4.445e+06 (sd 2108 points), mu0 = 0.00, Sigma0 = 90111.9 (sd 300.2 games)
- Learned on 1434 players with a complete history (55234 snapshots)
- EM: 3 restarts, final log-likelihood -720494.6, -726604.6, -729218.1 (iterations 301, 301, 301)
- Direct calibration for comparison: 1131 points per game on 13299 player-champion pairs (580 players)

## Match network (P, T, Y)

Validation log-loss (last 20% of the training games) of the candidate functions:

- P linear, Y logistic: 0.6769
- P linear, Y random forest: 0.6781
- P mastery bins, Y logistic: 0.6766
- P mastery bins, Y random forest: 0.6805

Selected: Full model, P mastery bins, Y logistic.

Weights of the linear model (P = w_S S + w_Z P(tilted) + w_M M, T = sum over the team, Y = sigmoid(w_D D + T_blue - T_red + blue side)):

- D: 0.6770
- S: 1.0901
- M: 0.0447
- Z: -0.4379
- blue side: -0.0017
- One player surely tilted instead of surely normal: -10.77 win probability points (compare with the spread of P(tilted) above)

Mastery effect (P with mastery bins), reference: 100+ games:

| Lifetime games on the champion | Logit | Win probability points |
|---|---|---|
| 0 games | -0.278 | -6.90 |
| 1-4 games | -0.193 | -4.80 |
| 5-19 games | -0.120 | -2.99 |
| 20-99 games | -0.059 | -1.48 |

## Prediction of the test games

| Model | Log-loss | Accuracy | Brier | AUC |
|---|---|---|---|---|
| TrueSkill alone (no draft) | 0.6909 | 0.5254 | 0.2489 | 0.5340 |
| D only | 0.6877 | 0.5441 | 0.2473 | 0.5529 |
| D + S | 0.6859 | 0.5474 | 0.2464 | 0.5622 |
| D + S + M | 0.6789 | 0.5660 | 0.2430 | 0.5916 |
| D + S + M + Z | 0.6789 | 0.5656 | 0.2430 | 0.5916 |
| D + S + A (computed mastery, no SSM) | 0.6789 | 0.5658 | 0.2430 | 0.5916 |
| D + S + M + Z (placebo order) | 0.6789 | 0.5652 | 0.2429 | 0.5917 |
| Full model, P linear, Y logistic | 0.6789 | 0.5656 | 0.2430 | 0.5916 |
| Full model, P linear, Y random forest | 0.6794 | 0.5650 | 0.2432 | 0.5897 |
| Full model, P mastery bins, Y logistic | 0.6789 | 0.5652 | 0.2430 | 0.5908 |
| Full model, P mastery bins, Y random forest | 0.6826 | 0.5585 | 0.2448 | 0.5783 |

Log-loss gain (positive = better), paired bootstrap 95% interval:

| Comparison | Gain | Interval |
|---|---|---|
| D + S vs D only | 0.0018 | [0.0013, 0.0024] |
| D + S + M vs D + S | 0.0070 | [0.0056, 0.0083] |
| D + S + M + Z vs D + S + M | 0.0000 | [-0.0001, 0.0001] |
| SSM mastery M vs computed mastery A | -0.0000 | [-0.0000, 0.0000] |
| Real order vs placebo order | -0.0000 | [-0.0002, 0.0001] |
| Selected model vs D only | 0.0088 | [0.0074, 0.0101] |

Gain over the draft alone:

| Comparison | Gain | Interval |
|---|---|---|
| TrueSkill alone (no draft) | -0.0032 | [-0.0045, -0.0019] |
| D + S | 0.0018 | [0.0013, 0.0024] |
| D + S + M | 0.0088 | [0.0074, 0.0102] |
| D + S + M + Z | 0.0088 | [0.0074, 0.0102] |
| D + S + A (computed mastery, no SSM) | 0.0088 | [0.0074, 0.0102] |
| D + S + M + Z (placebo order) | 0.0089 | [0.0074, 0.0102] |
| Full model, P linear, Y logistic | 0.0088 | [0.0074, 0.0102] |
| Full model, P linear, Y random forest | 0.0083 | [0.0072, 0.0094] |
| Full model, P mastery bins, Y logistic | 0.0088 | [0.0074, 0.0101] |
| Full model, P mastery bins, Y random forest | 0.0051 | [0.0043, 0.0059] |

## Form and losing streaks (test games)

| Losses in a row | n | Observed win rate | Without Z | With Z | Mean P(tilted) |
|---|---|---|---|---|---|
| 0 | 190252 | 0.505 | 0.503 | 0.503 | 0.349 |
| 1 | 94739 | 0.496 | 0.499 | 0.499 | 0.348 |
| 2 | 47046 | 0.497 | 0.498 | 0.498 | 0.348 |
| 3+ | 46374 | 0.493 | 0.494 | 0.494 | 0.348 |

## Experiment 1: accuracy of each network

The chains are learned once. For each combination, the player function (P mastery bins) and the Y function are fitted again on the training games, then evaluated on the test games. Interval: bootstrap over the test games; gain: paired with the draft alone, same Y function.

| Network | Y function | Accuracy | 95% interval | Gain vs draft | 95% interval | Log-loss | AUC |
|---|---|---|---|---|---|---|---|
| draft | logistic | 0.5441 | [0.5390, 0.5496] | +0.0000 | [+0.0000, +0.0000] | 0.6877 | 0.5529 |
| draft + skill | logistic | 0.5474 | [0.5429, 0.5524] | +0.0033 | [-0.0004, +0.0071] | 0.6859 | 0.5622 |
| draft + form | logistic | 0.5444 | [0.5398, 0.5496] | +0.0003 | [-0.0008, +0.0015] | 0.6877 | 0.5529 |
| draft + mastery | logistic | 0.5627 | [0.5581, 0.5678] | +0.0186 | [+0.0138, +0.0239] | 0.6817 | 0.5812 |
| draft + skill + form | logistic | 0.5494 | [0.5448, 0.5543] | +0.0053 | [+0.0017, +0.0091] | 0.6859 | 0.5622 |
| draft + skill + mastery | logistic | 0.5648 | [0.5602, 0.5698] | +0.0207 | [+0.0157, +0.0258] | 0.6790 | 0.5907 |
| draft + form + mastery | logistic | 0.5626 | [0.5580, 0.5680] | +0.0186 | [+0.0134, +0.0238] | 0.6817 | 0.5813 |
| draft + skill + form + mastery | logistic | 0.5652 | [0.5605, 0.5704] | +0.0211 | [+0.0161, +0.0263] | 0.6789 | 0.5908 |
| draft | random forest | 0.5375 | [0.5326, 0.5425] | +0.0000 | [+0.0000, +0.0000] | 0.6899 | 0.5451 |
| draft + skill | random forest | 0.5448 | [0.5401, 0.5501] | +0.0072 | [+0.0027, +0.0116] | 0.6868 | 0.5575 |
| draft + form | random forest | 0.5427 | [0.5378, 0.5482] | +0.0052 | [+0.0004, +0.0095] | 0.6881 | 0.5524 |
| draft + mastery | random forest | 0.5561 | [0.5514, 0.5609] | +0.0186 | [+0.0136, +0.0232] | 0.6837 | 0.5738 |
| draft + skill + form | random forest | 0.5488 | [0.5439, 0.5540] | +0.0112 | [+0.0067, +0.0162] | 0.6864 | 0.5608 |
| draft + skill + mastery | random forest | 0.5586 | [0.5537, 0.5638] | +0.0211 | [+0.0160, +0.0256] | 0.6825 | 0.5784 |
| draft + form + mastery | random forest | 0.5548 | [0.5499, 0.5597] | +0.0173 | [+0.0121, +0.0216] | 0.6840 | 0.5729 |
| draft + skill + form + mastery | random forest | 0.5585 | [0.5539, 0.5634] | +0.0210 | [+0.0161, +0.0258] | 0.6826 | 0.5783 |

What each part brings to the full network (logistic Y), measured two ways: removed and the network fitted again (the rows above), or kept in the fitted network with its values shuffled between the test matches (permutation, no refit).

| Part | Accuracy drop, refit | Accuracy drop, permutation | Log-loss increase, refit | Log-loss increase, permutation |
|---|---|---|---|---|
| skill | +0.0026 | +0.0075 | +0.0028 | +0.0050 |
| form | +0.0004 | +0.0000 | +0.0000 | +0.0001 |
| mastery | +0.0158 | +0.0319 | +0.0069 | +0.0154 |

## Experiment 2: form and player function

Player function P = w_S S + w_Z Z + w_M M (P mastery bins, Y logistic) of 2000 player states drawn from the test games (skill and mastery inferred by the filters from the real observation sequences), with Z set to 0 (normal) then 1 (tilted). Interval: 200 refits of the match network on bootstrap samples of the training games. Team win probability points: one player of an otherwise even match goes from normal to tilted. The forward P(tilted) of the data stays between its 5th and 95th percentile, so the last column is the change the data can actually produce.

| Form | P normal | P tilted | Difference | Team win probability points | Realistic change (points) |
|---|---|---|---|---|---|
| form HMM | -0.083 [-0.090, -0.074] | -0.544 [-0.893, -0.281] | -0.461 [-0.813, -0.204] | -11.32 [-19.28, -5.08] | -0.53 [-0.94, -0.24] |
| placebo order | -0.082 [-0.090, -0.075] | -0.388 [-0.547, -0.259] | -0.306 [-0.460, -0.180] | -7.58 [-11.31, -4.50] | -0.75 [-1.14, -0.45] |

Real matches: in each of the 38173 test matches, one player drawn at random goes from Z = 0 to Z = 1 (or from the 5th to the 95th percentile of P(tilted)); mean change of the win probability of their team, in points, the rest of the match unchanged.

| Form | Z from 0 to 1 | 5th to 95th percentile |
|---|---|---|
| form HMM | -11.11 [-19.39, -4.94] | -0.52 [-0.91, -0.23] |
| placebo order | -7.39 [-11.11, -4.36] | -0.73 [-1.10, -0.43] |

## Experiment 3: champion mastery and win probability

500 mirrored matches built from test games (same draft, so D = 0; same skill and form for the blue and red player of each role). Every red player has 27 games on their champion (the median of the test games); k blue players have x games, the other blue players 27. Interval: 200 bootstrap refits.

P mastery bins, Y logistic: P(blue wins) in %

| Blue players varied | x = 0 | x = 5 | x = 20 | x = 100 | x = 200 |
|---|---|---|---|---|---|
| 1 | 44.6 [44.1, 45.0] | 48.5 [48.0, 48.9] | 50.0 [49.7, 50.4] | 51.5 [51.0, 52.0] | 51.5 [51.0, 52.0] |
| 2 | 39.2 [38.6, 39.9] | 47.0 [46.3, 47.7] | 50.0 [49.7, 50.4] | 53.0 [52.2, 53.6] | 53.0 [52.2, 53.6] |
| 3 | 34.2 [33.2, 35.1] | 45.5 [44.6, 46.4] | 50.0 [49.7, 50.4] | 54.4 [53.3, 55.3] | 54.4 [53.3, 55.3] |
| 4 | 29.4 [28.3, 30.5] | 44.0 [42.8, 45.1] | 50.0 [49.7, 50.4] | 55.9 [54.4, 57.0] | 55.9 [54.4, 57.0] |
| 5 | 25.1 [23.8, 26.3] | 42.5 [41.0, 43.9] | 50.0 [49.7, 50.4] | 57.3 [55.4, 58.7] | 57.3 [55.4, 58.7] |

Same curves with the red team varied instead: largest difference 0.00 points (the blue side term).

P linear, Y logistic: P(blue wins) in %

| Blue players varied | x = 0 | x = 5 | x = 20 | x = 100 | x = 200 |
|---|---|---|---|---|---|
| 1 | 46.2 [45.9, 46.6] | 48.2 [47.9, 48.6] | 49.6 [49.3, 50.0] | 51.4 [51.0, 51.8] | 52.2 [51.8, 52.6] |
| 2 | 42.6 [42.1, 43.0] | 46.5 [46.2, 46.9] | 49.3 [49.0, 49.7] | 52.8 [52.4, 53.3] | 54.4 [53.9, 54.8] |
| 3 | 39.0 [38.4, 39.5] | 44.8 [44.4, 45.2] | 49.0 [48.7, 49.4] | 54.3 [53.8, 54.7] | 56.5 [56.0, 57.1] |
| 4 | 35.5 [34.8, 36.2] | 43.1 [42.7, 43.6] | 48.7 [48.4, 49.0] | 55.7 [55.2, 56.2] | 58.7 [58.1, 59.3] |
| 5 | 32.1 [31.4, 33.0] | 41.4 [40.9, 41.9] | 48.3 [48.0, 48.7] | 57.1 [56.5, 57.6] | 60.8 [60.1, 61.5] |

Same curves with the red team varied instead: largest difference 0.08 points (the blue side term).


## Form HMM: does Delta help, shared or per-player parameters

Each variant is learned on the warm-up and training games. Next game: log-likelihood of the gold, result and deaths levels of the next game given the previous games (forward algorithm), minus the same without hidden state (each emission drawn from its frequency), in thousandths of a nat per game, on the test games of the players with a complete history (106206 games, 1439 players, intervals: bootstrap over the players). Match: log-loss gain of D + S + M + Z over D + S + M.

| Variant | Next game (1e-3 nat) | Match log-loss gain | P(tilted) 5th to 95th percentile |
|---|---|---|---|
| no Delta | +15.88 [+14.55, +17.28] | 0.0001 [-0.0000, 0.0002] | 0.664 to 0.685 |
| Delta | +16.25 [+14.88, +17.69] | 0.0000 [-0.0001, 0.0001] | 0.335 to 0.381 |
| Delta + previous result | +16.28 [+14.93, +17.72] | 0.0001 [-0.0001, 0.0002] | 0.432 to 0.480 |
| Delta + previous result + gap | +16.29 [+14.93, +17.75] | 0.0001 [-0.0001, 0.0002] | 0.354 to 0.402 |

Transitions of 'Delta + previous result' inside a session:

| Previous game | P(tilted / normal before) | P(tilted / tilted before) |
|---|---|---|
| after a loss | 0.431 | 0.497 |
| after a win | 0.422 | 0.484 |

Transitions of 'Delta + previous result + gap' inside a session:

| Previous game | P(tilted / normal before) | P(tilted / tilted before) |
|---|---|---|
| after a loss, gap under 1 h | 0.355 | 0.421 |
| after a loss, gap 1 to 2 h | 0.366 | 0.412 |
| after a win, gap under 1 h | 0.347 | 0.411 |
| after a win, gap 1 to 2 h | 0.351 | 0.399 |

Per-player parameters ('Delta' variant): Baum-Welch on the training games of each of the 1427 players with at least 30 of them, started from the shared parameters; the prior adds the shared parameters as pseudo-counts. Gain of the next game log-likelihood over the shared parameters, thousandths of a nat per game:

- own parameters: -22.54 [-26.44, -18.91]
- own parameters, prior of strength 10: -4.80 [-7.12, -2.27]
- own parameters, prior of strength 50: +4.00 [+2.51, +5.65]
- own parameters, prior of strength 200: +5.05 [+4.21, +6.02]
