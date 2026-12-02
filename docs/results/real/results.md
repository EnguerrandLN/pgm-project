# Results

## Data

- games: 234734
- players: 90689
- champions: 173
- days covered: 83.58
- blue win rate: 0.4729
- games per player median: 3
- games per player p90: 69
- games per player max: 1025
- players with 20 games or more: 20298
- slots with a previous game: 0.9614
- slots after a break over 2h: 0.4135
- slots after 0 1 2 3plus losses: 0.504, 0.2553, 0.1235, 0.1172
- slots first game on the champion: 0.2233
- slots with rank lp: 0.01783
- slots with a complete history: 0.2335
- matches stored: 237573
- remakes excluded: 2701
- population players: 12106
- population players synced: 1977
- ladder snapshot days: 5
- first ladder snapshot: 2026-11-28

Split in time order: warm-up 70420, training 117367, test 46947 games. The three chains are learned on the warm-up and training games, the match network on the training games, and everything is evaluated on the test games.

## S: skill (TrueSkill state space model)

- S(i,n) = A_s S(i,n-1) + noise(Q_s), S(i,1) ~ N(0, Sigma0); P(Y=1) = sigmoid(S_blue - S_red)
- A_s = 0.9782, Q_s = 0.000978, Sigma0 = 0.0383
- EM: 3 restarts, final log-likelihood -129835.4, -129955.9, -129845.6 (iterations 37, 57, 100)
- Check: rank correlation between the skill before the game and the LP, 0.264 on 41864 slots

## Z: form (hidden Markov model)

- pi_z (start of a session: first game or more than 2 hours since the last one): normal 0.659, tilted 0.341
- A_z: P(tilted | normal before) = 0.333, P(tilted | tilted before) = 0.395
- EM: 5 restarts, final log-likelihood -5400347.9, -5400536.5, -5400575.1, -5400470.1, -5400461.8 (iterations 58, 51, 73, 136, 65)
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

Viterbi decoding: share of slots decoded tilted 0.3116, episodes 563006, mean episode length 1.299

## M: champion mastery (state space model)

- Hidden M(i,c,n) = lifetime games of player i on champion c before game n; at each game on the champion M(n+1) = A_m M(n) + b_m + noise(Q_m)
- Observation: mastery points at a snapshot taken before game n = C_m M(i,c,n) + noise(R_m), so C_m is the number of mastery points per game
- A_m = 1.0000, b_m = 1.000, C_m = 1250.5, Q_m = 0.0000, R_m = 1e+06 (sd 1000 points), mu0 = 0.00, Sigma0 = 70772.5 (sd 266.0 games)
- Learned on 746 players with a complete history (21645 snapshots)
- EM: 3 restarts, final log-likelihood -306053.3, -306155.1, -305926.9 (iterations 5, 5, 5)

## Match network (P, T, Y)

Validation log-loss (last 20% of the training games) of the candidate functions:

- P linear, Y logistic: 0.6763
- P linear, Y random forest: 0.6769
- P mastery bins, Y logistic: 0.6760
- P mastery bins, Y random forest: 0.6800

Selected: Full model, P mastery bins, Y logistic.

Weights of the linear model (P = w_S S + w_Z P(tilted) + w_M M, T = sum over the team, Y = sigmoid(w_D D + T_blue - T_red + blue side)):

- D: 0.6900
- S: 1.0887
- M: 0.0477
- Z: -0.3845
- blue side: 0.0043
- One player surely tilted instead of surely normal: -9.50 win probability points (compare with the spread of P(tilted) above)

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
| TrueSkill alone (no draft) | 0.6907 | 0.5276 | 0.2488 | 0.5358 |
| D only | 0.6874 | 0.5422 | 0.2471 | 0.5536 |
| D + S | 0.6854 | 0.5504 | 0.2461 | 0.5642 |
| D + S + M | 0.6781 | 0.5705 | 0.2426 | 0.5944 |
| D + S + M + Z | 0.6780 | 0.5708 | 0.2425 | 0.5945 |
| D + S + A (computed mastery, no SSM) | 0.6773 | 0.5701 | 0.2422 | 0.5967 |
| D + S + M + Z (placebo order) | 0.6779 | 0.5709 | 0.2425 | 0.5948 |
| Full model, P linear, Y logistic | 0.6780 | 0.5708 | 0.2425 | 0.5945 |
| Full model, P linear, Y random forest | 0.6784 | 0.5697 | 0.2427 | 0.5931 |
| Full model, P mastery bins, Y logistic | 0.6778 | 0.5684 | 0.2424 | 0.5944 |
| Full model, P mastery bins, Y random forest | 0.6813 | 0.5629 | 0.2442 | 0.5832 |

Log-loss gain (positive = better), paired bootstrap 95% interval:

| Comparison | Gain | Interval |
|---|---|---|
| D + S vs D only | 0.0020 | [0.0015, 0.0026] |
| D + S + M vs D + S | 0.0073 | [0.0060, 0.0085] |
| D + S + M + Z vs D + S + M | 0.0000 | [-0.0001, 0.0001] |
| SSM mastery M vs computed mastery A | -0.0008 | [-0.0016, -0.0000] |
| Real order vs placebo order | -0.0001 | [-0.0003, 0.0000] |
| Selected model vs D only | 0.0096 | [0.0083, 0.0108] |

Gain over the draft alone:

| Comparison | Gain | Interval |
|---|---|---|
| TrueSkill alone (no draft) | -0.0033 | [-0.0044, -0.0021] |
| D + S | 0.0020 | [0.0015, 0.0026] |
| D + S + M | 0.0093 | [0.0080, 0.0106] |
| D + S + M + Z | 0.0094 | [0.0080, 0.0106] |
| D + S + A (computed mastery, no SSM) | 0.0101 | [0.0089, 0.0114] |
| D + S + M + Z (placebo order) | 0.0095 | [0.0081, 0.0107] |
| Full model, P linear, Y logistic | 0.0094 | [0.0080, 0.0106] |
| Full model, P linear, Y random forest | 0.0090 | [0.0079, 0.0100] |
| Full model, P mastery bins, Y logistic | 0.0096 | [0.0083, 0.0108] |
| Full model, P mastery bins, Y random forest | 0.0061 | [0.0053, 0.0068] |

## Selection check

The tracked players are those of the Master+ ladder at the end of the period, so they won more than the others. Two indicators absorb this selection: tracked (the player is in the ladder at a snapshot) and complete (their history is complete at that game). They are known only after the period, so they are not inputs of the graph; they only check how much of each gain is selection. The two indicators alone add 0.0124 [0.0113, 0.0136] to the draft.

| Part added | Gain without the indicators | Gain with the indicators |
|---|---|---|
| skill (to D) | 0.0020 [0.0015, 0.0026] | 0.0015 [0.0010, 0.0019] |
| mastery (to D + S) | 0.0073 [0.0060, 0.0085] | 0.0029 [0.0020, 0.0036] |
| form (to D + S + M) | 0.0000 [-0.0001, 0.0001] | 0.0001 [-0.0000, 0.0002] |

## Form and losing streaks (test games)

| Losses in a row | n | Observed win rate | Without Z | With Z | Mean P(tilted) |
|---|---|---|---|---|---|
| 0 | 234134 | 0.505 | 0.503 | 0.503 | 0.349 |
| 1 | 116480 | 0.496 | 0.500 | 0.500 | 0.349 |
| 2 | 58058 | 0.495 | 0.497 | 0.498 | 0.349 |
| 3+ | 57138 | 0.494 | 0.493 | 0.493 | 0.348 |

## Success rate by confidence (test games)

Test games grouped by the probability given to the favourite; how often the favourite won.

| Probability of the favourite | Games | Mean prediction | Favourite won | 95% interval |
|---|---|---|---|---|
| 50 to 51% | 4082 | 50.5% | 49.4% | [47.9, 51.0] |
| 51 to 52% | 4010 | 51.5% | 52.3% | [50.8, 53.9] |
| 52 to 53% | 3879 | 52.5% | 51.1% | [49.5, 52.6] |
| 53 to 54% | 3850 | 53.5% | 53.3% | [51.7, 54.9] |
| 54 to 55% | 3653 | 54.5% | 53.4% | [51.8, 55.0] |
| 55 to 56% | 3410 | 55.5% | 54.9% | [53.2, 56.5] |
| 56 to 57% | 3254 | 56.5% | 56.2% | [54.5, 57.9] |
| 57 to 58% | 3056 | 57.5% | 57.3% | [55.6, 59.1] |
| 58 to 59% | 2737 | 58.5% | 59.2% | [57.3, 61.0] |
| 59 to 60% | 2490 | 59.5% | 60.8% | [58.8, 62.7] |
| 60 to 61% | 2084 | 60.5% | 60.7% | [58.5, 62.7] |
| 61 to 62% | 1901 | 61.5% | 61.2% | [59.0, 63.4] |
| 62 to 63% | 1652 | 62.5% | 59.0% | [56.6, 61.4] |
| 63 to 64% | 1411 | 63.5% | 62.7% | [60.1, 65.1] |
| 64 to 65% | 1116 | 64.5% | 64.2% | [61.4, 67.0] |
| 65 to 66% | 988 | 65.5% | 65.9% | [62.9, 68.8] |
| 66 to 67% | 832 | 66.5% | 68.5% | [65.3, 71.6] |
| 67 to 68% | 639 | 67.5% | 70.0% | [66.3, 73.4] |
| 68 to 69% | 512 | 68.5% | 67.4% | [63.2, 71.3] |
| 69 to 70% | 390 | 69.5% | 69.7% | [65.0, 74.1] |
| 70 to 71% | 304 | 70.5% | 70.4% | [65.0, 75.2] |
| 71 to 72% | 199 | 71.5% | 66.8% | [60.0, 73.0] |
| 72 to 73% | 156 | 72.5% | 74.4% | [67.0, 80.6] |
| 73% or more | 342 | 75.2% | 72.5% | [67.6, 77.0] |

## Experiment 1: accuracy of each network

The chains are learned once. For each combination, the player function (P mastery bins) and the Y function are fitted again on the training games, then evaluated on the test games. Interval: bootstrap over the test games; gain: paired with the draft alone, same Y function.

| Network | Y function | Accuracy | 95% interval | Gain vs draft | 95% interval | Log-loss | AUC |
|---|---|---|---|---|---|---|---|
| draft | logistic | 0.5422 | [0.5375, 0.5470] | +0.0000 | [+0.0000, +0.0000] | 0.6874 | 0.5536 |
| draft + skill | logistic | 0.5504 | [0.5459, 0.5552] | +0.0082 | [+0.0046, +0.0118] | 0.6854 | 0.5642 |
| draft + form | logistic | 0.5427 | [0.5378, 0.5474] | +0.0005 | [-0.0004, +0.0015] | 0.6874 | 0.5536 |
| draft + mastery | logistic | 0.5642 | [0.5593, 0.5684] | +0.0220 | [+0.0167, +0.0262] | 0.6807 | 0.5844 |
| draft + skill + form | logistic | 0.5504 | [0.5459, 0.5552] | +0.0082 | [+0.0047, +0.0118] | 0.6853 | 0.5643 |
| draft + skill + mastery | logistic | 0.5699 | [0.5655, 0.5739] | +0.0277 | [+0.0229, +0.0323] | 0.6778 | 0.5942 |
| draft + form + mastery | logistic | 0.5646 | [0.5598, 0.5688] | +0.0224 | [+0.0173, +0.0267] | 0.6807 | 0.5845 |
| draft + skill + form + mastery | logistic | 0.5684 | [0.5640, 0.5726] | +0.0263 | [+0.0216, +0.0307] | 0.6778 | 0.5944 |
| draft | random forest | 0.5359 | [0.5313, 0.5405] | +0.0000 | [+0.0000, +0.0000] | 0.6894 | 0.5445 |
| draft + skill | random forest | 0.5456 | [0.5410, 0.5502] | +0.0097 | [+0.0055, +0.0140] | 0.6864 | 0.5591 |
| draft + form | random forest | 0.5405 | [0.5357, 0.5451] | +0.0047 | [+0.0006, +0.0087] | 0.6877 | 0.5523 |
| draft + mastery | random forest | 0.5570 | [0.5523, 0.5614] | +0.0211 | [+0.0166, +0.0253] | 0.6828 | 0.5767 |
| draft + skill + form | random forest | 0.5473 | [0.5428, 0.5517] | +0.0114 | [+0.0076, +0.0157] | 0.6860 | 0.5614 |
| draft + skill + mastery | random forest | 0.5629 | [0.5582, 0.5671] | +0.0270 | [+0.0222, +0.0314] | 0.6813 | 0.5832 |
| draft + form + mastery | random forest | 0.5590 | [0.5544, 0.5635] | +0.0231 | [+0.0188, +0.0272] | 0.6830 | 0.5762 |
| draft + skill + form + mastery | random forest | 0.5629 | [0.5582, 0.5670] | +0.0270 | [+0.0226, +0.0312] | 0.6813 | 0.5832 |

What each part brings to the full network (logistic Y), measured two ways: removed and the network fitted again (the rows above), or kept in the fitted network with its values shuffled between the test matches (permutation, no refit).

| Part | Accuracy drop, refit | Accuracy drop, permutation | Log-loss increase, refit | Log-loss increase, permutation |
|---|---|---|---|---|
| skill | +0.0039 | +0.0091 | +0.0029 | +0.0053 |
| form | -0.0014 | -0.0011 | +0.0000 | +0.0000 |
| mastery | +0.0180 | +0.0313 | +0.0076 | +0.0155 |

## Experiment 2: form and player function

Player function P = w_S S + w_Z Z + w_M M (P mastery bins, Y logistic) of 2000 player states drawn from the test games (skill and mastery inferred by the filters from the real observation sequences), with Z set to 0 (normal) then 1 (tilted). Interval: 200 refits of the match network on bootstrap samples of the training games. Team win probability points: one player of an otherwise even match goes from normal to tilted. The forward P(tilted) of the data stays between its 5th and 95th percentile, so the last column is the change the data can actually produce.

| Form | P normal | P tilted | Difference | Team win probability points | Realistic change (points) |
|---|---|---|---|---|---|
| form HMM | -0.090 [-0.098, -0.082] | -0.502 [-0.751, -0.266] | -0.412 [-0.657, -0.186] | -10.16 [-15.85, -4.65] | -0.50 [-0.79, -0.22] |
| placebo order | -0.090 [-0.097, -0.082] | -0.355 [-0.499, -0.239] | -0.265 [-0.408, -0.152] | -6.58 [-10.07, -3.78] | -0.64 [-0.99, -0.37] |

Real matches: in each of the 46947 test matches, one player drawn at random goes from Z = 0 to Z = 1 (or from the 5th to the 95th percentile of P(tilted)); mean change of the win probability of their team, in points, the rest of the match unchanged.

| Form | Z from 0 to 1 | 5th to 95th percentile |
|---|---|---|
| form HMM | -9.93 [-15.73, -4.51] | -0.48 [-0.76, -0.22] |
| placebo order | -6.40 [-9.85, -3.67] | -0.62 [-0.96, -0.36] |

## Experiment 3: champion mastery and win probability

500 mirrored matches built from test games (same draft, so D = 0; same skill and form for the blue and red player of each role). Every red player has 26 games on their champion (the median of the test games); k blue players have x games, the other blue players 26. Interval: 200 bootstrap refits.

P mastery bins, Y logistic: P(blue wins) in %

| Blue players varied | x = 0 | x = 5 | x = 20 | x = 100 | x = 200 |
|---|---|---|---|---|---|
| 1 | 44.5 [44.1, 44.9] | 48.7 [48.3, 49.0] | 50.1 [49.8, 50.4] | 51.8 [51.4, 52.2] | 51.8 [51.4, 52.2] |
| 2 | 39.1 [38.4, 39.8] | 47.2 [46.5, 47.7] | 50.1 [49.8, 50.4] | 53.5 [52.8, 54.2] | 53.5 [52.8, 54.2] |
| 3 | 33.9 [32.9, 34.9] | 45.7 [44.8, 46.5] | 50.1 [49.8, 50.4] | 55.1 [54.1, 56.1] | 55.1 [54.1, 56.1] |
| 4 | 29.1 [27.9, 30.2] | 44.3 [43.1, 45.2] | 50.1 [49.8, 50.4] | 56.8 [55.5, 58.1] | 56.8 [55.5, 58.1] |
| 5 | 24.7 [23.4, 26.0] | 42.8 [41.4, 43.9] | 50.1 [49.8, 50.4] | 58.4 [56.8, 60.0] | 58.4 [56.8, 60.0] |

Same curves with the red team varied instead: largest difference 0.26 points (the blue side term).

P linear, Y logistic: P(blue wins) in %

| Blue players varied | x = 0 | x = 5 | x = 20 | x = 100 | x = 200 |
|---|---|---|---|---|---|
| 1 | 46.2 [45.9, 46.5] | 48.3 [48.0, 48.6] | 49.8 [49.5, 50.1] | 51.7 [51.4, 52.0] | 52.5 [52.2, 52.8] |
| 2 | 42.3 [41.9, 42.8] | 46.5 [46.2, 46.9] | 49.5 [49.2, 49.8] | 53.3 [52.9, 53.6] | 54.9 [54.5, 55.3] |
| 3 | 38.5 [37.9, 39.2] | 44.7 [44.4, 45.1] | 49.2 [48.9, 49.5] | 54.8 [54.4, 55.2] | 57.2 [56.8, 57.7] |
| 4 | 34.9 [34.1, 35.7] | 43.0 [42.6, 43.4] | 48.9 [48.6, 49.2] | 56.4 [56.0, 56.8] | 59.6 [59.0, 60.1] |
| 5 | 31.4 [30.5, 32.3] | 41.2 [40.7, 41.8] | 48.6 [48.3, 48.9] | 57.9 [57.5, 58.4] | 61.9 [61.2, 62.5] |

Same curves with the red team varied instead: largest difference 0.22 points (the blue side term).


## Form HMM: does Delta help, shared or per-player parameters

Each variant is learned on the warm-up and training games. Next game: log-likelihood of the gold, result and deaths levels of the next game given the previous games (forward algorithm), minus the same without hidden state (each emission drawn from its frequency), in thousandths of a nat per game, on the test games of the players with a complete history (143568 games, 1964 players, intervals: bootstrap over the players). Match: log-loss gain of D + S + M + Z over D + S + M.

| Variant | Next game (1e-3 nat) | Match log-loss gain | P(tilted) 5th to 95th percentile |
|---|---|---|---|
| no Delta | +16.32 [+15.05, +17.48] | 0.0001 [-0.0000, 0.0003] | 0.663 to 0.686 |
| Delta | +16.69 [+15.40, +17.85] | 0.0000 [-0.0001, 0.0001] | 0.335 to 0.383 |
| Delta + previous result | +16.72 [+15.43, +17.88] | 0.0001 [-0.0001, 0.0002] | 0.431 to 0.479 |
| Delta + previous result + gap | +16.73 [+15.43, +17.89] | 0.0001 [-0.0001, 0.0002] | 0.355 to 0.406 |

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

- own parameters: -23.25 [-26.32, -20.34]
- own parameters, prior of strength 10: -5.20 [-7.19, -3.37]
- own parameters, prior of strength 50: +3.53 [+2.27, +4.83]
- own parameters, prior of strength 200: +4.70 [+3.99, +5.43]
