# Results

## Data

- games: 80000
- players: 3000
- champions: 60
- days covered: 66.74
- blue win rate: 0.5207
- games per player median: 265
- games per player p90: 313
- games per player max: 404
- players with 20 games or more: 3000
- slots with a previous game: 0.9962
- slots after a break over 2h: 0.2784
- slots after 0 1 2 3plus losses: 0.5, 0.2483, 0.1238, 0.1278
- slots first game on the champion: 0.1816
- slots with rank lp: 0.9861

Split in time order: warm-up 24000, training 40000, test 16000 games. The three chains are learned on the warm-up and training games, the match network on the training games, and everything is evaluated on the test games.

## S: skill (TrueSkill state space model)

- S(i,n) = A_s S(i,n-1) + noise(Q_s), S(i,1) ~ N(0, Sigma0); P(Y=1) = sigmoid(S_blue - S_red)
- A_s = 0.9952, Q_s = 0.000100, Sigma0 = 0.0130
- EM: 3 restarts, final log-likelihood -44260.4, -44286.8, -44256.9 (iterations 29, 49, 94)
- Check: rank correlation between the skill before the game and the LP, 0.547 on 788920 slots

## Z: form (hidden Markov model)

- pi_z (start of a session: first game or more than 2 hours since the last one): normal 0.930, tilted 0.070
- A_z: P(tilted | normal before) = 0.102, P(tilted | tilted before) = 0.671
- EM: 5 restarts, final log-likelihood -1844623.5, -1845426.8, -1846412.4, -1845038.2, -1844749.3 (iterations 201, 201, 201, 201, 201)
- P(tilted) before a game (forward): mean 0.157, 5th to 95th percentile 0.070 to 0.374

| Emission | Level | P(level / normal) | P(level / tilted) |
|---|---|---|---|
| gold | low | 0.278 | 0.631 |
| gold | middle | 0.350 | 0.246 |
| gold | high | 0.372 | 0.123 |
| result | loss | 0.481 | 0.601 |
| result | win | 0.519 | 0.399 |
| deaths | low | 0.369 | 0.142 |
| deaths | middle | 0.345 | 0.268 |
| deaths | high | 0.286 | 0.589 |

Viterbi decoding: share of slots decoded tilted 0.05108, episodes 11173, mean episode length 3.657

## M: champion mastery (state space model)

- Hidden M(i,c,n) = lifetime games of player i on champion c before game n; at each game on the champion M(n+1) = A_m M(n) + b_m + noise(Q_m)
- Observation: mastery points at a snapshot taken before game n = C_m M(i,c,n) + noise(R_m), so C_m is the number of mastery points per game
- A_m = 1.0000, b_m = 1.000, C_m = 799.8, Q_m = 0.0000, R_m = 1.526e+04 (sd 124 points), mu0 = 0.00, Sigma0 = 753.3 (sd 27.4 games)
- Learned on 3000 players with a complete history (189650 snapshots)
- EM: 3 restarts, final log-likelihood -1873808.2, -1932612.7, -1920217.7 (iterations 27, 301, 301)
- Direct calibration for comparison: 800 points per game on 82723 player-champion pairs (3000 players)

## Match network (P, T, Y)

Validation log-loss (last 20% of the training games) of the candidate functions:

- P linear, Y logistic: 0.6720
- P linear, Y random forest: 0.6742
- P mastery bins, Y logistic: 0.6717
- P mastery bins, Y random forest: 0.6753

Selected: Full model, P mastery bins, Y logistic.

Weights of the linear model (P = w_S S + w_Z P(tilted) + w_M M, T = sum over the team, Y = sigmoid(w_D D + T_blue - T_red + blue side)):

- D: 0.8999
- S: 1.0478
- M: 0.0395
- Z: -0.2552
- blue side: -0.0301
- One player surely tilted instead of surely normal: -6.35 win probability points (compare with the spread of P(tilted) above)

Mastery effect (P with mastery bins), reference: 100+ games:

| Lifetime games on the champion | Logit | Win probability points |
|---|---|---|
| 0 games | -0.179 | -4.45 |
| 1-4 games | -0.092 | -2.30 |
| 5-19 games | -0.030 | -0.74 |
| 20-99 games | -0.006 | -0.16 |

## Prediction of the test games

| Model | Log-loss | Accuracy | Brier | AUC |
|---|---|---|---|---|
| TrueSkill alone (no draft) | 0.6911 | 0.5265 | 0.2490 | 0.5368 |
| D only | 0.6767 | 0.5717 | 0.2419 | 0.6002 |
| D + S | 0.6747 | 0.5773 | 0.2409 | 0.6077 |
| D + S + M | 0.6720 | 0.5831 | 0.2396 | 0.6153 |
| D + S + M + Z | 0.6703 | 0.5844 | 0.2388 | 0.6200 |
| D + S + A (computed mastery, no SSM) | 0.6720 | 0.5826 | 0.2396 | 0.6153 |
| D + S + M + Z (placebo order) | 0.6720 | 0.5823 | 0.2396 | 0.6153 |
| Full model, P linear, Y logistic | 0.6703 | 0.5844 | 0.2388 | 0.6200 |
| Full model, P linear, Y random forest | 0.6736 | 0.5792 | 0.2404 | 0.6108 |
| Full model, P mastery bins, Y logistic | 0.6700 | 0.5863 | 0.2387 | 0.6210 |
| Full model, P mastery bins, Y random forest | 0.6735 | 0.5797 | 0.2403 | 0.6118 |

Log-loss gain (positive = better), paired bootstrap 95% interval:

| Comparison | Gain | Interval |
|---|---|---|
| D + S vs D only | 0.0020 | [0.0013, 0.0028] |
| D + S + M vs D + S | 0.0027 | [0.0012, 0.0041] |
| D + S + M + Z vs D + S + M | 0.0017 | [0.0011, 0.0023] |
| SSM mastery M vs computed mastery A | -0.0000 | [-0.0000, 0.0000] |
| Real order vs placebo order | 0.0017 | [0.0011, 0.0022] |
| Selected model vs D only | 0.0067 | [0.0050, 0.0083] |

Gain over the draft alone:

| Comparison | Gain | Interval |
|---|---|---|
| TrueSkill alone (no draft) | -0.0144 | [-0.0171, -0.0118] |
| D + S | 0.0020 | [0.0013, 0.0028] |
| D + S + M | 0.0047 | [0.0031, 0.0063] |
| D + S + M + Z | 0.0064 | [0.0046, 0.0081] |
| D + S + A (computed mastery, no SSM) | 0.0047 | [0.0031, 0.0063] |
| D + S + M + Z (placebo order) | 0.0047 | [0.0031, 0.0063] |
| Full model, P linear, Y logistic | 0.0064 | [0.0046, 0.0081] |
| Full model, P linear, Y random forest | 0.0031 | [0.0016, 0.0045] |
| Full model, P mastery bins, Y logistic | 0.0067 | [0.0050, 0.0083] |
| Full model, P mastery bins, Y random forest | 0.0032 | [0.0020, 0.0044] |

## Form and losing streaks (test games)

| Losses in a row | n | Observed win rate | Without Z | With Z | Mean P(tilted) |
|---|---|---|---|---|---|
| 0 | 80015 | 0.506 | 0.501 | 0.502 | 0.147 |
| 1 | 39538 | 0.496 | 0.500 | 0.500 | 0.159 |
| 2 | 19884 | 0.495 | 0.499 | 0.499 | 0.172 |
| 3+ | 20563 | 0.489 | 0.497 | 0.495 | 0.187 |

## Success rate by confidence (test games)

Test games grouped by the probability given to the favourite; how often the favourite won.

| Probability of the favourite | Games | Mean prediction | Favourite won | 95% interval |
|---|---|---|---|---|
| 50 to 51% | 1228 | 50.5% | 49.5% | [46.7, 52.3] |
| 51 to 52% | 1183 | 51.5% | 52.4% | [49.6, 55.2] |
| 52 to 53% | 1125 | 52.5% | 50.1% | [47.2, 53.0] |
| 53 to 54% | 1137 | 53.5% | 54.3% | [51.4, 57.1] |
| 54 to 55% | 1151 | 54.5% | 52.5% | [49.6, 55.3] |
| 55 to 56% | 1088 | 55.5% | 56.8% | [53.8, 59.7] |
| 56 to 57% | 1073 | 56.5% | 56.5% | [53.5, 59.4] |
| 57 to 58% | 970 | 57.5% | 60.3% | [57.2, 63.3] |
| 58 to 59% | 945 | 58.5% | 62.1% | [59.0, 65.2] |
| 59 to 60% | 857 | 59.5% | 59.6% | [56.3, 62.9] |
| 60 to 61% | 777 | 60.5% | 61.9% | [58.4, 65.3] |
| 61 to 62% | 694 | 61.5% | 65.0% | [61.4, 68.4] |
| 62 to 63% | 604 | 62.5% | 61.8% | [57.8, 65.5] |
| 63 to 64% | 532 | 63.5% | 67.1% | [63.0, 71.0] |
| 64 to 65% | 526 | 64.5% | 64.4% | [60.3, 68.4] |
| 65 to 66% | 391 | 65.5% | 64.7% | [59.8, 69.3] |
| 66 to 67% | 334 | 66.5% | 66.8% | [61.5, 71.6] |
| 67 to 68% | 286 | 67.5% | 68.9% | [63.3, 74.0] |
| 68 to 69% | 228 | 68.5% | 71.9% | [65.8, 77.4] |
| 69 to 70% | 194 | 69.5% | 69.1% | [62.3, 75.2] |
| 70 to 71% | 176 | 70.5% | 68.8% | [61.6, 75.1] |
| 71 to 72% | 141 | 71.5% | 66.0% | [57.8, 73.3] |
| 72% or more | 360 | 74.4% | 76.4% | [71.7, 80.5] |

## Simulation: true values

- true skill drift q: 0.0004
- true initial skill var: 0.1225
- corr skill estimate vs true skill: 0.5809
- true share tilted: 0.1063
- auc p tilted before vs truth: 0.7228
- auc p tilted smoothed vs truth: 0.8727
- viterbi precision: 0.6022
- viterbi recall: 0.2893
- true points per game: 800
- spearman mastery vs true lifetime games: 0.7539

## Experiment 1: accuracy of each network

The chains are learned once. For each combination, the player function (P mastery bins) and the Y function are fitted again on the training games, then evaluated on the test games. Interval: bootstrap over the test games; gain: paired with the draft alone, same Y function.

| Network | Y function | Accuracy | 95% interval | Gain vs draft | 95% interval | Log-loss | AUC |
|---|---|---|---|---|---|---|---|
| draft | logistic | 0.5717 | [0.5641, 0.5796] | +0.0000 | [+0.0000, +0.0000] | 0.6767 | 0.6002 |
| draft + skill | logistic | 0.5773 | [0.5694, 0.5848] | +0.0056 | [+0.0008, +0.0105] | 0.6747 | 0.6077 |
| draft + form | logistic | 0.5747 | [0.5670, 0.5827] | +0.0030 | [-0.0013, +0.0073] | 0.6749 | 0.6058 |
| draft + mastery | logistic | 0.5772 | [0.5694, 0.5844] | +0.0055 | [-0.0000, +0.0107] | 0.6737 | 0.6094 |
| draft + skill + form | logistic | 0.5796 | [0.5722, 0.5873] | +0.0079 | [+0.0026, +0.0128] | 0.6730 | 0.6126 |
| draft + skill + mastery | logistic | 0.5820 | [0.5747, 0.5895] | +0.0103 | [+0.0037, +0.0164] | 0.6717 | 0.6161 |
| draft + form + mastery | logistic | 0.5784 | [0.5704, 0.5853] | +0.0067 | [+0.0007, +0.0130] | 0.6719 | 0.6148 |
| draft + skill + form + mastery | logistic | 0.5863 | [0.5786, 0.5941] | +0.0146 | [+0.0082, +0.0210] | 0.6700 | 0.6210 |
| draft | random forest | 0.5693 | [0.5617, 0.5770] | +0.0000 | [+0.0000, +0.0000] | 0.6783 | 0.5960 |
| draft + skill | random forest | 0.5751 | [0.5675, 0.5830] | +0.0058 | [+0.0009, +0.0110] | 0.6767 | 0.6027 |
| draft + form | random forest | 0.5713 | [0.5636, 0.5790] | +0.0020 | [-0.0029, +0.0072] | 0.6763 | 0.6028 |
| draft + mastery | random forest | 0.5758 | [0.5680, 0.5829] | +0.0065 | [+0.0006, +0.0119] | 0.6750 | 0.6066 |
| draft + skill + form | random forest | 0.5775 | [0.5699, 0.5856] | +0.0082 | [+0.0028, +0.0141] | 0.6753 | 0.6062 |
| draft + skill + mastery | random forest | 0.5770 | [0.5691, 0.5842] | +0.0077 | [+0.0021, +0.0134] | 0.6746 | 0.6085 |
| draft + form + mastery | random forest | 0.5785 | [0.5707, 0.5865] | +0.0092 | [+0.0031, +0.0154] | 0.6737 | 0.6109 |
| draft + skill + form + mastery | random forest | 0.5797 | [0.5719, 0.5874] | +0.0104 | [+0.0047, +0.0158] | 0.6735 | 0.6118 |

What each part brings to the full network (logistic Y), measured two ways: removed and the network fitted again (the rows above), or kept in the fitted network with its values shuffled between the test matches (permutation, no refit).

| Part | Accuracy drop, refit | Accuracy drop, permutation | Log-loss increase, refit | Log-loss increase, permutation |
|---|---|---|---|---|
| skill | +0.0079 | +0.0083 | +0.0019 | +0.0031 |
| form | +0.0043 | +0.0044 | +0.0017 | +0.0024 |
| mastery | +0.0068 | +0.0112 | +0.0030 | +0.0057 |

## Experiment 2: form and player function

Player function P = w_S S + w_Z Z + w_M M (P mastery bins, Y logistic) of 2000 player states drawn from the test games (skill and mastery inferred by the filters from the real observation sequences), with Z set to 0 (normal) then 1 (tilted). Interval: 200 refits of the match network on bootstrap samples of the training games. Team win probability points: one player of an otherwise even match goes from normal to tilted. The forward P(tilted) of the data stays between its 5th and 95th percentile, so the last column is the change the data can actually produce.

| Form | P normal | P tilted | Difference | Team win probability points | Realistic change (points) |
|---|---|---|---|---|---|
| form HMM | -0.037 [-0.064, -0.014] | -0.294 [-0.356, -0.232] | -0.257 [-0.314, -0.191] | -6.38 [-7.78, -4.77] | -1.96 [-2.39, -1.46] |
| placebo order | -0.037 [-0.058, -0.014] | -0.181 [-0.346, -0.005] | -0.144 [-0.309, 0.043] | -3.60 [-7.65, 1.07] | -0.46 [-0.99, 0.14] |

Real matches: in each of the 16000 test matches, one player drawn at random goes from Z = 0 to Z = 1 (or from the 5th to the 95th percentile of P(tilted)); mean change of the win probability of their team, in points, the rest of the match unchanged.

| Form | Z from 0 to 1 | 5th to 95th percentile |
|---|---|---|
| form HMM | -6.14 [-7.49, -4.59] | -1.88 [-2.29, -1.40] |
| placebo order | -3.47 [-7.40, 1.03] | -0.45 [-0.95, 0.13] |

## Experiment 3: champion mastery and win probability

500 mirrored matches built from test games (same draft, so D = 0; same skill and form for the blue and red player of each role). Every red player has 33 games on their champion (the median of the test games); k blue players have x games, the other blue players 33. Interval: 200 bootstrap refits.

P mastery bins, Y logistic: P(blue wins) in %

| Blue players varied | x = 0 | x = 5 | x = 20 | x = 100 | x = 200 |
|---|---|---|---|---|---|
| 1 | 44.9 [44.2, 45.6] | 48.6 [48.0, 49.3] | 49.2 [48.7, 49.8] | 49.4 [48.6, 50.4] | 49.4 [48.6, 50.4] |
| 2 | 40.7 [39.5, 41.7] | 48.0 [46.9, 49.1] | 49.2 [48.7, 49.8] | 49.5 [48.3, 51.1] | 49.5 [48.3, 51.1] |
| 3 | 36.6 [35.1, 38.0] | 47.5 [45.8, 48.9] | 49.2 [48.7, 49.8] | 49.7 [47.8, 52.0] | 49.7 [47.8, 52.0] |
| 4 | 32.7 [30.9, 34.4] | 46.9 [44.8, 48.7] | 49.2 [48.7, 49.8] | 49.8 [47.3, 52.9] | 49.8 [47.3, 52.9] |
| 5 | 29.1 [27.0, 31.0] | 46.3 [43.8, 48.6] | 49.2 [48.7, 49.8] | 50.0 [46.9, 53.8] | 50.0 [46.9, 53.8] |

Same curves with the red team varied instead: largest difference 1.61 points (the blue side term).

P linear, Y logistic: P(blue wins) in %

| Blue players varied | x = 0 | x = 5 | x = 20 | x = 100 | x = 200 |
|---|---|---|---|---|---|
| 1 | 45.8 [45.1, 46.5] | 47.5 [47.0, 48.1] | 48.8 [48.3, 49.3] | 50.3 [49.9, 50.9] | 51.0 [50.5, 51.6] |
| 2 | 42.3 [41.4, 43.4] | 45.8 [45.2, 46.6] | 48.3 [47.8, 48.9] | 51.4 [50.9, 52.0] | 52.8 [52.2, 53.3] |
| 3 | 39.0 [37.7, 40.2] | 44.1 [43.3, 45.1] | 47.8 [47.3, 48.4] | 52.5 [51.9, 53.0] | 54.5 [53.8, 55.2] |
| 4 | 35.7 [34.2, 37.1] | 42.5 [41.5, 43.5] | 47.3 [46.8, 48.0] | 53.5 [52.9, 54.2] | 56.2 [55.5, 57.1] |
| 5 | 32.6 [30.8, 34.3] | 40.8 [39.7, 41.9] | 46.9 [46.3, 47.5] | 54.6 [53.9, 55.3] | 58.0 [57.0, 59.0] |

Same curves with the red team varied instead: largest difference 1.50 points (the blue side term).


## Form HMM: does Delta help, shared or per-player parameters

Each variant is learned on the warm-up and training games. Next game: log-likelihood of the gold, result and deaths levels of the next game given the previous games (forward algorithm), minus the same without hidden state (each emission drawn from its frequency), in thousandths of a nat per game, on the test games of the players with a complete history (160000 games, 3000 players, intervals: bootstrap over the players). Match: log-loss gain of D + S + M + Z over D + S + M.

| Variant | Next game (1e-3 nat) | Match log-loss gain | P(tilted) 5th to 95th percentile |
|---|---|---|---|
| no Delta | +4.74 [+4.23, +5.27] | 0.0008 [0.0003, 0.0013] | 0.159 to 0.394 |
| Delta | +8.01 [+7.29, +8.72] | 0.0017 [0.0011, 0.0023] | 0.070 to 0.375 |
| Delta + previous result | +12.19 [+11.30, +13.05] | 0.0019 [0.0011, 0.0027] | 0.048 to 0.396 |
| Delta + previous result + gap | +12.30 [+11.40, +13.16] | 0.0019 [0.0011, 0.0027] | 0.034 to 0.354 |

Transitions of 'Delta + previous result' inside a session:

| Previous game | P(tilted / normal before) | P(tilted / tilted before) |
|---|---|---|
| after a loss | 0.191 | 0.758 |
| after a win | 0.043 | 0.393 |

Transitions of 'Delta + previous result + gap' inside a session:

| Previous game | P(tilted / normal before) | P(tilted / tilted before) |
|---|---|---|
| after a loss, gap under 1 h | 0.174 | 0.734 |
| after a loss, gap 1 to 2 h | 0.171 | 0.748 |
| after a win, gap under 1 h | 0.030 | 0.386 |
| after a win, gap 1 to 2 h | 0.034 | 0.384 |

Per-player parameters ('Delta' variant): Baum-Welch on the training games of each of the 3000 players with at least 30 of them, started from the shared parameters; the prior adds the shared parameters as pseudo-counts. Gain of the next game log-likelihood over the shared parameters, thousandths of a nat per game:

- own parameters: -28.91 [-30.14, -27.61]
- own parameters, prior of strength 10: -14.99 [-15.89, -14.09]
- own parameters, prior of strength 50: -6.87 [-7.47, -6.27]
- own parameters, prior of strength 200: -1.94 [-2.29, -1.61]
