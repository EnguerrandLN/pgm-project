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

- pi_z (start of a session: first game or more than 2 hours since the last one): normal 0.919, tilted 0.081
- A_z: P(tilted | normal before) = 0.110, P(tilted | tilted before) = 0.676
- EM: 5 restarts, final log-likelihood -1844719.6, -1845360.1, -1844663.9, -1848952.5, -1844705.2 (iterations 201, 201, 201, 201, 201)
- P(tilted) before a game (forward): mean 0.172, 5th to 95th percentile 0.081 to 0.395

| Emission | Level | P(level / normal) | P(level / tilted) |
|---|---|---|---|
| gold | low | 0.275 | 0.617 |
| gold | middle | 0.350 | 0.251 |
| gold | high | 0.375 | 0.132 |
| result | loss | 0.480 | 0.595 |
| result | win | 0.520 | 0.405 |
| deaths | low | 0.371 | 0.151 |
| deaths | middle | 0.346 | 0.272 |
| deaths | high | 0.283 | 0.577 |

Viterbi decoding: share of slots decoded tilted 0.05639, episodes 12134, mean episode length 3.718

## M: champion mastery (state space model)

- Hidden M(i,c,n) = lifetime games of player i on champion c before game n; at each game on the champion M(n+1) = A_m M(n) + b_m + noise(Q_m)
- Observation: mastery points at a snapshot taken before game n = C_m M(i,c,n) + noise(R_m), so C_m is the number of mastery points per game
- A_m = 1.0000, b_m = 1.000, C_m = 799.8, Q_m = 0.0000, R_m = 1.526e+04 (sd 124 points), mu0 = 0.00, Sigma0 = 753.3 (sd 27.4 games)
- Learned on 3000 players with a complete history (189650 snapshots)
- EM: 3 restarts, final log-likelihood -1873808.2, -1932612.7, -1920217.7 (iterations 27, 301, 301)
- Direct calibration for comparison: 800 points per game on 82723 player-champion pairs (3000 players)

## Match network (P, T, Y)

Validation log-loss (last 20% of the training games) of the candidate functions:

- P linear, Y logistic: 0.6721
- P linear, Y random forest: 0.6741
- P mastery bins, Y logistic: 0.6717
- P mastery bins, Y random forest: 0.6753

Selected: Full model, P mastery bins, Y logistic.

Weights of the linear model (P = w_S S + w_Z P(tilted) + w_M M, T = sum over the team, Y = sigmoid(w_D D + T_blue - T_red + blue side)):

- D: 0.8999
- S: 1.0480
- M: 0.0395
- Z: -0.2484
- blue side: -0.0301
- One player surely tilted instead of surely normal: -6.18 win probability points (compare with the spread of P(tilted) above)

Mastery effect (P with mastery bins), reference: 100+ games:

| Lifetime games on the champion | Logit | Win probability points |
|---|---|---|
| 0 games | -0.179 | -4.45 |
| 1-4 games | -0.092 | -2.30 |
| 5-19 games | -0.030 | -0.74 |
| 20-99 games | -0.007 | -0.16 |

## Prediction of the test games

| Model | Log-loss | Accuracy | Brier | AUC |
|---|---|---|---|---|
| TrueSkill alone (no draft) | 0.6911 | 0.5265 | 0.2490 | 0.5368 |
| D only | 0.6767 | 0.5717 | 0.2419 | 0.6002 |
| D + S | 0.6747 | 0.5773 | 0.2409 | 0.6077 |
| D + S + M | 0.6720 | 0.5831 | 0.2396 | 0.6153 |
| D + S + M + Z | 0.6703 | 0.5851 | 0.2388 | 0.6200 |
| D + S + A (computed mastery, no SSM) | 0.6720 | 0.5826 | 0.2396 | 0.6153 |
| D + S + M + Z (placebo order) | 0.6720 | 0.5826 | 0.2396 | 0.6153 |
| Full model, P linear, Y logistic | 0.6703 | 0.5851 | 0.2388 | 0.6200 |
| Full model, P linear, Y random forest | 0.6736 | 0.5786 | 0.2404 | 0.6108 |
| Full model, P mastery bins, Y logistic | 0.6700 | 0.5857 | 0.2387 | 0.6210 |
| Full model, P mastery bins, Y random forest | 0.6736 | 0.5777 | 0.2404 | 0.6117 |

Log-loss gain (positive = better), paired bootstrap 95% interval:

| Comparison | Gain | Interval |
|---|---|---|
| D + S vs D only | 0.0020 | [0.0013, 0.0028] |
| D + S + M vs D + S | 0.0027 | [0.0012, 0.0041] |
| D + S + M + Z vs D + S + M | 0.0017 | [0.0011, 0.0023] |
| SSM mastery M vs computed mastery A | -0.0000 | [-0.0000, 0.0000] |
| Real order vs placebo order | 0.0017 | [0.0011, 0.0023] |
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
| Full model, P mastery bins, Y random forest | 0.0031 | [0.0019, 0.0043] |

## Form and losing streaks (test games)

| Losses in a row | n | Observed win rate | Without Z | With Z | Mean P(tilted) |
|---|---|---|---|---|---|
| 0 | 80015 | 0.506 | 0.501 | 0.502 | 0.162 |
| 1 | 39538 | 0.496 | 0.500 | 0.500 | 0.174 |
| 2 | 19884 | 0.495 | 0.499 | 0.498 | 0.188 |
| 3+ | 20563 | 0.489 | 0.497 | 0.495 | 0.202 |

## Simulation: true values

- true skill drift q: 0.0004
- true initial skill var: 0.1225
- corr skill estimate vs true skill: 0.5809
- true share tilted: 0.1063
- auc p tilted before vs truth: 0.7228
- auc p tilted smoothed vs truth: 0.8724
- viterbi precision: 0.5814
- viterbi recall: 0.3084
- true points per game: 800
- spearman mastery vs true lifetime games: 0.7539

## Experiment 1: accuracy of each network

The chains are learned once. For each combination, the player function (P mastery bins) and the Y function are fitted again on the training games, then evaluated on the test games. Interval: bootstrap over the test games; gain: paired with the draft alone, same Y function.

| Network | Y function | Accuracy | 95% interval | Gain vs draft | 95% interval | Log-loss | AUC |
|---|---|---|---|---|---|---|---|
| draft | logistic | 0.5717 | [0.5641, 0.5796] | +0.0000 | [+0.0000, +0.0000] | 0.6767 | 0.6002 |
| draft + skill | logistic | 0.5773 | [0.5694, 0.5848] | +0.0056 | [+0.0008, +0.0105] | 0.6747 | 0.6077 |
| draft + form | logistic | 0.5743 | [0.5668, 0.5821] | +0.0026 | [-0.0018, +0.0069] | 0.6749 | 0.6058 |
| draft + mastery | logistic | 0.5772 | [0.5694, 0.5844] | +0.0055 | [-0.0000, +0.0107] | 0.6737 | 0.6094 |
| draft + skill + form | logistic | 0.5794 | [0.5721, 0.5874] | +0.0077 | [+0.0024, +0.0126] | 0.6730 | 0.6126 |
| draft + skill + mastery | logistic | 0.5820 | [0.5747, 0.5895] | +0.0103 | [+0.0037, +0.0164] | 0.6717 | 0.6161 |
| draft + form + mastery | logistic | 0.5789 | [0.5710, 0.5859] | +0.0072 | [+0.0011, +0.0134] | 0.6719 | 0.6148 |
| draft + skill + form + mastery | logistic | 0.5857 | [0.5779, 0.5934] | +0.0140 | [+0.0076, +0.0203] | 0.6700 | 0.6210 |
| draft | random forest | 0.5693 | [0.5617, 0.5770] | +0.0000 | [+0.0000, +0.0000] | 0.6783 | 0.5960 |
| draft + skill | random forest | 0.5751 | [0.5675, 0.5830] | +0.0058 | [+0.0009, +0.0110] | 0.6767 | 0.6027 |
| draft + form | random forest | 0.5727 | [0.5647, 0.5807] | +0.0034 | [-0.0017, +0.0084] | 0.6763 | 0.6026 |
| draft + mastery | random forest | 0.5758 | [0.5680, 0.5829] | +0.0065 | [+0.0006, +0.0119] | 0.6750 | 0.6066 |
| draft + skill + form | random forest | 0.5782 | [0.5707, 0.5863] | +0.0089 | [+0.0035, +0.0145] | 0.6753 | 0.6062 |
| draft + skill + mastery | random forest | 0.5770 | [0.5691, 0.5842] | +0.0077 | [+0.0021, +0.0134] | 0.6746 | 0.6085 |
| draft + form + mastery | random forest | 0.5792 | [0.5712, 0.5872] | +0.0099 | [+0.0042, +0.0158] | 0.6736 | 0.6109 |
| draft + skill + form + mastery | random forest | 0.5777 | [0.5698, 0.5856] | +0.0084 | [+0.0028, +0.0138] | 0.6736 | 0.6117 |

## Experiment 2: form and player function

Player function P = w_S S + w_Z Z + w_M M (P mastery bins, Y logistic) of 2000 player states drawn from the test games (skill and mastery inferred by the filters from the real observation sequences), with Z set to 0 (normal) then 1 (tilted). Interval: 200 refits of the match network on bootstrap samples of the training games. Team win probability points: one player of an otherwise even match goes from normal to tilted. The forward P(tilted) of the data stays between its 5th and 95th percentile, so the last column is the change the data can actually produce.

| Form | P normal | P tilted | Difference | Team win probability points | Realistic change (points) |
|---|---|---|---|---|---|
| form HMM | -0.037 [-0.064, -0.014] | -0.287 [-0.348, -0.226] | -0.250 [-0.307, -0.186] | -6.21 [-7.61, -4.65] | -1.96 [-2.40, -1.46] |
| placebo order | -0.037 [-0.058, -0.014] | -0.142 [-0.299, 0.028] | -0.105 [-0.254, 0.077] | -2.63 [-6.31, 1.93] | -0.33 [-0.79, 0.24] |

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
| 5 | 32.6 [30.8, 34.3] | 40.8 [39.7, 41.9] | 46.9 [46.3, 47.5] | 54.6 [53.9, 55.3] | 58.0 [57.1, 59.0] |

Same curves with the red team varied instead: largest difference 1.50 points (the blue side term).

