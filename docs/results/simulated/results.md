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
