# Results

The model of the [README](../README.md), each auction forecast from the auctions
before it, starting with 2018. The main results are 2025, 2026 and 2027; all six
auctions are in the appendix. Money is in crore. Everything here is produced by
[notebooks/auction_model.ipynb](../notebooks/auction_model.ipynb), with five
training runs per auction and 1,000 simulated auctions per run.

## Our model next to simpler methods, 2025 to 2027

Each auction is forecast by models trained on all the auctions before it: 2025 on 2018 to 2024, 2026 on 2018 to 2025, 2027 on 2018 to 2026. Nothing is held back from the training, and its length is fixed in advance. Sold players: 182, 77 and 68. "Our model with mocks" is the extension.

### Price error, average of |log(forecast / real)|

| Method | 2025 | 2026 | 2027 |
|---|---|---|---|
| Our model | 0.442 | 0.640 | 0.634 |
| Price-only network | 0.599 | 0.684 | 0.747 |
| Base price only | 0.779 | 0.615 | 0.742 |
| Mocks, followed blindly |  | 0.586 | 0.842 |
| Our model with mocks |  | 0.608 | 0.782 |

### Range error (CRPS on log price)

| Method | 2025 | 2026 | 2027 |
|---|---|---|---|
| Our model | 0.319 | 0.422 | 0.463 |
| Price-only network | 0.414 | 0.487 | 0.543 |
| Base price only | 0.779 | 0.615 | 0.742 |
| Mocks, followed blindly |  | 0.586 | 0.842 |
| Our model with mocks |  | 0.417 | 0.584 |

### Spearman correlation with the real prices

| Method | 2025 | 2026 | 2027 |
|---|---|---|---|
| Our model | 0.881 | 0.701 | 0.714 |
| Price-only network | 0.825 | 0.577 | 0.712 |
| Base price only | 0.777 | 0.642 | 0.661 |
| Mocks, followed blindly |  | 0.696 | 0.567 |
| Our model with mocks |  | 0.655 | 0.548 |

### Money, forecast / real

| Method | 2025 | 2026 | 2027 |
|---|---|---|---|
| Our model | 101% | 99% | 96% |
| Price-only network | 144% | 122% | 92% |
| Base price only | 28% | 32% | 24% |
| Mocks, followed blindly |  | 98% | 91% |
| Our model with mocks |  | 102% | 101% |

A forecast with one price and no range has the same number for price error and range error.

**Price-only network:** a standard regression with a neural network (one hidden layer of 32), from a player to log(price). It sees 46 facts about the player (career, recent form, IPL record, age, capped or not, overseas or not, base price, last salary) and his 44 role tags. It learns from the prices of the players sold in earlier auctions. It sees no team, squad, need, purse, scarcity or bid.

**Base price only:** every player goes at his base price.

**Mocks, followed blindly (2026 and 2027):** the mock auctions taken as the forecast. A player is sold if a mock sold him, at the geometric mean of his mock prices. Everyone else is unsold, and where such a player was really sold his base price stands in for the missing price: 39 of 77 sold players in 2026 and 32 of 68 in 2027. 2026 is Ashwin's mock (68 players sold) with JioStar's (28 players) added; 2027 is Ashwin's (65 sold, all open places filled) with three single reports.

Differences with a 95% interval, from drawing the players again 2,000 times. For the errors below 0 is better for our model, for Spearman above 0:

**Our model minus price-only network**

| Auction | Price error | Range error | Spearman |
|---|---|---|---|
| 2025 | −0.158 [−0.216, −0.098] | −0.095 [−0.129, −0.063] | +0.056 [+0.023, +0.089] |
| 2026 | −0.044 [−0.140, +0.054] | −0.066 [−0.137, +0.001] | +0.124 [−0.029, +0.309] |
| 2027 | −0.112 [−0.217, −0.002] | −0.080 [−0.147, −0.016] | +0.002 [−0.085, +0.107] |
| All of them | −0.122 [−0.166, −0.074] | −0.085 [−0.111, −0.058] | +0.061 [−0.001, +0.123] |

**Our model minus base price only**

| Auction | Price error | Range error | Spearman |
|---|---|---|---|
| 2025 | −0.337 [−0.449, −0.226] | −0.460 [−0.569, −0.351] | +0.104 [+0.051, +0.158] |
| 2026 | +0.025 [−0.109, +0.161] | −0.193 [−0.353, −0.041] | +0.058 [−0.088, +0.216] |
| 2027 | −0.107 [−0.285, +0.078] | −0.279 [−0.472, −0.094] | +0.053 [−0.090, +0.187] |
| All of them | −0.204 [−0.282, −0.124] | −0.359 [−0.443, −0.279] | +0.072 [+0.002, +0.141] |

**Our model minus mocks, followed blindly**

| Auction | Price error | Range error | Spearman |
|---|---|---|---|
| 2026 | +0.054 [−0.144, +0.234] | −0.165 [−0.341, −0.010] | +0.005 [−0.135, +0.150] |
| 2027 | −0.208 [−0.459, +0.046] | −0.379 [−0.614, −0.158] | +0.147 [−0.015, +0.329] |
| All of them | −0.069 [−0.226, +0.084] | −0.265 [−0.411, −0.127] | +0.076 [−0.035, +0.200] |

**Our model minus our model with mocks**

| Auction | Price error | Range error | Spearman |
|---|---|---|---|
| 2026 | +0.032 [−0.108, +0.162] | +0.005 [−0.091, +0.090] | +0.046 [−0.051, +0.162] |
| 2027 | −0.148 [−0.337, +0.044] | −0.121 [−0.252, +0.004] | +0.166 [+0.016, +0.328] |
| All of them | −0.052 [−0.167, +0.060] | −0.054 [−0.135, +0.019] | +0.106 [+0.022, +0.205] |

The forecast puts five training runs together. Each of them alone:

| Every training run on its own, average ± spread | Price error | Range error | Spearman |
|---|---|---|---|
| 2025 | 0.452 ± 0.004 | 0.322 ± 0.001 | 0.879 ± 0.003 |
| 2026 | 0.632 ± 0.012 | 0.421 ± 0.002 | 0.698 ± 0.010 |
| 2027 | 0.656 ± 0.007 | 0.470 ± 0.005 | 0.703 ± 0.006 |

## Unsold, base price or war

The forecast is the likeliest of the three outcomes: unsold with chance 1 − P(sold), base price with P(sold) · (1 − P(war | sold)), war with P(sold) · P(war | sold). There is no cut-off to tune. The mocks: unsold if no mock sold him, base price if the mock price is his base price, war if above.

| Forecast by | Auction | Really | Forecast unsold | Forecast base price | Forecast war | Players | Called right |
|---|---|---|---|---|---|---|---|
| our model | 2025 | unsold | 62 | 25 | 15 | 102 | 60% |
|  |  | base price | 36 | 24 | 17 | 77 |  |
|  |  | war | 16 | 5 | 84 | 105 |  |
| our model | 2026 | unsold | 54 | 13 | 12 | 79 | 41% |
|  |  | base price | 38 | 4 | 8 | 50 |  |
|  |  | war | 21 | 0 | 6 | 27 |  |
| our model | 2027 | unsold | 47 | 6 | 11 | 64 | 55% |
|  |  | base price | 24 | 11 | 5 | 40 |  |
|  |  | war | 12 | 1 | 15 | 28 |  |
| mocks blindly | 2026 | unsold | 56 | 12 | 11 | 79 | 49% |
|  |  | base price | 30 | 7 | 13 | 50 |  |
|  |  | war | 9 | 4 | 14 | 27 |  |
| mocks blindly | 2027 | unsold | 48 | 8 | 8 | 64 | 53% |
|  |  | base price | 24 | 6 | 10 | 40 |  |
|  |  | war | 8 | 4 | 16 | 28 |  |
| our model with mocks | 2026 | unsold | 55 | 13 | 11 | 79 | 45% |
|  |  | base price | 38 | 4 | 8 | 50 |  |
|  |  | war | 16 | 0 | 11 | 27 |  |
| our model with mocks | 2027 | unsold | 48 | 6 | 10 | 64 | 55% |
|  |  | base price | 21 | 9 | 10 | 40 |  |
|  |  | war | 11 | 1 | 16 | 28 |  |

## How close simulated auctions are to the real ones

Average over the simulated auctions, with the range that holds 80% of them. Prices in crore.

|  | 2025 simulated | 2025 real | 2026 simulated | 2026 real | 2027 simulated | 2027 real |
|---|---|---|---|---|---|---|
| Players unsold | 98 (89 to 108) | 102 | 76 (68 to 83) | 79 | 59 (52 to 66) | 64 |
| Players sold at the base price | 79 (70 to 88) | 77 | 44 (37 to 51) | 50 | 38 (31 to 44) | 40 |
| Players in a war | 106 (98 to 115) | 105 | 36 (30 to 43) | 27 | 36 (30 to 41) | 28 |
| Teams that raise a hand in a war | 3.0 (2.9 to 3.1) | 2.8 | 2.8 (2.6 to 3.0) | 2.9 | 2.7 (2.6 to 2.9) | 2.3 |
| Money spent | 618.7 (546.7 to 694.1) | 639.2 | 210.8 (168.9 to 254.9) | 215.5 | 213.9 (167.6 to 261.1) | 223.3 |
| Median price | 1.7 (1.5 to 2.0) | 1.5 | 1.1 (0.8 to 1.5) | 1.0 | 1.1 (0.8 to 1.5) | 0.9 |
| Price, 75th percentile | 3.9 (3.4 to 4.5) | 4.2 | 3.3 (2.3 to 4.3) | 2.4 | 3.5 (2.4 to 4.8) | 3.2 |
| Price, 90th percentile | 8.3 (7.0 to 9.7) | 10.7 | 7.0 (5.4 to 8.7) | 7.7 | 8.1 (6.0 to 10.4) | 7.7 |
| Dearest player | 35.4 (23.2 to 51.4) | 27.0 | 19.3 (12.7 to 27.3) | 25.2 | 21.4 (14.9 to 28.8) | 28.0 |

| Team | 2025 forecast | 2025 real | 2026 forecast | 2026 real | 2027 forecast | 2027 real |
|---|---|---|---|---|---|---|
| CSK | 53.5 | 55.0 | 47.4 | 41.0 | 21.4 | 14.7 |
| DC | 74.2 | 72.8 | 20.4 | 21.4 | 40.1 | 36.8 |
| GT | 39.1 | 68.8 | 10.8 | 10.9 | 4.7 | 3.8 |
| KKR | 56.3 | 51.0 | 38.4 | 63.9 | 16.8 | 31.4 |
| LSG | 60.9 | 68.9 | 16.2 | 18.4 | 52.9 | 34.0 |
| MI | 84.4 | 44.8 | 0.8 | 2.2 | 7.2 | 30.1 |
| PBKS | 71.4 | 110.2 | 10.3 | 8.0 | 19.7 | 12.7 |
| RCB | 100.5 | 82.2 | 5.5 | 16.1 | 4.1 | 4.5 |
| RR | 51.0 | 40.7 | 22.9 | 13.4 | 23.4 | 25.7 |
| SRH | 27.3 | 44.8 | 38.3 | 20.1 | 23.5 | 29.6 |

Correlation between forecast and real spending: 0.43 (2025), 0.77 (2026), 0.67 (2027).

## What drives a value

Shapley values of the middle value. *Level*: what makes one player worth more than another. *Between teams*: what makes one team value the same player above another.

| Idea | Level 2025 | Level 2026 | Level 2027 | Between teams 2025 | Between teams 2026 | Between teams 2027 |
|---|---|---|---|---|---|---|
| Base price and last salary | 21% | 24% | 24% | 7% | 16% | 14% |
| IPL record | 20% | 20% | 19% | 9% | 8% | 13% |
| Career record | 13% | 14% | 13% | 6% | 11% | 7% |
| Home grounds | 7% | 8% | 9% | 6% | 8% | 8% |
| Age, capped, overseas | 6% | 7% | 8% | 3% | 4% | 4% |
| Recent form | 6% | 7% | 7% | 3% | 5% | 4% |
| Scarcity and demand | 7% | 6% | 6% | 6% | 6% | 6% |
| Roles and style | 5% | 6% | 5% | 2% | 3% | 4% |
| The team's needs and squad | 6% | 5% | 5% | 30% | 21% | 20% |
| Stage of the auction | 7% | 2% | 2% | 10% | 4% | 4% |
| Which team it is | 1% | 1% | 2% | 18% | 14% | 16% |

Does each input push the value the right way? One thing is changed, everything that follows from it with it, all else stays. In brackets: in how many of that auction's trained networks the value moves the way it should.

| What changes, all else equal | 2025 | 2026 | 2027 | Right sign, all of 2022 to 2027 |
|---|---|---|---|---|
| The team has none of his role, against all it wants | +7.9% (5 of 5) | +2.5% (4 of 5) | +1.1% (2 of 5) | 19 of 30 |
| Half as many players of his role still to come | +2.4% (5 of 5) | +2.5% (5 of 5) | +3.5% (5 of 5) | 28 of 30 |
| Seven teams still need his role, against three | +12.8% (5 of 5) | +10.4% (5 of 5) | +9.1% (5 of 5) | 30 of 30 |
| Seven overseas players held, against two: overseas player | −14.0% (5 of 5) | −10.8% (5 of 5) | −10.6% (5 of 5) | 30 of 30 |
| Seven overseas players held, against two: Indian player | +0.0% | +0.0% | +0.0% | no claim |
| Ten places left, against three | +3.7% | +2.7% | +2.9% | no claim |
| Late in the auction (90% over), against early (10%) | −27.7% | −8.2% | −6.4% | no claim |
| Base price 2 crore, against 50 lakh | +56.5% (5 of 5) | +49.3% (5 of 5) | +57.0% (5 of 5) | 30 of 30 |
| Last salary 10 crore, against 50 lakh | +11.2% (5 of 5) | +9.8% (5 of 5) | +11.0% (5 of 5) | 30 of 30 |
| Age 33, against 23 | −18.7% (5 of 5) | −17.1% (5 of 5) | −19.7% (5 of 5) | 30 of 30 |

**A team's own need is the weak one.** In the mega auction of 2025 it raises the value in every network. In the mini auctions the effect is small and the networks do not agree on its sign. In a mini auction most teams already have the players of a role they need, so there are few examples to learn from. The recorded bids show the same pattern (a separate check, not in the notebook): among the teams that could bid for the same sold player, one more place a team is short of goes with about 7 points more chance of bidding in 2025 and in 2026 and 1 point in 2027, and of these only 2025 is clearly above zero.

## Which teams think alike

Correlation between two teams' values over the players, after taking away the average of all teams for each player, on the value before needs (what a team likes, whatever its squad). The full matrices are in `team_similarity.csv`.

| Auction | Most alike | Least alike |
|---|---|---|
| 2025 | LSG and CSK (0.65), RR and PBKS (0.63), RR and DC (0.58) | SRH and KKR (−0.73), RR and MI (−0.73), PBKS and MI (−0.69) |
| 2026 | PBKS and CSK (0.92), RR and PBKS (0.91), SRH and PBKS (0.87) | SRH and KKR (−0.93), KKR and CSK (−0.92), PBKS and GT (−0.88) |
| 2027 | RCB and KKR (0.85), LSG and GT (0.79), LSG and CSK (0.76) | SRH and KKR (−0.88), SRH and RCB (−0.83), SRH and MI (−0.72) |

| Share of the doubt that all teams have in common | Lower quarter | Median | Upper quarter |
|---|---|---|---|
| 2025 | 82% | 86% | 90% |
| 2026 | 83% | 87% | 89% |
| 2027 | 80% | 85% | 88% |

The picture before needs is much the same in all three auctions (average correlation 0.69, where 1 is the same picture). With needs and auction state added it changes from auction to auction (0.24), because needs do. Teams that look alike here do not bid for the same players more often in the real auctions (rank correlation 0.01 in 2025, 0.03 in 2026, −0.12 in 2027). So this describes what the model learned about the teams. It is not proof of how they behave.

## One player, step by step

The value of an average player of that auction, the factor by which each idea moves it, the team's value, its limit, and the limit after the push of a war, for the three teams that value him most.

**Cameron Green, 2026** (base 2, KKR paid 25.2)

|  | DC | KKR | CSK |
|---|---|---|---|
| Average player, crore | 0.37 | 0.37 | 0.38 |
| Roles and style | × 1.12 | × 1.13 | × 1.12 |
| Career record | × 1.25 | × 1.25 | × 1.24 |
| Recent form | × 1.27 | × 1.28 | × 1.27 |
| IPL record | × 1.20 | × 1.19 | × 1.21 |
| Base price and last salary | × 1.65 | × 1.65 | × 1.67 |
| Age, capped, overseas | × 1.11 | × 1.12 | × 1.12 |
| Home grounds | × 1.10 | × 1.07 | × 1.11 |
| The team's needs and squad | × 1.00 | × 1.05 | × 0.96 |
| Scarcity and demand | × 1.28 | × 1.32 | × 1.26 |
| Stage of the auction | × 1.10 | × 1.08 | × 1.10 |
| Which team it is | × 1.01 | × 0.96 | × 1.02 |
| Value, crore | 2.29 | 2.24 | 2.24 |
| Training runs that pay the base price | 3 of 5 | 2 of 5 | 3 of 5 |
| Limit, crore | 2.19 | 2.29 | 2.13 |
| Limit in a war, crore | 2.22 | 2.43 | 2.15 |
| Base price, crore | 2.00 | 2.00 | 2.00 |

**Matheesha Pathirana, 2027** (base 2, really 28.0)

|  | LSG | DC | RR |
|---|---|---|---|
| Average player, crore | 0.40 | 0.43 | 0.41 |
| Roles and style | × 1.03 | × 1.04 | × 1.04 |
| Career record | × 1.05 | × 1.03 | × 1.05 |
| Recent form | × 0.89 | × 0.89 | × 0.89 |
| IPL record | × 1.45 | × 1.40 | × 1.42 |
| Base price and last salary | × 1.85 | × 1.82 | × 1.84 |
| Age, capped, overseas | × 1.18 | × 1.19 | × 1.19 |
| Home grounds | × 1.34 | × 1.35 | × 1.36 |
| The team's needs and squad | × 1.02 | × 0.97 | × 0.98 |
| Scarcity and demand | × 0.96 | × 0.95 | × 0.96 |
| Stage of the auction | × 1.04 | × 1.02 | × 1.02 |
| Which team it is | × 1.01 | × 1.01 | × 0.98 |
| Value, crore | 1.68 | 1.61 | 1.60 |
| Training runs that pay the base price | 1 of 5 | 0 of 5 | 0 of 5 |
| Limit, crore | 2.28 | none | none |
| Limit in a war, crore | 2.40 | none | none |
| Base price, crore | 2.00 | 2.00 | 2.00 |

At its middle value a team may or may not pay the base price, and the training runs need not agree. The table says in how many of them it does, and the two limits are averaged over those runs only, so a limit can be above the averaged value. A limit below the war threshold gets no push. These are middle values. The price is the second-highest pushed limit of all teams, each with its own spread around its middle, so it can lie far above them.

## Appendix: all auctions

|  |  | 2022 | 2023 | 2024 | 2025 | 2026 | 2027 |
|---|---|---|---|---|---|---|---|
| Spearman | our model | 0.841 | 0.716 | 0.684 | 0.881 | 0.701 | 0.714 |
|  | price-only network | 0.787 | 0.712 | 0.620 | 0.825 | 0.577 | 0.712 |
|  | base price only | 0.732 | 0.770 | 0.650 | 0.777 | 0.642 | 0.661 |
| Price error | our model | 0.529 | 0.554 | 0.779 | 0.442 | 0.640 | 0.634 |
|  | price-only network | 0.698 | 0.631 | 0.883 | 0.599 | 0.684 | 0.747 |
|  | base price only | 0.822 | 0.530 | 0.853 | 0.779 | 0.615 | 0.742 |
| Range error | our model | 0.365 | 0.380 | 0.520 | 0.319 | 0.422 | 0.463 |
|  | price-only network | 0.468 | 0.449 | 0.626 | 0.414 | 0.487 | 0.543 |
|  | base price only | 0.822 | 0.530 | 0.853 | 0.779 | 0.615 | 0.742 |
| Money, forecast / real | our model | 91% | 88% | 79% | 101% | 99% | 96% |
|  | price-only network | 137% | 105% | 94% | 144% | 122% | 92% |
|  | base price only | 28% | 30% | 24% | 28% | 32% | 24% |
| 10 crore sales | forecast / real | 8.8 / 11 | 1.7 / 5 | 3.9 / 6 | 15.1 / 21 | 4.3 / 5 | 5.7 / 6 |
| Sold players |  | 204 | 80 | 72 | 182 | 77 | 68 |

**Our model minus price-only network**

| Auctions | Price error | Range error | Spearman |
|---|---|---|---|
| Mini auctions | −0.083 [−0.135, −0.028] | −0.080 [−0.111, −0.047] | +0.048 [−0.022, +0.115] |
| Mega auctions | −0.164 [−0.206, −0.122] | −0.099 [−0.122, −0.076] | +0.055 [+0.034, +0.084] |

**Our model minus base price only**

| Auctions | Price error | Range error | Spearman |
|---|---|---|---|
| Mini auctions | −0.029 [−0.102, +0.049] | −0.235 [−0.317, −0.145] | +0.023 [−0.048, +0.085] |
| Mega auctions | −0.314 [−0.389, −0.240] | −0.458 [−0.536, −0.383] | +0.106 [+0.066, +0.149] |

|  | Mini (2023, 2024, 2026, 2027) | Mega (2022, 2025) |
|---|---|---|
| Base-price players kept at base, if sold | 70% | 70% |
| Wars found, if sold | 68% | 88% |
| Wars, forecast / real | 129 / 112 | 218 / 218 |
| Sold, forecast / real | 301 / 297 (of 572) | 383 / 386 (of 583) |
| Sold player ranked above unsold player (50% is guessing) | 58% | 70% |
| Real bidders among our first three (by guessing) | 45% (38%) | 36% (32%) |
| Buyer among our first three (by guessing) | 51% (41%) | 41% (34%) |
| Real price inside our 80% range | 86% | 90% |
| Ten dearest players, our average price / real | 37% | 56% |

## Appendix: what was learned, by the auction it was learned for

|  | 2022 | 2023 | 2024 | 2025 | 2026 | 2027 |
|---|---|---|---|---|---|---|
| f, mini | 0.27 | 0.27 | 0.24 | 0.26 | 0.23 | 0.26 |
| f, mega | 0.02 | 0.04 | 0.04 | 0.03 | 0.04 | 0.05 |
| Push a | 0.01 | 0.01 | 0.01 | 0.01 | 0.02 | 0.02 |
| Push b | 2.14 | 2.44 | 2.48 | 2.13 | 2.07 | 2.26 |
| Push c, mini | 2.37 | 2.70 | 2.78 | 2.57 | 2.80 | 3.00 |
| Push c, mega | 0.30 | 0.79 | 0.74 | 0.60 | 0.76 | 0.79 |
| Threshold halfway through, base 20 lakh | 165% | 160% | 169% | 164% | 167% | 160% |
| ... base 50 lakh | 66% | 73% | 81% | 82% | 84% | 81% |
| ... base 1 crore | 33% | 41% | 47% | 49% | 50% | 48% |
| ... base 2 crore | 16% | 23% | 27% | 29% | 30% | 29% |
| Base 1 crore, first player | 4% | 6% | 10% | 8% | 11% | 11% |
| Base 1 crore, last player | 244% | 303% | 211% | 333% | 224% | 215% |
| keen | 3.70 | 3.59 | 3.50 | 3.30 | 3.55 | 3.47 |

The threshold rows are the extra above the base price.

## Limitations

- The form of the rules was chosen with the 2022 to 2027 auctions in view. The numbers in them are learned from earlier auctions only. The next auction is the first fully blind test.
- Each player is forecast with the purses and squads teams really had at that moment.
- There are four mini auctions and two mega ones, so small differences can be luck.
