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
| Our model | 0.432 | 0.635 | 0.621 |
| Price-only network | 0.599 | 0.684 | 0.747 |
| Base price only | 0.779 | 0.615 | 0.742 |
| Mocks, followed blindly |  | 0.586 | 0.842 |
| Our model with mocks |  | 0.621 | 0.771 |

### Range error (CRPS on log price)

| Method | 2025 | 2026 | 2027 |
|---|---|---|---|
| Our model | 0.314 | 0.424 | 0.462 |
| Price-only network | 0.414 | 0.487 | 0.543 |
| Base price only | 0.779 | 0.615 | 0.742 |
| Mocks, followed blindly |  | 0.586 | 0.842 |
| Our model with mocks |  | 0.421 | 0.578 |

### Spearman correlation with the real prices

| Method | 2025 | 2026 | 2027 |
|---|---|---|---|
| Our model | 0.883 | 0.703 | 0.719 |
| Price-only network | 0.825 | 0.577 | 0.712 |
| Base price only | 0.777 | 0.642 | 0.661 |
| Mocks, followed blindly |  | 0.696 | 0.567 |
| Our model with mocks |  | 0.658 | 0.555 |

### Money, forecast / real

| Method | 2025 | 2026 | 2027 |
|---|---|---|---|
| Our model | 100% | 97% | 94% |
| Price-only network | 144% | 122% | 92% |
| Base price only | 28% | 32% | 24% |
| Mocks, followed blindly |  | 98% | 91% |
| Our model with mocks |  | 101% | 99% |

A forecast with one price and no range has the same number for price error and range error.

**Price-only network:** a standard regression with a neural network (one hidden layer of 32), from a player to log(price). It sees 46 facts about the player (career, recent form, IPL record, age, capped or not, overseas or not, base price, last salary) and his 44 role tags. It learns from the prices of the players sold in earlier auctions. It sees no team, squad, need, purse, scarcity or bid.

**Base price only:** every player goes at his base price.

**Mocks, followed blindly (2026 and 2027):** the mock auctions taken as the forecast. A player is sold if a mock sold him, at the geometric mean of his mock prices. Everyone else is unsold, and where such a player was really sold his base price stands in for the missing price: 39 of 77 sold players in 2026 and 32 of 68 in 2027. 2026 is Ashwin's mock (68 players sold) with JioStar's (28 players) added; 2027 is Ashwin's (65 sold, all open places filled) with three single reports.

Differences with a 95% interval, from drawing the players again 2,000 times. For the errors below 0 is better for our model, for Spearman above 0:

**Our model minus price-only network**

| Auction | Price error | Range error | Spearman |
|---|---|---|---|
| 2025 | −0.167 [−0.222, −0.109] | −0.100 [−0.134, −0.069] | +0.058 [+0.025, +0.091] |
| 2026 | −0.049 [−0.142, +0.047] | −0.063 [−0.130, −0.002] | +0.126 [−0.019, +0.307] |
| 2027 | −0.126 [−0.227, −0.018] | −0.081 [−0.144, −0.020] | +0.007 [−0.074, +0.112] |
| All of them | −0.131 [−0.175, −0.084] | −0.087 [−0.113, −0.062] | +0.064 [+0.006, +0.123] |

**Our model minus base price only**

| Auction | Price error | Range error | Spearman |
|---|---|---|---|
| 2025 | −0.346 [−0.455, −0.239] | −0.465 [−0.572, −0.359] | +0.106 [+0.051, +0.160] |
| 2026 | +0.020 [−0.109, +0.150] | −0.191 [−0.345, −0.042] | +0.061 [−0.082, +0.207] |
| 2027 | −0.121 [−0.296, +0.060] | −0.279 [−0.471, −0.096] | +0.059 [−0.072, +0.196] |
| All of them | −0.213 [−0.288, −0.134] | −0.362 [−0.445, −0.283] | +0.075 [+0.010, +0.144] |

**Our model minus mocks, followed blindly**

| Auction | Price error | Range error | Spearman |
|---|---|---|---|
| 2026 | +0.049 [−0.152, +0.225] | −0.162 [−0.338, −0.005] | +0.007 [−0.126, +0.151] |
| 2027 | −0.221 [−0.471, +0.038] | −0.380 [−0.617, −0.151] | +0.153 [−0.017, +0.345] |
| All of them | −0.078 [−0.238, +0.074] | −0.264 [−0.411, −0.126] | +0.080 [−0.033, +0.203] |

**Our model minus our model with mocks**

| Auction | Price error | Range error | Spearman |
|---|---|---|---|
| 2026 | +0.014 [−0.126, +0.145] | +0.003 [−0.091, +0.085] | +0.045 [−0.044, +0.163] |
| 2027 | −0.150 [−0.336, +0.042] | −0.116 [−0.246, +0.008] | +0.164 [+0.002, +0.331] |
| All of them | −0.063 [−0.178, +0.047] | −0.053 [−0.133, +0.021] | +0.105 [+0.017, +0.205] |

The forecast puts five training runs together. Each of them alone:

| Every training run on its own, average ± spread | Price error | Range error | Spearman |
|---|---|---|---|
| 2025 | 0.436 ± 0.010 | 0.317 ± 0.001 | 0.880 ± 0.002 |
| 2026 | 0.628 ± 0.009 | 0.423 ± 0.002 | 0.699 ± 0.009 |
| 2027 | 0.651 ± 0.012 | 0.469 ± 0.004 | 0.707 ± 0.008 |

## Unsold, base price or war

The forecast is the likeliest of the three outcomes: unsold with chance 1 − P(sold), base price with P(sold) · (1 − P(war | sold)), war with P(sold) · P(war | sold). There is no cut-off to tune. The mocks: unsold if no mock sold him, base price if the mock price is his base price, war if above.

| Forecast by | Auction | Really | Forecast unsold | Forecast base price | Forecast war | Players | Called right |
|---|---|---|---|---|---|---|---|
| our model | 2025 | unsold | 65 | 24 | 13 | 102 | 61% |
|  |  | base price | 37 | 25 | 15 | 77 |  |
|  |  | war | 16 | 5 | 84 | 105 |  |
| our model | 2026 | unsold | 55 | 11 | 13 | 79 | 43% |
|  |  | base price | 38 | 4 | 8 | 50 |  |
|  |  | war | 19 | 0 | 8 | 27 |  |
| our model | 2027 | unsold | 43 | 8 | 13 | 64 | 54% |
|  |  | base price | 22 | 11 | 7 | 40 |  |
|  |  | war | 10 | 1 | 17 | 28 |  |
| mocks blindly | 2026 | unsold | 56 | 12 | 11 | 79 | 49% |
|  |  | base price | 30 | 7 | 13 | 50 |  |
|  |  | war | 9 | 4 | 14 | 27 |  |
| mocks blindly | 2027 | unsold | 48 | 8 | 8 | 64 | 53% |
|  |  | base price | 24 | 6 | 10 | 40 |  |
|  |  | war | 8 | 4 | 16 | 28 |  |
| our model with mocks | 2026 | unsold | 56 | 12 | 11 | 79 | 46% |
|  |  | base price | 38 | 4 | 8 | 50 |  |
|  |  | war | 16 | 0 | 11 | 27 |  |
| our model with mocks | 2027 | unsold | 42 | 8 | 14 | 64 | 52% |
|  |  | base price | 20 | 9 | 11 | 40 |  |
|  |  | war | 10 | 1 | 17 | 28 |  |

## How close simulated auctions are to the real ones

Average over the simulated auctions, with the range that holds 80% of them. Prices in crore.

|  | 2025 simulated | 2025 real | 2026 simulated | 2026 real | 2027 simulated | 2027 real |
|---|---|---|---|---|---|---|
| Players unsold | 98 (88 to 107) | 102 | 77 (70 to 85) | 79 | 57 (50 to 63) | 64 |
| Players sold at the base price | 81 (72 to 91) | 77 | 43 (36 to 50) | 50 | 38 (32 to 45) | 40 |
| Players in a war | 105 (96 to 114) | 105 | 36 (30 to 42) | 27 | 37 (31 to 43) | 28 |
| Teams that raise a hand in a war | 3.0 (2.9 to 3.1) | 2.8 | 2.7 (2.5 to 2.9) | 2.9 | 2.7 (2.5 to 2.8) | 2.3 |
| Money spent | 616.4 (544.6 to 693.1) | 639.2 | 201.2 (159.8 to 242.9) | 215.5 | 215.1 (169.8 to 261.3) | 223.3 |
| Median price | 1.7 (1.4 to 2.0) | 1.5 | 1.1 (0.8 to 1.6) | 1.0 | 1.1 (0.8 to 1.5) | 0.9 |
| Price, 75th percentile | 3.8 (3.3 to 4.4) | 4.2 | 3.2 (2.2 to 4.2) | 2.4 | 3.4 (2.4 to 4.5) | 3.2 |
| Price, 90th percentile | 8.2 (7.0 to 9.6) | 10.7 | 6.8 (5.2 to 8.5) | 7.7 | 7.8 (5.8 to 10.0) | 7.7 |
| Dearest player | 35.6 (23.2 to 51.5) | 27.0 | 18.7 (12.2 to 26.2) | 25.2 | 21.4 (14.8 to 29.0) | 28.0 |

| Team | 2025 forecast | 2025 real | 2026 forecast | 2026 real | 2027 forecast | 2027 real |
|---|---|---|---|---|---|---|
| CSK | 53.0 | 55.0 | 42.3 | 41.0 | 21.1 | 14.7 |
| DC | 77.2 | 72.8 | 20.1 | 21.4 | 40.2 | 36.8 |
| GT | 40.6 | 68.8 | 10.4 | 10.9 | 5.1 | 3.8 |
| KKR | 51.2 | 51.0 | 33.2 | 63.9 | 16.6 | 31.4 |
| LSG | 64.1 | 68.9 | 14.6 | 18.4 | 56.2 | 34.0 |
| MI | 85.9 | 44.8 | 0.8 | 2.2 | 7.3 | 30.1 |
| PBKS | 70.8 | 110.2 | 10.9 | 8.0 | 20.6 | 12.7 |
| RCB | 94.9 | 82.2 | 5.8 | 16.1 | 4.1 | 4.5 |
| RR | 50.9 | 40.7 | 24.4 | 13.4 | 23.1 | 25.7 |
| SRH | 27.9 | 44.8 | 38.7 | 20.1 | 20.7 | 29.6 |

Correlation between forecast and real spending: 0.43 (2025), 0.70 (2026), 0.64 (2027).

## What drives a value

Shapley values of the middle value. *Level*: what makes one player worth more than another. *Between teams*: what makes one team value the same player above another.

| Idea | Level 2025 | Level 2026 | Level 2027 | Between teams 2025 | Between teams 2026 | Between teams 2027 |
|---|---|---|---|---|---|---|
| Base price and last salary | 20% | 24% | 23% | 7% | 15% | 13% |
| IPL record | 20% | 19% | 18% | 9% | 8% | 12% |
| Career record | 12% | 14% | 13% | 6% | 10% | 7% |
| Home grounds | 7% | 8% | 9% | 6% | 8% | 8% |
| Age, capped, overseas | 6% | 7% | 9% | 3% | 4% | 4% |
| Recent form | 6% | 7% | 7% | 3% | 5% | 4% |
| Scarcity and demand | 8% | 6% | 6% | 6% | 6% | 6% |
| The team's needs and squad | 6% | 6% | 6% | 27% | 19% | 19% |
| Roles and style | 5% | 6% | 5% | 2% | 2% | 4% |
| Which team it is | 2% | 2% | 2% | 22% | 19% | 20% |
| Stage of the auction | 8% | 3% | 2% | 11% | 5% | 4% |

Does each input push the value the right way? One thing is changed, everything that follows from it with it, all else stays. In brackets: in how many of that auction's trained networks the value moves the way it should.

| What changes, all else equal | 2025 | 2026 | 2027 | Right sign, all of 2022 to 2027 |
|---|---|---|---|---|
| The team has none of his role, against all it wants | +6.5% (5 of 5) | −2.1% (1 of 5) | −3.4% (2 of 5) | 13 of 30 |
| Half as many players of his role still to come | +2.2% (5 of 5) | +2.7% (5 of 5) | +3.5% (5 of 5) | 28 of 30 |
| Seven teams still need his role, against three | +13.7% (5 of 5) | +10.3% (5 of 5) | +8.8% (5 of 5) | 30 of 30 |
| Seven overseas players held, against two: overseas player | −14.6% (5 of 5) | −11.5% (5 of 5) | −11.7% (5 of 5) | 30 of 30 |
| Seven overseas players held, against two: Indian player | +0.0% | +0.0% | +0.0% | no claim |
| Ten places left, against three | +1.0% | +0.2% | +0.3% | no claim |
| Late in the auction (90% over), against early (10%) | −31.2% | −9.5% | −7.3% | no claim |
| Base price 2 crore, against 50 lakh | +58.7% (5 of 5) | +51.9% (5 of 5) | +60.5% (5 of 5) | 30 of 30 |
| Last salary 10 crore, against 50 lakh | +11.1% (5 of 5) | +10.1% (5 of 5) | +11.0% (5 of 5) | 30 of 30 |
| Age 33, against 23 | −20.9% (5 of 5) | −19.4% (5 of 5) | −22.3% (5 of 5) | 30 of 30 |

**A team's own need works mostly through the plan.** A team that has none of the player's role, against one that has all it wants, values him 8% lower in the mini auctions and 8% higher in the mega auctions (18 networks). That is not the whole effect. The bidding agent pays a penalty for a role that is still empty at the end, so its plan adds 51% in the mini and 3% in the mega auctions. Together the limit, up to which the team bids, is 38% higher in the mini and 11% higher in the mega auctions, and it is higher in all 18 networks. In a mini auction most teams already have the players of a role they need, so the value has few examples to learn from. In the recorded bids (a separate check, not in the notebook): among the teams that could bid for the same sold player, one more place a team is short of goes with about 7 points more chance of bidding in 2025 and in 2026 and 1 point in 2027, and of these only 2025 is clearly above zero.

## Which teams think alike

Correlation between two teams' values over the players, after taking away the average of all teams for each player, on the value before needs (what a team likes, whatever its squad). The full matrices are in `team_similarity.csv`.

| Auction | Most alike | Least alike |
|---|---|---|
| 2025 | LSG and CSK (0.65), RR and PBKS (0.63), RR and DC (0.57) | SRH and KKR (−0.72), RR and MI (−0.71), PBKS and MI (−0.68) |
| 2026 | PBKS and CSK (0.91), RR and PBKS (0.89), SRH and PBKS (0.86) | SRH and KKR (−0.92), KKR and CSK (−0.91), PBKS and KKR (−0.87) |
| 2027 | RCB and KKR (0.86), LSG and GT (0.85), RCB and MI (0.74) | SRH and KKR (−0.86), SRH and RCB (−0.79), SRH and MI (−0.70) |

| Share of the doubt that all teams have in common | Lower quarter | Median | Upper quarter |
|---|---|---|---|
| 2025 | 79% | 85% | 88% |
| 2026 | 81% | 86% | 88% |
| 2027 | 77% | 82% | 85% |

The picture before needs is much the same in all three auctions (average correlation 0.68, where 1 is the same picture). With needs and auction state added it changes from auction to auction (0.17), because needs do. Teams that look alike here do not bid for the same players more often in the real auctions (rank correlation 0.03 in 2025, 0.03 in 2026, −0.11 in 2027). So this describes what the model learned about the teams. It is not proof of how they behave.

## One player, step by step

The value of an average player of that auction, the factor by which each idea moves it, the team's value, its limit, and the limit after the push of a war, for the three teams that value him most.

**Cameron Green, 2026** (base 2, KKR paid 25.2)

|  | DC | KKR | CSK |
|---|---|---|---|
| Average player, crore | 0.36 | 0.35 | 0.36 |
| Roles and style | × 1.13 | × 1.15 | × 1.13 |
| Career record | × 1.24 | × 1.25 | × 1.23 |
| Recent form | × 1.29 | × 1.30 | × 1.29 |
| IPL record | × 1.21 | × 1.20 | × 1.22 |
| Base price and last salary | × 1.66 | × 1.66 | × 1.68 |
| Age, capped, overseas | × 1.11 | × 1.12 | × 1.11 |
| Home grounds | × 1.10 | × 1.08 | × 1.11 |
| The team's needs and squad | × 0.97 | × 1.04 | × 0.93 |
| Scarcity and demand | × 1.30 | × 1.34 | × 1.28 |
| Stage of the auction | × 1.12 | × 1.10 | × 1.11 |
| Which team it is | × 1.02 | × 0.94 | × 1.02 |
| Value, crore | 2.29 | 2.24 | 2.23 |
| Training runs that pay the base price | 3 of 5 | 1 of 5 | 1 of 5 |
| Limit, crore | 2.05 | 2.09 | 2.34 |
| Limit in a war, crore | 2.05 | 2.09 | 2.50 |
| Base price, crore | 2.00 | 2.00 | 2.00 |

**Matheesha Pathirana, 2027** (base 2, really 28.0)

|  | LSG | DC | RR |
|---|---|---|---|
| Average player, crore | 0.38 | 0.42 | 0.40 |
| Roles and style | × 1.04 | × 1.04 | × 1.04 |
| Career record | × 1.07 | × 1.05 | × 1.06 |
| Recent form | × 0.89 | × 0.88 | × 0.89 |
| IPL record | × 1.48 | × 1.42 | × 1.44 |
| Base price and last salary | × 1.87 | × 1.84 | × 1.86 |
| Age, capped, overseas | × 1.19 | × 1.20 | × 1.19 |
| Home grounds | × 1.37 | × 1.37 | × 1.39 |
| The team's needs and squad | × 0.99 | × 0.96 | × 0.97 |
| Scarcity and demand | × 0.96 | × 0.95 | × 0.96 |
| Stage of the auction | × 1.04 | × 1.02 | × 1.02 |
| Which team it is | × 1.00 | × 1.02 | × 0.97 |
| Value, crore | 1.67 | 1.64 | 1.62 |
| Training runs that pay the base price | 5 of 5 | 0 of 5 | 0 of 5 |
| Limit, crore | 2.57 | none | none |
| Limit in a war, crore | 3.01 | none | none |
| Base price, crore | 2.00 | 2.00 | 2.00 |

At its middle value a team may or may not pay the base price, and the training runs need not agree. The table says in how many of them it does, and the two limits are averaged over those runs only, so a limit can be above the averaged value. A limit below the war threshold gets no push. These are middle values. The price is the second-highest pushed limit of all teams, each with its own spread around its middle, so it can lie far above them.

## Appendix: all auctions

|  |  | 2022 | 2023 | 2024 | 2025 | 2026 | 2027 |
|---|---|---|---|---|---|---|---|
| Spearman | our model | 0.843 | 0.713 | 0.679 | 0.883 | 0.703 | 0.719 |
|  | price-only network | 0.787 | 0.712 | 0.620 | 0.825 | 0.577 | 0.712 |
|  | base price only | 0.732 | 0.770 | 0.650 | 0.777 | 0.642 | 0.661 |
| Price error | our model | 0.534 | 0.570 | 0.792 | 0.432 | 0.635 | 0.621 |
|  | price-only network | 0.698 | 0.631 | 0.883 | 0.599 | 0.684 | 0.747 |
|  | base price only | 0.822 | 0.530 | 0.853 | 0.779 | 0.615 | 0.742 |
| Range error | our model | 0.365 | 0.380 | 0.523 | 0.314 | 0.424 | 0.462 |
|  | price-only network | 0.468 | 0.449 | 0.626 | 0.414 | 0.487 | 0.543 |
|  | base price only | 0.822 | 0.530 | 0.853 | 0.779 | 0.615 | 0.742 |
| Money, forecast / real | our model | 89% | 87% | 78% | 100% | 97% | 94% |
|  | price-only network | 137% | 105% | 94% | 144% | 122% | 92% |
|  | base price only | 28% | 30% | 24% | 28% | 32% | 24% |
| 10 crore sales | forecast / real | 8.9 / 11 | 1.7 / 5 | 3.9 / 6 | 15.2 / 21 | 4.2 / 5 | 5.5 / 6 |
| Sold players |  | 204 | 80 | 72 | 182 | 77 | 68 |

**Our model minus price-only network**

| Auctions | Price error | Range error | Spearman |
|---|---|---|---|
| Mini auctions | −0.080 [−0.132, −0.026] | −0.079 [−0.108, −0.047] | +0.048 [−0.017, +0.112] |
| Mega auctions | −0.165 [−0.207, −0.124] | −0.102 [−0.126, −0.078] | +0.057 [+0.035, +0.087] |

**Our model minus base price only**

| Auctions | Price error | Range error | Spearman |
|---|---|---|---|
| Mini auctions | −0.027 [−0.098, +0.051] | −0.234 [−0.315, −0.144] | +0.023 [−0.041, +0.085] |
| Mega auctions | −0.316 [−0.389, −0.244] | −0.461 [−0.537, −0.386] | +0.108 [+0.067, +0.151] |

|  | Mini (2023, 2024, 2026, 2027) | Mega (2022, 2025) |
|---|---|---|
| Base-price players kept at base, if sold | 68% | 72% |
| Wars found, if sold | 70% | 86% |
| Wars, forecast / real | 131 / 112 | 211 / 218 |
| Sold, forecast / real | 302 / 297 (of 572) | 384 / 386 (of 583) |
| Sold player ranked above unsold player (50% is guessing) | 60% | 70% |
| Real bidders among our first three (by guessing) | 43% (38%) | 37% (32%) |
| Buyer among our first three (by guessing) | 50% (41%) | 39% (34%) |
| Real price inside our 80% range | 85% | 90% |
| Ten dearest players, our average price / real | 36% | 56% |

## Appendix: what was learned, by the auction it was learned for

|  | 2022 | 2023 | 2024 | 2025 | 2026 | 2027 |
|---|---|---|---|---|---|---|
| f, mini | 0.34 | 0.38 | 0.34 | 0.34 | 0.34 | 0.37 |
| f, mega | 0.01 | 0.06 | 0.06 | 0.06 | 0.05 | 0.06 |
| Push a | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 |
| Push b | 2.37 | 2.77 | 2.79 | 2.39 | 2.40 | 2.54 |
| Push c, mini | 2.15 | 2.40 | 2.55 | 2.38 | 2.52 | 2.63 |
| Push c, mega | 0.25 | 0.74 | 0.65 | 0.53 | 0.70 | 0.70 |
| Threshold halfway through, base 20 lakh | 195% | 173% | 172% | 187% | 167% | 167% |
| ... base 50 lakh | 78% | 73% | 76% | 90% | 84% | 84% |
| ... base 1 crore | 39% | 38% | 41% | 52% | 50% | 50% |
| ... base 2 crore | 20% | 20% | 22% | 30% | 30% | 30% |
| Base 1 crore, first player | 5% | 6% | 6% | 11% | 11% | 11% |
| Base 1 crore, last player | 288% | 260% | 274% | 256% | 224% | 224% |
| keen | 3.21 | 3.25 | 3.11 | 2.92 | 3.21 | 3.06 |

The threshold rows are the extra above the base price.

## Limitations

- The form of the rules was chosen with the 2022 to 2027 auctions in view. The numbers in them are learned from earlier auctions only. The next auction is the first fully blind test.
- Each player is forecast with the purses and squads teams really had at that moment.
- There are four mini auctions and two mega ones, so small differences can be luck.
