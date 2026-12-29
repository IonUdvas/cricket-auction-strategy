# Results

The model of the [README](../README.md) on six auctions. Each auction is
forecast from the auctions before it, starting with 2018. Mini auctions: 2023,
2024, 2026, 2027. Mega auctions: 2022, 2025. Money is in crore. Everything here
is produced by [notebooks/auction_model.ipynb](../notebooks/auction_model.ipynb),
with two training runs per auction and 1,000 simulated auctions per run.

## Prices (sold players)

| | Mini: model | Mini: base price only | Mega: model | Mega: base price only |
|---|---|---|---|---|
| Spearman | 0.691 | 0.680 | 0.864 | 0.755 |
| Price error, average of \|log(ours/real)\| | 0.670 | 0.679 | 0.511 | 0.802 |
| Range error (CRPS on log price) | 0.455 | 0.679 | 0.352 | 0.802 |
| Money, ours/real | 88% | 27% | 90% | 28% |
| Sales of 10 crore or more, ours / real | 14.8 / 22 | 0 / 22 | 21.5 / 32 | 0 / 32 |
| Players | 297 | 297 | 386 | 386 |

"Base price only" is the simplest forecast: everyone goes at his base price.

Model minus base price, with a 95% interval from resampling players:

| | Mini | Mega | All |
|---|---|---|---|
| Price error | −0.009 [−0.088, +0.074] | −0.291 [−0.359, −0.225] | −0.168 [−0.220, −0.116] |
| Range error | −0.224 [−0.306, −0.141] | −0.450 [−0.519, −0.379] | −0.351 [−0.406, −0.296] |
| Spearman | +0.011 [−0.065, +0.076] | +0.109 [+0.069, +0.151] | |

The 80% range holds the real price for 86% of players in mini auctions and 89% in mega. The ten dearest players of an auction come out too cheap: our average price is 36% of the real one in mini auctions and 52% in mega.

## By auction

| | 2022 | 2023 | 2024 | 2025 | 2026 | 2027 |
|---|---|---|---|---|---|---|
| Spearman | 0.850 | 0.712 | 0.680 | 0.878 | 0.681 | 0.691 |
| ... base price only | 0.732 | 0.770 | 0.650 | 0.777 | 0.642 | 0.661 |
| Price error | 0.545 | 0.584 | 0.790 | 0.473 | 0.655 | 0.661 |
| ... base price only | 0.822 | 0.530 | 0.853 | 0.779 | 0.615 | 0.742 |
| Range error | 0.369 | 0.395 | 0.533 | 0.333 | 0.429 | 0.475 |
| Money, ours/real | 83% | 92% | 77% | 96% | 96% | 90% |
| 10 crore sales, ours / real | 7.9 / 11 | 1.7 / 5 | 3.8 / 6 | 13.6 / 21 | 4.1 / 5 | 5.1 / 6 |

## Sold, unsold, war, teams

| | Mini | Mega |
|---|---|---|
| Base-price players kept at base | 68% | 70% |
| War players given a war | 68% | 86% |
| Called right, war or base | 68% | 79% |
| Wars, ours / real | 129 / 112 | 206 / 218 |
| Sold, ours / real | 318 / 297 (of 572) | 363 / 386 (of 583) |
| Sold player ranked above unsold player (50% is guessing) | 59% | 67% |
| Real bidders among our first three (by guessing) | 44% (38%) | 39% (32%) |
| Buyer among our first three (by guessing) | 53% (41%) | 43% (34%) |

## With mock prices (the extension)

| | Mini: model | Mini: with mocks | Mega: model | Mega: with mocks |
|---|---|---|---|---|
| Spearman | 0.691 | 0.655 | 0.864 | 0.866 |
| Price error | 0.670 | 0.680 | 0.511 | 0.498 |
| Range error | 0.455 | 0.475 | 0.352 | 0.345 |
| Money, ours/real | 88% | 98% | 90% | 92% |
| Sales of 10 crore or more (real 22 and 32) | 14.8 | 17.8 | 21.5 | 23.1 |

Price error by auction, with mocks: 2022 0.545 (no mocks exist), 2023 0.572, 2024 0.773, 2025 0.446, 2026 0.621, 2027 0.777. So mocks lower it in 2023 to 2026 and raise it in 2027.

With mocks minus the model, with a 95% interval: price error +0.010 [−0.050, +0.072] in mini auctions and −0.013 [−0.020, −0.007] in mega; Spearman −0.036 [−0.080, +0.006] and +0.002 [+0.001, +0.005]. In mini auctions the difference could be luck.

Sold players with a mock price, price error:

| | 2023 | 2024 | 2025 | 2026 | 2027 |
|---|---|---|---|---|---|
| Players | 9 | 11 | 28 | 38 | 36 |
| Model | 1.099 | 0.909 | 0.674 | 0.859 | 0.966 |
| Model with mocks | 0.990 | 0.794 | 0.498 | 0.789 | 1.187 |
| The mock price itself | 0.990 | 0.803 | 0.386 | 0.852 | 1.262 |
| s used | own spread | own spread | 1.228 | 0.912 | 1.012 |

## What was learned

Each column was learned from the auctions before the one it is named after.

| | 2022 | 2023 | 2024 | 2025 | 2026 | 2027 |
|---|---|---|---|---|---|---|
| f, mini | 0.29 | 0.26 | 0.23 | 0.27 | 0.25 | 0.28 |
| f, mega | 0.08 | 0.06 | 0.05 | 0.08 | 0.10 | 0.09 |
| Push a | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | 0.02 |
| Push b | 2.09 | 2.52 | 2.50 | 2.11 | 2.18 | 2.35 |
| Push c, mini | 2.18 | 2.53 | 2.65 | 2.41 | 2.56 | 2.93 |
| Push c, mega | 0.33 | 0.84 | 0.78 | 0.61 | 0.82 | 0.84 |
| Threshold halfway through, base 20 lakh | 142% | 150% | 134% | 150% | 159% | 159% |
| ... base 50 lakh | 71% | 76% | 67% | 76% | 80% | 80% |
| ... base 1 crore | 43% | 45% | 40% | 45% | 48% | 48% |
| ... base 2 crore | 25% | 27% | 24% | 27% | 28% | 28% |
| Base 1 crore, first player | 8% | 10% | 9% | 10% | 11% | 11% |
| Base 1 crore, last player | 256% | 202% | 179% | 202% | 213% | 213% |
| keen | 3.71 | 3.59 | 3.63 | 3.38 | 3.48 | 3.35 |
| β₁, need in his role | 0.13 | 0.13 | 0.14 | 0.14 | 0.19 | 0.18 |
| β₂, overseas places used | −0.51 | −0.56 | −0.50 | −0.50 | −0.49 | −0.51 |

The threshold rows are the extra above the base price. In 2027 a team two players short in his role values him exp(0.18 · 2/3), about 13%, more than a team that is not short. An overseas player is worth exp(−0.51 · 6/8), about 32% less, to a team with six of its eight overseas places used.

## One example: Cameron Green, 2026

Base price 2 crore; KKR bought him for 25.2.

| | Model | With mocks (21 and 30.5) |
|---|---|---|
| Chance he is sold | 67% | 97% |
| Chance of a war, if sold | 80% | 99% |
| Typical price (median) | 7.0 | 13.9 |
| Average price | 9.3 | 15.3 |
| 80% range | 2.0 to 20.1 | 6.3 to 26.3 |
| Chance of 10 crore or more | 36% | 71% |
| KKR's final bid, middle and spread | 1.70, 1.88 | 9.99, 1.20 |

The notebook writes the distribution of every team for every player (10,221 of them) to `valuation_distributions.csv`. The normal is close to the simulated bids: chances are off by at most 1.4% for half of them and 4.0% for 9 in 10.

## Limitations

- The numbers in the rules are learned from earlier auctions only, but the form
  of the rules was chosen with the 2022 to 2027 auctions in view. The next
  auction is the first fully blind test.
- Each player is forecast with the purses and squads the teams really had at
  that moment.
- There are four mini auctions and two mega ones, so small differences can be
  luck.
- The dearest players come out too cheap.
- The home-ground numbers are inputs of the network, but giving every team the
  same home ground does not make the forecast of the bids worse.
