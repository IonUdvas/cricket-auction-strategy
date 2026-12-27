# Results of the full run (27 December 2026)

Every fit, baseline, ablation and explainability study was run on Kaggle at
commit `e3d6c48`: 597 fits, 316 tests passed, no section failed. Each auction is
forecast from the auctions before it only. Averages are over 2022 to 2026.

Price error is the mean of |log(forecast / paid)| over sold players. Bid loss is
the held-out negative log-likelihood of the recorded bids, per row. Lower is
better for both. "Alternate" is `src/alternate_model.py`; "default" is the
network that sees the purse, with the same war model.

## Prices

| Model | 2022 | 2023 | 2024 | 2025 | 2026 | Mean |
|---|---|---|---|---|---|---|
| Alternate, with mock prices | 0.510 | 0.518 | 0.726 | 0.446 | 0.582 | **0.556** |
| Default | 0.509 | 0.548 | 0.750 | 0.451 | 0.632 | 0.578 |
| Alternate, no mock prices | 0.510 | 0.533 | 0.776 | 0.457 | 0.619 | 0.579 |
| Boosted trees | 0.610 | 0.631 | 0.807 | 0.579 | 0.698 | 0.665 |
| Base price | 0.822 | 0.530 | 0.853 | 0.779 | 0.615 | 0.720 |

There are no mock prices for 2022. Error saved by the alternate method, with 95% intervals:

- With mock prices: 0.163 [0.096, 0.232] against the base price, 0.109
  [0.056, 0.163] against boosted trees, 0.022 [-0.020, 0.062] against the default.
  The last one could be luck.
- Without mock prices it ties with the default: -0.001 [-0.024, 0.023]. It is
  better on players sold at base (0.053) and worse above base (-0.096).

The ten biggest sales of an auction are forecast at 55% of what was paid with
mock prices and 38% without.

## Bids

| | Default | Alternate |
|---|---|---|
| Bid loss, mean of three runs | 0.520 | 0.521 |
| Real buyer among the first three guesses | 47.0% | 43.5% |

The alternate method has the lower bid loss in 5 of 15 auction and run pairs.

## Settings

33 settings of the network and the agent were tried one at a time on earlier
auctions, and the winners were then fitted together. The winners as one bundle
lost to the starting values for every auction, so the starting values stay.
Several winners do help alone (a hidden layer of 16 saves 0.007 of bid loss,
standard error 0.003); they were not tried in smaller combinations.

- **Follow share:** 0 for mega and 0.47 for mini auctions, fitted on 2018 to
  2026. On the next auction's bids, two shares and one 30% share score the same
  (0.517).
- **War model:** shrinkage of 30 lots and 240 balls for the next auction, a
  difference of 0.001 in price error. For 2023 and 2024 the reported run also
  used a 0.6 threshold and the network's own price, and for 2025 a model that
  does not learn from unsold players. Each was chosen on the auctions before it.
  For the next auction all three are back at the repo's values.
- **Mock prices:** weight 0.73, learned from 2023 to 2026.

## What the inputs add

- Without the CAPE and venue inputs the price error is 0.5803 against 0.5794 with
  them: a gain of 0.001 [-0.005, 0.006], which could be luck.
- Without the shared lot effect the default network's bid loss per lot is worse in
  6 of 6 comparisons (three auctions, two runs), and so is its price error on
  players sold at base. Its error above base, and the loss with every row
  weighted equally, are better in 6 of 6.
