# squad_rl: learning to build an IPL auction squad

One franchise bids with a learned policy against nine rivals, in simulated auctions. It is rewarded for ending with a
squad that is stronger on the field than the rivals' squads.

This folder stands alone. It imports nothing from the rest of the repository (a test checks this) and holds no data.

## Parts

| File | What it does | Depends on |
|---|---|---|
| `config.py` | every setting | |
| `scenario.py` | the facts of an auction: players, order, purses, squads | |
| `impact.py` | Impact per ball and expected balls to a season value; the weak player | scenario |
| `valuation.py` | **interface** to the valuation model, and a table version of it | |
| `rivals.py` | the hidden limits of the rivals | valuation |
| `rules.py` | one sale: what a team can pay, the bar, the winner, the price | |
| `simulator.py` | whole auctions, hundreds side by side | rules, rivals |
| `squad_score.py` | Impact of a squad: best 12 and backups | scenario |
| `reward.py` | the reward at the end, and its penalty | squad_score |
| `observe.py`, `actions.py` | what the agent sees, and what it can do | simulator |
| `policies.py` | bidders that do not learn | actions |
| `agent.py`, `ppo.py` | the learned bidder and its training | all above |
| `evaluate.py` | policies compared on the same auctions and draws | |
| `standins.py` | made-up auctions, for tests | |
| `tables.py` | real auctions from the valuation model's result files | |

## Run

```
pip install -r squad_rl/requirements.txt
python -m pytest squad_rl/tests
python -m squad_rl.train --updates 120 --out outputs/first_run
python -m squad_rl.check_simulator --results <final-results/results> --steps <bid_increments.csv>
```

Several runs on one machine must share the cores, for example `OMP_NUM_THREADS=2` each on four cores. With more
threads than cores they slow each other down many times over.

## Plugging in the real inputs

1. **Valuations.** Write a class with `curve(state, lot)` and `typical_price()` (`valuation.py`). `state` gives every
   team's purse, size, overseas players, players per kind and role, and who owns whom, so the model can be asked again
   after each sale. The curves must be the final ones, after the push. `tables.py` already reads the exported curves,
   but those do not move with the simulated squads.
2. **Impact.** Give four numbers per player: batting and bowling Impact per ball, and balls faced and bowled per match,
   up to the auction date. `impact.expected` pulls players with few matches towards their role's average.
3. Call `build.build(cfg, pool=..., valuation=...)`.

## Switches for what is not decided

| Setting | Now | Other choices |
|---|---|---|
| `rules.fight_rule` | `bar`: a team fights only above the bar | `any`: any second bidder raises the price |
| `reward.kappa` | 1 | 0 only builds our own squad |
| `score.playing` | 12 | 11, before the Impact Player rule |
| `rivals.main_case` | false in training, mu and sigma vary | true: plain draws from the valuations |

Age, recent form and later seasons are not in the reward. They would enter through the four numbers per player, so no
other part has to change.

## Choices made here

- The best 12 is exact, but is picked before the balls are scaled to 120 per side, and the backups are picked after it.
- An empty place is filled by a weak player, the 10th percentile of his kind. So is a missing backup. Spare balls that
  the bowlers of a 12 cannot bowl go to a weak bowler.
- In later rounds the auction counts as over for the bar (`delta = 1`).
- `mu`, `sigma`, `kappa`, `beta` are the plan's names; the proposal writes g, d, lambda and beta.

## First results

**Ten ordinary bidders against the real auctions** (`check_simulator.py`, 400 whole auctions each, final curves of the
valuation model, which do not move with the simulated squads):

| | 2022 mega | 2023 | 2024 | 2025 mega | 2026 | 2027 |
|---|---|---|---|---|---|---|
| Sold, simulated / real | 189 / 204 | 74 / 80 | 64 / 72 | 167 / 182 | 69 / 77 | 66 / 68 |
| Crore, simulated / real | 468 / 552 | 140 / 167 | 161 / 230 | 592 / 639 | 190 / 215 | 214 / 223 |
| At base price, with the bar / real | 45% / 45% | 53% / 66% | 52% / 58% | 41% / 42% | 50% / 65% | 44% / 59% |
| At base price, without the bar | 12% | 21% | 19% | 16% | 25% | 24% |

**First training runs, on made-up auctions only.** They show that the learner works, and nothing about real auctions.
Two runs of 120 updates, about 24,000 auctions and 10 minutes each on two cores. D on 512 auctions not used in training:

| | Mini | Mega | Mega squads left incomplete |
|---|---|---|---|
| Ordinary bidder | -39 | -57 | 7% |
| Always the median | 8 | 145 | 1% |
| Rule of thumb on Impact | 87 | 222 | 8% |
| Learned, first / second run | 154 / 127 | 349 / 278 | 9% / 13% |

The standard errors of the differences to the ordinary bidder are 3 to 8. Two things to keep in mind:

- The ordinary bidder is easy to beat. Its limit is a random draw that moves with the rivals' draws, so it often pays
  most when everybody does. Even always bidding the median beats it. The rule of thumb is the fairer comparison.
- The learned bidder too often ends a mega auction short when it always takes its likeliest choice. Drawing its choices
  as in training, 0.4% to 6% of mega squads are incomplete.

## Not built yet

Right to match, the trophy model, season results as a second judge, the other learners of the plan, and ten learning teams.
