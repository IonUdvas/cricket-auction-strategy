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
| `cape_impact.py` | those numbers for real players, from CAPE before each auction | the CAPE engine, outside this repository |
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
| `season_result.py` | squads scored on what their players really did that season | cape_impact |
| `standins.py` | made-up auctions, for tests | |
| `tables.py` | real auctions from the valuation model's result files | |

## Run

```
pip install -r squad_rl/requirements.txt
python -m pytest squad_rl/tests
python -m squad_rl.train --updates 120 --out outputs/first_run
python -m squad_rl.check_simulator --results <final-results/results> --steps <bid_increments.csv>
python -m squad_rl.season_result --help
```

Several runs on one machine must share the cores, for example `OMP_NUM_THREADS=2` each on four cores. With more
threads than cores they slow each other down many times over.

## Plugging in the real inputs

1. **Valuations.** Write a class with `curve(state, lot)` and `typical_price()` (`valuation.py`). `state` gives every
   team's purse, size, overseas players, players per kind and role, and who owns whom, so the model can be asked again
   after each sale. The curves must be the final ones, after the push. `tables.py` already reads the exported curves,
   but those do not move with the simulated squads.
2. **Impact.** `cape_impact.py` makes the four numbers per player (Impact per ball and balls per match, batting and bowling)
   for the 2022 to 2027 auctions. It needs one CAPE fit per auction, each on earlier matches only, and the private
   ball-by-ball file. Its output stays out of the repository.
3. `python -m squad_rl.train --results ... --steps ... --impact ...` trains on varied copies of the 2022 to 2024 auctions
   and tests on 2025 to 2027. `build.build(cfg, pool, valuation)` takes any other pool and valuation.

## Switches for what is not decided

| Setting | Now | Other choices |
|---|---|---|
| `rules.fight_rule` | `bar`: a team fights only above the bar | `any`: any second bidder raises the price |
| `reward.penalty_factor` | 6 | M in multiples of the largest gap between complete squads |
| `rules.keep_complete` | off | on: hard limits that keep our squad on the way to a complete one (`actions.complete`) |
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

The 2024 shortfall (70% of the real money) comes from the valuations, not from playing whole auctions: the published forecast of
one player at a time reaches only 63% there. Three players explain 51 of the 69 crore: Mitchell Starc, Pat Cummins and Daryl Mitchell.

**Training on real auctions.** Trained on varied copies of 2022 to 2024 and tested on 2025 to 2027, which it never saw: 1,024
simulated auctions each, rivals at mu = 0 and sigma = 1. D is our Impact less the soft maximum of the rivals'. First / second run:

| | 2025 mega | 2026 | 2027 |
|---|---|---|---|
| Ordinary bidder | -21 | -11 | -23 |
| Rule of thumb on Impact | 73 | 48 | 14 |
| Learned, penalty factor 6 | 150 / 150 | 71 / 78 | 42 / 44 |

The standard errors of the differences to the ordinary bidder are below 2. A run of 120 updates takes 29 minutes on one core.

**Incomplete squads**, learned bidder, 2025 mega (at most 0.3% in the two mini auctions):

| | First run | Second run | D |
|---|---|---|---|
| Penalty factor 2, as in the plan | 2.6% | 7.4% | 150 / 145 |
| **Penalty factor 6** (now the default) | 0.3% | 1.0% | 150 / 150 |
| Penalty factor 20 | 16.7% | 1.3% | 126 / 143 |
| Factor 2 and hard limits (`rules.keep_complete`) | 0.1% | 0.1% | 158 / 153 |

Runs made before the critic learned from every lot (commit cb315c8) are not comparable with these.

**Scored on the real season** (`season_result.py`, 512 auctions a year, never used in training). The 12 and the backups are the ones
picked before the season; each player then brings his real balls and Impact of that IPL. A player who was signed and did not play
brings nothing. For a player nobody signed there are two readings: he brings nothing and his place goes to the backups or a weak
player, or he brings his expected balls at his Impact per ball in other T20 that year, less what players of both gain there. The first
is harsh, the second generous. Gain in D of the learned bidder (mean of its two runs), with 95% ranges from drawing the
matches of the season again 200 times:

| Unsigned players | Against | 2025 | 2026 | Mean of both |
|---|---|---|---|---|
| bring nothing | ordinary bidder | 6 (-113 to 103) | 50 (-23 to 173) | 28 (-49 to 106) |
| bring nothing | Impact rule | 3 (-148 to 132) | 48 (-41 to 152) | 26 (-57 to 109) |
| play as elsewhere | ordinary bidder | 83 (-20 to 175) | 67 (-8 to 188) | 75 (10 to 153) |
| play as elsewhere | Impact rule | 60 (-81 to 179) | 62 (-27 to 162) | 61 (-25 to 139) |

Before the season the same gains were 171 and 77 (2025), 86 and 27 (2026). The Impact rule and the real squads are
level with the ordinary bidder (within 24 of it in every case, ranges of 50 or more either way). In 2025 only 8.4 of the agent's
12 played in the IPL, against 11.2 for the Impact rule, because 46% of its buys had gone unsold.

**Read these gains with care.**

- The tables of training and penalties are scored with Impact before the auction, the same number the agent buys on. It says little about a single season: among
  kept and bought players with 60 balls or more, its rank agreement with that season's Impact is only 0.07 to 0.28.
- In the 2025 test (penalty factor 6, first run) 46% of the agent's buys are players nobody bought in the real auction (28% in 2026, 72% in 2027), and those who were sold
  cost it 2.1 crore on average against 4.8 in reality. Real teams may know something that Impact does not, and the valuations are
  too low for some players.
- CAPE does not adjust for the strength of a league, so players from weaker leagues may look too good.
- For 2027 the ball-by-ball file ends on 31 May 2026, and 43 of the 313 players have no record under any name.
- Rivals' curves do not move with the simulated squads yet.

## Not built yet

Right to match, the trophy model, the other learners of the plan, and ten learning teams.
