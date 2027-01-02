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
| `trust.py` | how far to trust Impact: the same numbers corrected by what teams think and by the chance of playing | cape_impact, real_season |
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
| `real_season.py` | what players really did after an auction | cape_impact |
| `season_result.py` | squads scored on what their players really did that season | real_season |
| `real_prices.py` | bidders in the real auction, where a player costs more than he really did | |
| `standins.py` | made-up auctions, for tests | |
| `tables.py` | real auctions from the valuation model's result files | |

## Run

```
pip install -r squad_rl/requirements.txt
python -m pytest squad_rl/tests
python -m squad_rl.train --updates 120 --out outputs/first_run
python -m squad_rl.check_simulator --results <final-results/results> --steps <bid_increments.csv>
python -m squad_rl.trust --help
python -m squad_rl.season_result --help
python -m squad_rl.real_prices --help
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
   ball-by-ball file. `trust.py` then corrects them; give its output to `--impact`. Neither output belongs in the repository.
3. `python -m squad_rl.train --results ... --steps ... --impact ...` trains on varied copies of the 2022 to 2024 auctions
   and tests on 2025 to 2027. `build.build(cfg, pool, valuation)` takes any other pool and valuation.

## Switches for what is not decided

| Setting | Now | Other choices |
|---|---|---|
| `rules.fight_rule` | `bar`: a team fights only above the bar | `any`: any second bidder raises the price |
| `reward.penalty_factor` | 6 | M in multiples of the largest gap between complete squads |
| `rules.keep_complete` | on: limits written here that keep our squad on the way to a complete one (`actions.complete`) | off: only the penalty |
| `learn.hidden` | 256 | 128, half the training time |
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

## Second version: a more honest reward

The first version bought on Impact alone and ended up with players Impact overrates: among the best quarter by Impact, those who
went unsold (66) later made 0.011 runs above average per ball in other T20 against 0.065 expected, those who were sold (115)
0.041 against 0.068. Three changes:

1. `trust.py` corrects Impact with team valuations and the chance of playing, learned from earlier auctions only. Rank agreement
   with what signed players then did (missed balls filled by a weak player): 0.24 to 0.29 in 2025, 0.24 to 0.33 in 2026.
2. Training copies keep the real spread of Impact (`tables.varied`). Before, added noise made stars that real auctions do not
   have, and with the corrected, narrower Impact the agent waited for them and spent 2 to 6 crore in the 2026 and 2027 auctions.
3. The network is twice as wide, and the limits of `actions.complete` are on.

D on corrected Impact, mean of two runs, 512 simulated auctions a year (the standard errors of differences are about 1 or less), and in
the real auction at real prices (`real_prices.py`, ten seats):

| | 2025 | 2026 | 2027 | 2025, real prices | 2026 | 2027 |
|---|---|---|---|---|---|---|
| Ordinary bidder (real teams at real prices) | -17 | -10 | -12 | -9 | -10 | -14 |
| Rule of thumb on corrected Impact | 55 | 10 | 12 | 2 | 9 | 14 |
| First version | 75 | 9 | -3 | 50 | 11 | -6 |
| Second version, 128 wide | 94 | 16 | 11 | 53 | 14 | 16 |
| **Second version, 256 wide** | 101 | 17 | 14 | 52 | 17 | 12 |

Its buys that went unsold in reality: 23% in 2025 (46% before), 27% in 2026 (31%), 41% in 2027 (67%). No squad was incomplete.

On the real seasons, in D over the ordinary bidder with unsold players bringing nothing (95% range from drawing matches again):

| | 2025 | 2026 | Mean |
|---|---|---|---|
| First version | -3 (-107 to 119) | 52 (-40 to 167) | 25 (-45 to 109) |
| Second version, 128 wide | 84 (-71 to 247) | 53 (-6 to 129) | 68 (-12 to 156) |
| Second version, 256 wide | 70 (-88 to 239) | 55 (-6 to 134) | 62 (-19 to 153) |

Two warnings. The corrected Impact is also what the second version was trained on, which favours it in the first table. And the scale and the noise
were fixed after the 2025 to 2027 tests of two failed trainings had been seen, so those years are no longer untouched.

## First results, with Impact as it is, 128 wide and the penalty alone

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
