# Single-team lookahead: saving money for the roles still needed

The valuation model says what a player is worth to a team; the lookahead says
what the team should pay once it keeps money back for the roles it still has
to fill. It matters most in a mini auction, where slots are few, purses small
and a role's supply can run out. It is not part of training yet: it reads a
trained run's predictions.

For one team before lot *i* (the market is the environment; rivals do not
react), the continuation value over the players still to come is a linear
programme:

```
V(B, d, n, o, q) = max  sum_j x_j (v_j - alpha p_j) - sum_m lambda_m u_m - lambda_q s
    s.t.  u_m + sum_j r_jm x_j >= d_m     role deficits          (rho_m)
          s + sum_j x_j        >= q       minimum squad          (rho_q)
          sum_j p_j x_j        <= B       purse                  (pi)
          sum_j x_j <= n,  sum_j os_j x_j <= o,  0 <= x_j <= 1
```

`v_j` is the team's intrinsic value (`predicted_mu` with the total spread),
`p_j` the price it would pay to beat every other eligible team (simulated with
the shared lot effect), `lambda_m` the penalty for ending one player short in
role *m*. The ceiling for lot *i* is the price at which buying him and passing
leave the team equally well off; to first order
`c_i = (v_i + Delta_i) / (alpha + pi)`, where `pi` is the price of the team's
money and `Delta_i` the need relief. So a big purse with many open needs and a
thin pool bids below a smaller purse whose squad is set.

```python
from valuation_model.lookahead_replay import lookahead_for_result, calibrate
rows, table = lookahead_for_result(result, config)   # result: a holdout run
```

`table` compares, per edition, the price and buyer metrics of the lookahead
ceilings against `exp(mu_effective)` and `exp(mu)` under the same market rule.
`calibrate(frame, tag_table)` grid-searches the penalty scale and `alpha` on
one edition (use the one before the edition you report). Settings live in the
`lookahead` block of `configs/default.yaml`. The driver never reads a later
lot's outcome, effective valuation or team state (`tests/test_lookahead.py`
checks this).

## Bidding wars, the war chest and the target board

Prices for squad fillers are bimodal. In the six mini auctions 2019–2026, two
thirds of the uncapped Indians sold went at base to one bidder, but 19% went
for 5× base or more and 11% for 10× or more. Planning every future lot at its
median price therefore budgets base for exactly the players a war is fought
over. Three pieces deal with it:

- **War-price model** (`valuation_model/war_model.py`). Price = base with
  probability 1 − p, else base · exp(N(m, s²)). p is a ridge logistic and
  (m, s) a ridge regression, on features known before the lot: base, the
  edition's lowest-base Indian flag, overseas, progress, eligible
  teams, teams short of one of his roles, role scarcity, and how deep the
  second-richest interested purse goes. When the lookahead plans for a team,
  demand and purse come from its rivals only. `fit_war_model(frames,
  tag_table)` fits it on past replays; `backtest(table, year)` scores one
  edition from a fit on the earlier ones. The inputs are the same for every
  edition; nothing tells the model a mega auction from a mini one.
- **Player war model** (`valuation_model/player_war.py`). The same two
  regressions with three more groups of inputs: how often the auction's
  earlier sales went above base, the player's record (career rates, age,
  last price, roles, venue fit) and what the valuation network
  says about the lot (its top two team values, spread, and the chance and
  size of a war in its simulated auction). The chance of a war also learns
  from unsold lots. The player and network groups carry their own
  penalty, chosen by leaving out one training edition at a time. The
  network's values on the training editions must come from fits that held
  those editions out (`src/held_out.py`).
- **War chest.** With `war_model` set, a later player who fills one of the
  team's open roles is planned at the `war_quantile` (0.8) of that mixture
  and everyone else at the median, so the plan keeps money back for the
  wars it may have to win. `bench_factor` marks down players who fill no
  open role, and `role_tiers` gives a team's must-fill roles
  `must_penalty` (set it on the scale of a war price, or the plan gives the
  role up instead of saving for it) and its ignored roles nothing.
- **Target board** (`valuation_model/target_board.py`). For one team just
  before one lot: its needs, the war chest and free money, and every player
  still to come with his chance of a contested sale and of a war, the median
  and war prices, his tier (primary, backup, reserve, ignore) and his ceiling
  if he came up next. Re-run it after each lot.

```python
from valuation_model.war_model import fit_war_model
from valuation_model.target_board import target_board
model = fit_war_model(past_frames, tag_table)        # {year: replay frame}
board = target_board(frame, tag_table, "CSK", at_order=1, war_model=model,
                     tiers={"must": ["wrist_spin", "wicketkeeper"]})
```

`lookahead_for_result` fits the war model on the run's training editions when
`lookahead.war_model` is `fit` (the default). The player-quality features
(`q1`, `q2`, from `predicted_mu`) are off by default: they need predictions
from a model that did not train on the editions being fitted.
