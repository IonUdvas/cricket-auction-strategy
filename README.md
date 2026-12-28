# cricket-auction-strategy

A valuation model for IPL auction bidding, trained on ball-by-ball T20 data
replayed against historical auction trails.

**This repository contains no data.** Not ignored — absent. Every byte lives in
a Kaggle Dataset, and no code path resolves a data file against the repo, so a
file dropped into the working tree is never read even if it is never committed.
`data_sources.py` is the only module that knows where anything is.

---

## The data

| Dataset | Required | Holds |
|---|---|---|
| `udvasbasak2/ipl-auction-model-inputs` | yes | Cricsheet zips, shot-quality feeds, curated CSVs |
| `udvasbasak2/ipl-auction-trail-data` | yes | Auction trail, completed players, earnings |
| `rhitankar21/t20-data-for-auction-project` | no | IPL 2026 Hawkeye ball tracking |
| venue-impact feed notebook (output) | no | Player × venue Impact per auction, for `data.venue_impact` |

### `ipl-auction-model-inputs` layout

```
cricsheet/      20 × *_json.zip          the Cricsheet men's T20 match feed
                people.csv               the Cricsheet register
shotquality/    t20_bbb.parquet
                t20_bbb-updated.parquet
                t20_combined.parquet
identity/       cricinfo_resolution.csv  hand-verified identity decisions
auction/        player_archetypes.csv    24 curated tags per player
                bid_increments.csv       bid step per season and price band
```

`bid_increments.csv` is derived from the auction trail by the Kaggle notebook
`derive_bid_increments.ipynb` (kept outside this repo). Without it the replay
engine keeps the old outbid bound and says so.

The directory names are load-bearing: `data_sources` recognises the mount by
looking for `shotquality/`, and `cricsheet_sources()` globs `cricsheet/*.zip`.

### Venue-impact feed (optional)

`data.venue_impact.enabled: true` adds six player-block columns that answer one
question: should this team target this player, given the grounds it plays at?
For batting and for bowling, `venue_*_impact_home` is how good he is at grounds
like the bidding team's home grounds, `venue_*_fit_home` is how much better or
worse that is than how he does in general, and `venue_*_is_missing` marks players
the feed does not have.

The numbers come from the Kaggle notebook `venue-impact-feed.ipynb` (kept outside
this repo), which writes `/kaggle/working/venue_impact/`. Attach that notebook to
the training notebook with **Add Input → Notebooks**;
`data_sources.venue_impact_dir()` finds it by the folder name `venue_impact/`. Its
cutoffs must equal `AUCTION_DATES` in `src/training.py`: a later cutoff raises,
an earlier one warns.

**Home grounds are an input.** `configs/home_grounds.yaml` holds the grounds
planned at each auction. To change them, name the teams:

```yaml
data:
  venue_impact:
    enabled: true
    home_grounds_changes:
      RCB: {2027: {chinnaswamy: 5, raipur: 2}}    # one season
      DC: {arun jaitley: 1}                       # every season
```

To try other grounds on a trained network, without retraining or rebuilding:

```python
from input_creation_2.venue_impact import HomeVenueFeatures, feature_columns
hv = HomeVenueFeatures.for_frame(val_df, feed_dir)
hv.grounds(2026)                               # every ground that can be used
val_df[feature_columns()] = hv.features(val_df, {"RCB": {"raipur": 1}})
```

A ground the feed does not have raises; it is never ignored.

CAPE names are mapped to Cricsheet `person_id`s by matching per-match lines
(runs, balls faced, balls bowled, runs conceded, wickets) between the feed's
`cape_match_lines.parquet` and `deliveries.parquet`, with an exact-name
fallback. The build prints how many players each route resolved, and names any
player whose record is split over two CAPE spellings.

### What the network is told about a player

| Config key | Values | |
|---|---|---|
| `data.career_stats` | `raw`, `shrunk` | `raw`: 121 totals and rates. An undefined rate is written as 0, so a batter who never bowled has the best economy there is. `shrunk`: one column per fact, each rate pulled to the league average by 120 balls, plus last-20-match form and the IPL record (`player_features/career_block.py`) |
| `data.career_groups` | `null`, or some of `career`, `recent`, `ipl` | Which parts of the shrunk block to use |
| `data.archetype_tags` | `static`, `as_of` | `static`: opener, finisher, death bowler and so on from `player_archetypes.csv`, one table made from everything known today. `as_of`: recomputed from the balls before each auction (`asof_tags.py`) |
| `training.team_shrink` | 0 or more | How hard a team's name is held back. 0 is the old free embedding, which starts at random (`valuation_model/team_shrink.py`) |
| `training.column_lasso` | 0 or more | Lets the network drop a column. Without it, a column with nothing to say keeps the random weights it started with (`valuation_model/column_lasso.py`) |

Up to December 2026 the network was trained with `raw`, `static` and
`team_shrink: 0`. The defaults are now `shrunk`, `as_of` and 10.

Players are matched to their ball-by-ball record by `player_features/identity.py`.
It needs `player_crosswalk.parquet` in the ball-by-ball folder (written by
`pipelines.build_shot_attributes`): without it, a player Cricsheet files under
initials can be given a namesake's record, and the build warns.

### Built, not stored

Two artifacts are derived and rebuilt each session into `/kaggle/working/bbb`:

| Artifact | Built by | Cost |
|---|---|---|
| `deliveries/matches/people/wickets/fielding.parquet` | `pipelines/build_bbb.py` | ~3–6 min |
| `ball_attributes.parquet` | `pipelines/build_shot_attributes.py` | ~2–4 min |

They are not stored because a stored copy is a second thing to keep in sync
with the zips it came from, and the failure mode when it drifts is silent — a
delivery table quietly short by a season, giving wrong career totals for
exactly the players who played most recently.

`data_sources` searches `/kaggle/working` **before** `/kaggle/input`, so if you
do choose to cache `bbb` as its own dataset, a fresh in-session build still
wins over the stored copy. Keep it in a separate dataset from the sources.

---

## Running on Kaggle

Attach the two required datasets, then:

```python
!git clone -q https://github.com/IonUdvas/cricket-auction-strategy.git
%cd cricket-auction-strategy

from kaggle_session import prepare
paths = prepare()          # describes the mounts, builds bbb + shot quality
```

`prepare()` is idempotent — re-running the cell skips any stage whose output
already exists.

```python
import pandas as pd
from src.training import run_training_pipeline_with_holdout

out = run_training_pipeline_with_holdout(
    train_years=[2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025],
    val_years=[2026],
    player_role_df=pd.read_csv(paths["archetypes"]),
)
```

No paths are passed. Every default resolves through `data_sources`.

When something is missing, the error names the dataset to attach rather than
the path it wanted. `python -m data_sources` prints the whole picture.

### Running off Kaggle

Set `CRICKET_DATA_DIR` to a directory holding the same layout. It accepts
several paths separated by `:`. This is the only way to read data that is not
on Kaggle, and it has to be set deliberately:

```bash
CRICKET_DATA_DIR=/local/kaggle-mirror python -m pipelines.build_bbb
```

---

## Layout

```
data_sources.py       the only module that resolves a data path
kaggle_session.py     one-call session bootstrap
configs/default.yaml  hyperparameters (code, not data — it stays in the repo)
pipelines/            code that BUILDS data. Holds no data.
  build_bbb.py                  Cricsheet json -> the five parquet tables
  build_shot_attributes.py      shot-quality feeds -> ball_attributes.parquet
  identity/                     tools for curating cricinfo_resolution.csv
input_creation_2/     replay engine, player features, identity resolution
valuation_model/      the model, losses, scaling, training loop, lookahead,
                      war-price model, target board
src/                  training entry points, checks, multi-seed experiments
tests/                pytest suite + standalone audit scripts
```

`pipelines/` was called `data/`. It was renamed because a directory called
`data` is where data ends up, whatever the intent.

---

## The valuation model: shared and team noise

For lot *i* (one player in one auction) and eligible team *j*:

```
log v_ij = m_ij + a_i + e_ij      a_i  ~ N(0, tau_i^2)     shared by the lot
                                  e_ij ~ N(0, sigma_ij^2)  the team's own
m_ij = mu_ij + log phi_ij
```

`tau_i` is player-level uncertainty (the whole market misjudging a player),
`sigma_ij` team-level disagreement once that level is known. Each team's
marginal value is LogNormal(m, tau^2 + sigma^2); two teams on one lot are
correlated with rho = tau^2 / (tau^2 + sigma^2).

Switched on by `model.shared_effect: true` (off by default). Then:

* `ValuationModel` grows a `tau` head on the player block, role tags and
  auction state only (never the bidding team), bounded in `[0, tau_max]` and
  averaged over each lot's rows; outputs gain `tau` and `sigma_total`.
* The loss is `SharedEffectIntervalLoss`: the lot likelihood with `a_i`
  integrated out numerically (Gauss-Legendre on each lot's posterior bracket;
  see its docstring for why plain and mode-centred Gauss-Hermite are not
  enough). With `tau = 0` it equals `IntervalCensoredLoss` exactly, value and
  gradient, so `shared_effect: false` is a nested ablation.
* Batches hold whole lots (`valuation_model/batching.py`, `LotBatchSampler`;
  `training.lot_batching: auto`).
* `evaluate_predictions` adds `predicted_tau`, `predicted_sigma_total` and
  `predicted_rho`; the mean and the 3-sigma band use the total spread.
  `predicted_sigma` stays the team-level spread.
* `valuation_model/simulation.py` simulates the auction price with one shared
  draw per lot; `src.experiments.noise_decomposition` and `lot_nll` report the
  split and the joint held-out likelihood.

---

## Alternate method: a value network and an RL bidding agent

The default model learns one number per team, how far it would go for a player.
The alternate method splits it in two:

* a **value network**, which no longer sees the team's purse: what the player
  is worth to the team in this situation;
* a **bidding agent** (`valuation_model/bidding_agent.py`), which learns by
  reinforcement to collect the most value plus money left, less a penalty per
  role left empty. The penalty is what a sold player costs on average (about
  2.8% of the purse): the base price of whoever fills the place, plus what is
  lost by not having the usual player. A role's places are what most teams
  ended earlier auctions with. The agent's limit is the price at which buying
  and passing are worth the same. It practises in simulated auctions where what
  a player is worth follows the squad held at that moment: the network's needs
  adjustment is recomputed at every lot, for the team and its rivals
  (`valuation_model/needs.py`).

The bidding-war model and the mocks move the price after the auction is
simulated. `valuation_model/market_update.py` then finds the one factor for all
teams' values of a player at which the simulated auction gives that final price,
and reports values and limits before and after. It changes no price and needs no
retraining: `python -m valuation_model.market_update for_frontend`.

`src/rl_double_training.train_rl_double` trains them in turns: fit the values
to the recorded bids, learn the best policy for those values, read the value
behind each bid off that policy, refit the values. `follow` is how closely real
teams keep to the policy, with one share for mega and one for mini auctions
(`fit_follow`, from the held-out bid losses of `follow_losses`).

To forecast, values become limits, the lot goes for the second-highest limit
(`valuation_model/ceilings.py`), and the same war model as the default
(`valuation_model/player_war.py`) turns that into a price:

```python
from src.alternate_model import price_auction
prices = price_auction(prep, 2026)          # prep from prepare_holdout_data
```

`price_auction(..., mocks="mock_prices.csv", weight=0.73)` also moves each price
part of the way to his price in mock auctions (`valuation_model/mock_prices.py`).
It is optional: a player without a mock price keeps his price exactly.

The weight is learned from earlier auctions (`fit_weight`); 0.73 is what 2023
to 2026 give. Each forecast averages three training runs.

Settings are the `rl_double` block of the config. Nothing uses this method
unless it is called. Results: `docs/RESULTS.md`.

---

## Single-team lookahead: saving money for the roles still needed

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

### Bidding wars, the war chest and the target board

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

---

## Notes on the data itself

- The Cricsheet zips here are a **newer snapshot** than the unzipped copy in
  `rhitankar21/t20-data-for-auction-project`: +183 T20 internationals, +115
  T20 Blast, +33 MLC, +16 LPL. Build from these, not from there.
- `mlt_male_json.zip` (Major League Tournament, 134 matches) is absent from
  that dataset entirely — but all 134 are dropped by `match_passes_filter`
  anyway, so it contributes zero deliveries. It is uploaded for completeness.
- A full build over all 20 zips needs several GB of RAM. Kaggle is fine; a
  small container is not.
