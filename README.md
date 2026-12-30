# cricket-auction-strategy

What will each team pay for each player in an IPL auction? This repository
trains a valuation model on past auctions and ball-by-ball T20 data. For every
player and every team it gives a distribution of how high the team would bid,
and from these the chance that he is sold, the chance of a bidding war, and the
price.

**This repository contains no data.** Every byte lives in a Kaggle Dataset, and
no code path resolves a data file against the repo, so a file dropped into the
working tree is never read even if it is never committed. `data_sources.py` is
the only module that knows where anything is.

---

## The model

For player *i* and team *j*, in the order in which things happen:

**1. Value.** What he is worth to the team.

```
log v_ij = m_ij + a_i + e_ij        a_i  ~ N(0, tau_i^2)      what all teams see in him together
                                    e_ij ~ N(0, sigma_ij^2)   the team's own opinion
m_ij = mu_ij + log phi_ij
```

`mu_ij` and `sigma_ij` come from a neural network that sees the player (record,
form, roles, age, last salary, base price, how he fits the team's home grounds)
and the team. `tau_i` comes from a small network that never sees the team.

`phi` is a second network. It sees eight indices of the team's squad and the
auction at that moment (`valuation_model/scarcity.py`):

| Index | |
|---|---|
| own need | players of his role the team is short of |
| cover | players it already holds in his role |
| other needs | places it is short of in all roles together |
| room | places left in the squad |
| overseas | share of the 8 overseas places used, 0 for an Indian player |
| demand | teams that still need his role |
| scarcity | teams that need his role / players as good as him still to come |
| stage | players still to come |

A role is short when the team holds fewer players of it than a fixed target squad
(`ARCHETYPE_TARGETS` in `input_creation_2/archetypes.py`).

In the scarcity index a player still to come counts `min(1, his value / the value
of the player called)`. The value is the network's own, before needs, and for an
auction it trains on it comes from a network that did not see that auction. The
indices are switched on with `data.scarcity_index: true`, as the notebook does.

**2. Limit.** Where the team should stop. A reinforcement learning agent
practises whole auctions with its purse, places and needs, and learns the price
at which buying a player and passing on him are worth the same
(`valuation_model/bidding_agent.py`). Real teams follow this plan in part:

```
log v = log limit + f * log(value the plan needs at that price / that price)
```

`f` is learned from the bids, one number for mini and one for mega auctions. A
limit never passes the most the team can pay. For the agent, money left at the
end counts half as much as money spent on a player (`rl_double.money_weight:
0.5`, as the notebook sets it), because it can still be used later but adds
nothing to the squad being built now. Values from 0.1 to 1 give nearly the same
prices, with differences no larger than chance.

**3. War or base price.** A team fights only if its limit is above an adaptive
threshold:

```
base * (1 + p * (1 crore / base)^g * exp(h * (done - 1/2)))
```

`done` runs from 0 at the first player to 1 at the last, so the threshold
adapts to the base price and to the stage of the auction. `p`, `g` and `h` are
learned again before every auction. With two or more teams above it there is a
war; with one or none he goes at the base price; if no limit reaches the base
price he is unsold.

**4. Hands.** Teams speak one after the other, and keener teams tend to speak
sooner. A team raises a hand if its limit is above the price so far.

**5. Push.** In a war every team goes past its limit by `a + c x / (b + x)`,
where `x` is the number of hands minus one. `c` is one number for mini and one
for mega auctions. The push acts on how much of its room above the threshold a
team uses, so a pushed limit never passes what the team can pay
(`valuation_model/war_push.py`).

**6. Price.** The second-highest pushed limit, moved to the nearest bid the
auction allows (`input_creation_2/bid_increments.py`).

A forecast plays each player's auction many times and reads the chances, the
price range and each team's distribution off these simulated auctions
(`valuation_model/war_forecast.py`).

### Training

Everything is learned from the auctions before the one that is forecast, by the
likelihood of the recorded bids. The real bids of a war already contain the
push, so it is taken out before a value is read from them. The parts are learned
in the order in which they happen (`src/auction_model.py`):

1. a first fit of the values
2. the agent learns its plan by practising auctions with those values, in which
   rivals fight wars by the same rules
3. the scarcity index, with the values of step 1
4. `f`, from the bids as they stand
5. the final values with `a`, `b` and `c`, and then the threshold

### Extension: mock-auction prices

Before an auction, former players and broadcasters hold mock auctions with the
real player list. A mock price is used by Bayes' rule on the simulated auctions
of that player: one that ends at price `p` counts

```
exp(-(log mock - log p)^2 / (2 s^2))
```

times, where `s` is how far mock prices missed the real ones in earlier
auctions. It is optional: a player without a mock price keeps his forecast.

### Results

Each auction is forecast by models trained on all the auctions before it, five
training runs together. Nothing is held back from the training.

| | | 2025 | 2026 | 2027 |
|---|---|---|---|---|
| Price error, mean \|log(forecast / real)\| | Our model | 0.442 | 0.640 | 0.634 |
|  | Price-only network | 0.599 | 0.684 | 0.747 |
|  | Base price only | 0.779 | 0.615 | 0.742 |
|  | Mocks, followed blindly |  | 0.586 | 0.842 |
| Range error (CRPS on log price) | Our model | 0.319 | 0.422 | 0.463 |
|  | Price-only network | 0.414 | 0.487 | 0.543 |
|  | Base price only | 0.779 | 0.615 | 0.742 |
|  | Mocks, followed blindly |  | 0.586 | 0.842 |
| Spearman correlation with the real prices | Our model | 0.881 | 0.701 | 0.714 |
|  | Price-only network | 0.825 | 0.577 | 0.712 |
|  | Base price only | 0.777 | 0.642 | 0.661 |
|  | Mocks, followed blindly |  | 0.696 | 0.567 |
| Money, forecast / real | Our model | 101% | 99% | 96% |
|  | Price-only network | 144% | 122% | 92% |
|  | Base price only | 28% | 32% | 24% |
|  | Mocks, followed blindly |  | 98% | 91% |

The price-only network is a standard regression from the player's own facts and
previous prices. The mocks are the published mock auctions taken as the
forecast; the press lists for 2025 are not complete enough to compare. Where
the model is right and wrong, what drives a value, which teams it finds alike,
the appendix with 2022 to 2024 and the limitations:
[docs/RESULTS.md](docs/RESULTS.md).

---

## Reproducing the results

[notebooks/auction_model.ipynb](notebooks/auction_model.ipynb) runs everything
from the raw data: it builds the table, trains the model for each auction and
writes every result. On Kaggle, attach the two required datasets below, switch
the internet on, and choose **Save Version → Save & Run All**.

With the table already built (`src.training.prepare_holdout_data`), one fit is

```
python -m src.auction_model_run <folder> <auction> <seed> <steps>
```

and `src/auction_model_report.py` turns the fits into forecasts:

```python
from input_creation_2.bid_increments import load_increment_table
from src import auction_model_report as report
fits = report.load_fits(folder)
steps = load_increment_table("bid_increments_2027.csv")                    # the steps between bids, every season
players, teams = report.forecast_all(fits, [2026], increments=steps)       # one row per player; one per player and team
report.team_distributions(teams)                                           # a middle and a spread for every team and player
```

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
update_2027/    edition_2027.py          order, purses and date of the 2027 auction,
                                         with its roles, identities, mock prices
                                         and the venue feed for every auction
```

`bid_increments.csv` is derived from the auction trail by the Kaggle notebook
`derive_bid_increments.ipynb` (kept outside this repo). Without it the replay
engine keeps the old outbid bound and says so, and a forecast needs it to put
its prices on real bids. The `update_2027` folder has the table with 2027 added.

The directory names are load-bearing: `data_sources` recognises the mount by
looking for `shotquality/`, and `cricsheet_sources()` globs `cricsheet/*.zip`.

### Venue-impact feed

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

The model uses `shrunk`, `as_of`, a `team_shrink` of 10 and no column lasso.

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

## Using the data code directly

```python
from kaggle_session import prepare
paths = prepare()          # describes the mounts, builds bbb + shot quality
```

`prepare()` can be run again: it skips any stage whose output already exists.
No paths are passed; every default resolves through `data_sources`. When
something is missing, the error names the dataset to attach rather than the
path it wanted. `python -m data_sources` prints the whole picture.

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
configs/default.yaml  hyperparameters (code, not data, so it stays in the repo)
notebooks/            the notebook that reproduces the results
pipelines/            code that BUILDS data. Holds no data.
  build_bbb.py                  Cricsheet json -> the five parquet tables
  build_shot_attributes.py      shot-quality feeds -> ball_attributes.parquet
  identity/                     tools for curating cricinfo_resolution.csv
input_creation_2/     replay engine, player features, identity resolution
src/                  training entry points
  auction_model.py              trains the model for one held-out auction
  auction_model_run.py          one fit per auction and seed, side by side
  auction_model_report.py       forecasts, measures, confusion matrix, simulated against real auctions
  auction_model_explain.py      what drives a value, which teams are alike, one player step by step
  price_only.py                 the comparison: a standard regression from a player to his price
valuation_model/      the parts of the model
  models.py                     the value network
  scarcity.py                   the scarcity index and the short list of needs inputs
  bidding_agent.py              the RL agent that sets the limits
  war_push.py                   threshold, hands and push, and the training loss
  war_forecast.py               simulated auctions, mock prices, distributions
explainability/       what the value network has learned
tests/                pytest suite + standalone audit scripts
```

A planning tool for a single team, which says what to pay once money is kept
back for the roles still open, is described in
[docs/LOOKAHEAD.md](docs/LOOKAHEAD.md).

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
