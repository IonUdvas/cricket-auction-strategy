# cricket-auction-strategy

What will each team pay for each player in an IPL auction? This repository
trains a valuation model on past auctions and ball-by-ball T20 data. For every
player and every team it gives a distribution of how high the team would bid,
and from these the chance that he is sold, the chance of a bidding war, and the
price.

The repository holds code only. The data are two Kaggle datasets, listed below.

## The model

For player *i* and team *j*, in the order in which things happen. The symbols are those of the
paper.

**1. Value.** What he is worth to the team.

```
log v_ij = m_ij + a_i + e_ij        a_i  ~ N(0, tau_i^2)      what all teams see in him together
                                    e_ij ~ N(0, sigma_ij^2)   the team's own opinion
m_ij = mu_ij + log phi_ij
```

`mu_ij` and `sigma_ij` come from the network NN_v, which sees the player (record, form, roles, age,
last salary, base price, how he suits the team's home grounds) and the team. `tau_i` comes from
NN_tau, which never sees the team. `phi_ij` comes from NN_phi, which sees eight indices of the
team's squad and of the auction at that moment (`valuation_model/scarcity.py`):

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
(`ARCHETYPE_TARGETS` in `input_creation_2/archetypes.py`). In the scarcity index a player still to
come counts `min(1, his value / the value of the player called)`.

**2. Limit.** Where the team should stop. A reinforcement learning agent practises whole auctions
with its purse, places and needs, and learns the price at which buying a player and passing on him
are worth the same (`valuation_model/bidding_agent.py`). Real teams follow this plan in part:

```
log v = log c + f_k * log(value the plan needs at price c / c)
```

`c` is the limit and `f_k` is learned from the bids, one number for mini and one for mega auctions.
A limit never passes the most the team can pay. Money left at the end counts half as much as money
spent on a player (`agent.money_weight: 0.5`), because it can still be used later but adds nothing
to the squad being built now. Values from 0.1 to 1 give nearly the same prices, with differences no
larger than chance.

**3. War or base price.** A team fights only if its limit is above a threshold that adapts to the
base price `b` and to `delta`, which runs from 0 at the first player to 1 at the last:

```
b * (1 + theta_0 * (1 crore / b)^gamma * exp(eta * (delta - 1/2)))
```

With two or more teams above it there is a war. With one or none he goes at the base price, and if
no limit reaches the base price he is unsold.

**4. Hands.** Teams speak one after the other, and keener teams tend to speak sooner (`kappa`). A
team raises a hand if its limit is above the price so far. `H` is the number of hands.

**5. Push.** In a war every team goes past its limit, further the more hands there are:

```
pi(H) = pi_0 + pi_max * (H - 1) / (pi_half + H - 1)
```

`pi_max` is one number for mini and one for mega auctions. The push acts on how much of its room
above the threshold a team uses, so a pushed limit never passes what the team can pay
(`valuation_model/war_push.py`).

**6. Price.** The second-highest pushed limit, moved to the nearest bid the auction allows
(`input_creation_2/bid_increments.py`).

A forecast plays each player's auction many times and reads the chances, the price range and each
team's distribution off these simulated auctions (`valuation_model/war_forecast.py`). The price
range is the shortest one that holds 80% of his simulated sales, where short means a small ratio
of its two ends.

### Training

Everything is learned from the auctions before the one that is forecast, by the likelihood of the
recorded bids. The bids of a war already contain the push, so it is taken out before a value is
read from them. The parts are learned in the order in which they happen (`src/auction_model.py`):

1. a first fit of the values
2. the agent learns its plan by practising auctions with those values, in which rivals fight wars
   by the same rules
3. the scarcity index, with values from networks that did not see the auction in question
4. `f_k`, from the bids as they stand
5. the final values with the push, and then the threshold

Saved models carry the numbers of steps 3 to 5 under short names: `a`, `b`, `c` are pi_0, pi_half
and pi_max, `p`, `g`, `h` are theta_0, gamma and eta, `keen` is kappa, `f` is f_k.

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
| Price error, mean \|log(forecast / real)\| | Our model | 0.441 | 0.644 | 0.627 |
|  | Price-only network | 0.599 | 0.684 | 0.746 |
|  | Base price only | 0.779 | 0.615 | 0.742 |
|  | Mocks, followed blindly |  | 0.586 | 0.842 |
| Range error (CRPS on log price) | Our model | 0.316 | 0.424 | 0.464 |
|  | Price-only network | 0.414 | 0.487 | 0.543 |
|  | Base price only | 0.779 | 0.615 | 0.742 |
|  | Mocks, followed blindly |  | 0.586 | 0.842 |
| Spearman correlation with the real prices | Our model | 0.882 | 0.702 | 0.719 |
|  | Price-only network | 0.825 | 0.577 | 0.712 |
|  | Base price only | 0.777 | 0.642 | 0.661 |
|  | Mocks, followed blindly |  | 0.696 | 0.567 |
| Money, forecast / real | Our model | 100% | 97% | 94% |
|  | Price-only network | 144% | 122% | 92% |
|  | Base price only | 28% | 32% | 24% |
|  | Mocks, followed blindly |  | 98% | 91% |

The price-only network is a standard regression from the player's own facts and
previous prices. The mocks are the published mock auctions taken as the
forecast; the press lists for 2025 are not complete enough to compare. Where
the model is right and wrong, what drives a value, which teams it finds alike,
the appendix with 2022 to 2024 and the limitations:
[docs/RESULTS.md](docs/RESULTS.md). The unrounded numbers and the versions they were made with are in
[docs/final_results.json](docs/final_results.json). All of them come from one run of
`notebooks/auction_model.ipynb` on Kaggle, on 30 December 2026.

## Running it

```
pip install -r requirements.txt
```

[notebooks/auction_model.ipynb](notebooks/auction_model.ipynb) runs everything from the raw data and
writes every result. On Kaggle, attach the two datasets below, switch the internet on, and choose
**Save Version**, **Save & Run All**. It takes about three hours, and at the end it saves the trained
models as a Kaggle Model.

[notebooks/reviewer_walkthrough.ipynb](notebooks/reviewer_walkthrough.ipynb) is the one to
read first. It explains the model from the rules of the auction on, follows one player from the original data to his price, and
compares the results with the published ones. It uses the saved models and trains nothing, unless its switch for one training is
turned on. It takes about 20 minutes.

The steps in Python:

```python
import pickle
from kaggle_session import prepare
from input_creation_2.bid_increments import load_increment_table
from src import auction_model_report as report, auction_model_run as run, table

files = prepare()                                            # 1. ball-by-ball tables from the matches
prep = table.build(files)                                    # 2. one row per player and team, 2018 to 2027
with open("run/prep.pkl", "wb") as f:                        #    (make the folder first)
    pickle.dump(prep, f)
run.run_all("run", [(2027, s) for s in range(5)])            # 3. trainings: (auction, seed)
steps = load_increment_table(files["bid_increments"])
players, teams = report.forecast_all(report.load_fits("run"), [2027], increments=steps)      # 4. forecasts
report.team_distributions(teams)                             #    a middle and a spread for every team and player
```

| Step | Time | In parallel? |
|---|---|---|
| 1. ball-by-ball tables | about 5 min, once per session | no |
| 2. table | about 2 min | no |
| home-ground table (`pipelines/build_home_fit.py`), only if no dataset has it | about 5 min | yes: every auction on its own |
| 3. trainings | 12 to 20 min each on Kaggle, about 2 hours 20 min for all 30 on four processors | yes: every auction and seed on its own, `run_all` runs one per processor |
| 4. forecasts, all six auctions | under 1 min | yes: every auction on its own |
| what drives a value (`src/auction_model_explain.py`) | about 1 min | yes: every training on its own |
| price-only network (`src/price_only.py`) | about 1.5 min per auction | yes: every auction on its own |

All results use five seeds for each of six auctions, so 30 trainings. One training alone is
`python -m src.auction_model_run run 2027 0`. A run that was stopped goes on where it was. Settings
that differ from `configs/default.yaml` go into `run/change.json`.

The tests need no data and take about two minutes: `python -m pytest tests`.

## The data

| Dataset | Holds |
|---|---|
| `udvasbasak2/ipl-auction-model-inputs` | Cricsheet matches (`cricsheet/`), and in `update_2027/` the roles, identities, debuts, bid steps, mock prices and the home-ground numbers of every auction |
| `udvasbasak2/ipl-auction-trail-data` | the bids, players and earnings of every auction |

For the reviewer notebook the same things come in three packages. It finds them by the files in them.

| Package | Holds |
|---|---|
| `ipl-auction-review-data` (dataset, public) | the Cricsheet matches, who the players are in them, mock prices, and the home-ground table |
| `ipl-auction-review-private` (dataset, private) | the tables collected from Cricbuzz (players, bids and salaries of every auction, player pages with the role tags), and the batting hands and bowling types of 6,633 people |
| `ipl-auction-models` ([Kaggle Model](https://www.kaggle.com/models/udvasbasak2/ipl-auction-models)) | the 30 trained models behind the results, their settings and `final_results.json` |

The Cricbuzz tables are not ours to pass on. The reviewer notebook uses all of them and shows a few rows of each, so everybody can
read its saved version, and only somebody with the private dataset can run it. The saved output of `auction_model.ipynb` holds whole
tables, among them every player's price, so that notebook stays private on Kaggle.

`data_sources.py` finds the files by name. Away from Kaggle, set `CRICKET_DATA_DIR` to a folder that
holds the same files, or to several separated by `:`. What is known to be odd in the data, and how
it is handled, is in [docs/DATA.md](docs/DATA.md).

**Home grounds are an input.** `configs/home_grounds.yaml` has the grounds planned at each auction.
To try others on a trained network, without training again:

```python
from input_creation_2.venue_impact import HomeVenueFeatures, feature_columns
rows = prep[1]                                       # the last auction
grounds = HomeVenueFeatures.for_frame(rows, files["venue"])
grounds.grounds(2027)                                # every ground that can be used
rows[feature_columns()] = grounds.features(rows, {"RCB": {"raipur": 1}})
```

**Adding an auction.** Put its files into the datasets, add its date, purse and kind to
`input_creation_2/seasons.py` and its year to `data_sources.py`, then run
`python -m pipelines.match_players` and `python -m pipelines.scrape_debuts` for the new players.

## Layout

```
data_sources.py, kaggle_session.py    where the data is; from a fresh session to every input file
configs/                              the settings and the home grounds
notebooks/auction_model.ipynb         the results: all 30 trainings and every number
notebooks/reviewer_walkthrough.ipynb  the forecast step by step, from the original data and the saved models
pipelines/                            build the ball-by-ball tables, the bid steps and the home-ground table; helpers for new players
cape/                                 Impact of every ball, for the home-ground table
input_creation_2/                     from the files to the rows
  seasons.py, auction_order.py          dates and purses; who was called when
  auction_replay_engine.py              what each team's bids say, and the state it was in
  player_inputs.py, player_features/    what is known of a player on the day of the auction
  venue_impact.py                       how he suits the home grounds of a team
  verification.py                       stops the build when the table is wrong
valuation_model/                      the parts of the model
  models.py, losses.py, training.py     the value network and the likelihood of the bids
  scarcity.py, needs.py, squads.py      the eight indices, at any squad
  bidding_agent.py                      the agent that sets the limits
  war_push.py                           threshold, hands and push
  war_forecast.py, mock_prices.py       simulated auctions; mock prices
src/                                  putting them together
  table.py                              the table of all auctions
  auction_model.py                      the five steps of the training, for one held-out auction
  auction_model_run.py                  many trainings side by side
  auction_model_report.py               forecasts and measures
  auction_model_explain.py              what drives a value
  price_only.py                         the comparison: a standard regression from a player to his price
tests/
```
