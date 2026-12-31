# What to know about the data

## What goes in

Raw: collected and not changed. By hand: somebody read a source and typed or checked it. Built: made by the code.

| Input | Kind | Source |
|---|---|---|
| `cricsheet/*_json.zip`, `people.csv` | raw | [Cricsheet](https://cricsheet.org), Open Data Commons Attribution License |
| `completed_players`, `auction_trail`, `earnings` | raw | the auction pages of Cricbuzz, 2018 to 2027 |
| `cricbuzz_debuts_2027.csv` | raw | the player pages of Cricbuzz (`pipelines/scrape_debuts.py`); the first T20 internationals of 50 players from Cricsheet and match reports |
| `player_archetypes_2027.csv` | raw and by hand | date of birth, batting hand, bowling style and role from Cricbuzz, for the 48 new players of 2027 from the printed auction list; role tags by hand. The tags that depend on performance are not read: `asof_tags.py` works them out for every auction |
| `cricinfo_resolution_2027.csv`, `identity_overrides_2027.csv` | by hand | 33 players linked to their Cricsheet record and 3 wrong matches blocked, each with its reason |
| `player_names_2027.csv` | taken from a private feed | everyday names of 839 people: the players of the auctions and the namesakes they could be mistaken for |
| `player_styles_2027.csv` | taken from a private feed | batting hand and kind of bowling of 6,633 people. Only `pipelines/build_home_fit.py` reads it |
| `mock_prices_2027.csv` | by hand | press reports, each with its link. Only the extension reads it |
| `configs/home_grounds.yaml`, `configs/ground_names.yaml`, `input_creation_2/seasons.py` | by hand | announced home grounds, spellings of grounds, dates and purses |
| ball-by-ball tables, `bid_increments_2027.csv`, `venue_impact_cricsheet/` | built | `pipelines/build_bbb.py`, `build_bid_steps.py`, `build_home_fit.py` |

The three Cricbuzz sources are not public and are not passed on, and neither is `player_styles_2027.csv`. How the
packages for reviewers are split is in the [README](../README.md#the-data).

## Corrections

* **Order of the players.** The rosters carry the time each record was last changed. Records that
  were edited later (four stars of 2025 were stamped the next morning) are put back at the latest
  place where every recorded bid can be paid for. 72 players on the list of 2025 were never put up
  for bidding and are left out (`auction_order.py`).
* **Purses.** Kept players cost money and places before the first bid. Their prices were not bid, so
  they give no rows. For auctions with a published purse per team that purse is used (`seasons.py`).
* **Most a team can pay.** Its purse, less the lowest base price for every place below 18 players.
* **Teams that could not bid** (no place, no overseas place, not enough money) say nothing about
  their value and are left out of the training.
* **Silent teams.** Two teams bid at a time, and a third joins when one of them stops, at a median of
  3.4 times the base price. So a team that stayed silent on a player sold above his base price only
  shows that it did not go past his price (`silent_teams.py`).
* **Nationality.** Jhathavedh Subramanyan is listed by his country of birth, Hong Kong, and is Indian.
* **Capped players.** The flag is empty for 2018 to 2021, so it is worked out from debut dates.

## What a forecast knows that a team did not

The forecast of an auction uses no bid, price or buyer of that auction in its training, and a test
replaces them all to check it (`tests/test_model.py`). Five things are still read from after the day:

* The state before each player (purses, squads, who is still to come) is the real one, so the
  auctions are forecast player by player, given what had happened until then.
* The bid steps of an auction are measured on its own bids. They are a rule of the auction that every
  team knows on the day; no source prints them for all years.
* What a player is (batting hand, bowling style, keeper, the role in his profile) comes from
  one table made today. What he does (opener, finisher, death bowler) is worked out from the
  matches before each auction.
* Which person in the ball-by-ball data a player is may be settled by the squad he then played for.
  This decides whose record is read, and the record still stops on the day of the auction.
* The form of the model was chosen with the auctions of 2022 to 2027 known.
