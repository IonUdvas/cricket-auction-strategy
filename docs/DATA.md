# What to know about the data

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
replaces them all to check it (`tests/test_model.py`). Four things are still read from after the day:

* The state before each player (purses, squads, who is still to come) is the real one, so the
  auctions are forecast player by player, given what had happened until then.
* What a player is (batting hand, bowling style, keeper, the role in his profile) comes from
  one table made today. What he does (opener, finisher, death bowler) is worked out from the
  matches before each auction.
* Which person in the ball-by-ball data a player is may be settled by the squad he then played for.
  This decides whose record is read, and the record still stops on the day of the auction.
* The form of the model was chosen with the auctions of 2022 to 2027 known.
