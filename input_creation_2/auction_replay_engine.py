"""
Replays one auction and writes a row for every player and team.

A row holds what was known just before the player was called (the team's purse, places and
players, and who was still to come) and what the team's bids then said about its value. After the
rows of a player are written, the result is applied: the buyer pays, and its squad grows.

What the bids say is an interval [lower, upper) in lakh:

    right     the buyer, or a team that stopped because its money ran out, or whose bid was
              matched: at least its price or last bid, at most the most it could pay
    interval  outbid: at least its last bid, below the next amount plus one bid step, which it
              declined to bid
    left      silent: below the base price (silent_teams.py raises this for a player who was
              sold for more)
    unknown   it could not bid: no place, no overseas place, or not enough money. What kept it
              out is known before the player is called, so leaving the row out does not bias
              the training. `could_bid` is False on these rows.

The most a team can pay, with b_min the lowest base price of the auction:

    B_max = remaining_purse - b_min * max(0, min_squad_size - players_bought - 1)
"""

import numpy as np
import pandas as pd

from input_creation_2.archetypes import (
    ARCHETYPES, apply_purchase, archetype_demand, auction_archetype_features, build_archetype_tags,
    empty_team_archetype_counts, focus_features, pool_archetype_counts, scarcity, tags_for,
    team_archetype_features)
from input_creation_2.auction_order import resolve_auction_order
from input_creation_2.money import parse_money
from input_creation_2.seasons import CALLED_IN_TIME_ORDER, OFFICIAL_PURSES

SOLD, UNSOLD, RTM = "SOLD", "UNSOLD", "RTM"
# Players a team had before the auction. They cost money and places like a sale, but their price
# was not bid, so they give no rows.
BEFORE_THE_AUCTION = ("RETAINED", "TRADED", "DRAFTED")

TEAM_ALIASES = {"DD": "DC", "KXIP": "PBKS"}

# Indian players the source lists by country of birth. 12636: Jhathavedh Subramanyan, born in Hong
# Kong. As an overseas player he would be Hyderabad's ninth of 2024, one more than the rules allow.
NOT_OVERSEAS = (12636,)

KIND_COUNTS = {"BATTER": "batters_bought", "BOWLER": "bowlers_bought",
               "ALL-ROUNDER": "allrounders_bought", "WICKETKEEPER": "wicketkeepers_bought"}

# Facts about the player and the team that go with every row and are not state of the auction.
PLAYER_COLUMNS = ("playerId", "playerName", "team", "role", "country", "countryId", "cappedStatus",
                  "isPlayerOverseas", "basePrice", "auctionPrice", "auctionStatus", "playsForTeam")


def _flag_is_missing(value):
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().lower() in ("", "nan", "none", "--")
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _flag_is_true(value):
    """A yes/no flag from the roster file. Blank and unknown are False."""
    if _flag_is_missing(value):
        return False
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes", "y")
    return bool(value)


def _normalize_role(role):
    """One of the four roles of KIND_COUNTS, from any spelling in the files."""
    text = str(role).upper().strip()
    if text in KIND_COUNTS:
        return text
    text = text.replace("-", "").replace(" ", "")
    for part, name in (("ALLROUNDER", "ALL-ROUNDER"), ("WK", "WICKETKEEPER"), ("WICKETKEEPER", "WICKETKEEPER"),
                       ("BOWL", "BOWLER"), ("BAT", "BATTER")):
        if part in text:
            return name
    raise ValueError(f"unknown player role {role!r}")


class AuctionReplayEngine:
    """
    season            : the IPL season the auction is for (seasons.py).
    auction_max_purse : lakh each team may spend on its whole squad.
    archetype_df      : the table of player roles as of this auction (archetypes.py).
    bid_increment     : amount in lakh -> the step to the next bid (bid_increments.increment_fn).
    """

    def __init__(self, bid_df, player_df, season, auction_max_purse, archetype_df, bid_increment,
                 squad_size=25, overseas_limit=8, min_squad_size=18):
        self.season = int(season)
        self.auction_max_purse = auction_max_purse
        self.archetype_tags = build_archetype_tags(archetype_df)
        self.bid_increment = bid_increment
        self.squad_size, self.overseas_limit, self.min_squad_size = squad_size, overseas_limit, min_squad_size
        self.unreadable_prices = []
        # Special cases in the bid data that needed a rule. quality_report() counts them.
        self.special_cases = {k: [] for k in (
            "buyer_absent_from_ladder", "unresolvable_buyer", "next_bid_backfilled", "matched_at_top",
            "dropped_bad_interval", "sale_price_below_base", "sale_price_missing", "ineligible_never_bidder",
            "overseas_flag_blank", "outbid_at_purse_limit", "winner_over_max_bid", "winner_upper_fallback")}
        self._read(bid_df.copy(), player_df.copy())

    # ---- reading the files --------------------------------------------

    def _read(self, bids, players):
        players["playsForTeam"] = players["playsForTeam"].replace(TEAM_ALIASES)
        bids["Team"] = bids["Team"].replace(TEAM_ALIASES)
        wrong = players["playerId"].isin(NOT_OVERSEAS)
        if wrong.any():
            players["isPlayerOverseas"] = players["isPlayerOverseas"].mask(wrong, False)
        money = lambda v: parse_money(v, require_unit=False, unparseable=self.unreadable_prices)
        for c in ("basePrice", "auctionPrice"):
            players[c] = players[c].apply(money)
        bids["BidAmount"] = bids["BidAmount"].apply(money)
        players["auctionStatus"] = players["auctionStatus"].astype(str).str.strip().str.upper()
        players = players[players["auctionStatus"].isin((SOLD, UNSOLD, RTM, *BEFORE_THE_AUCTION))].reset_index(drop=True)

        # The recorded order of the bids where the file has one. The sale price is not always the
        # highest amount in the file (matched bids, a last bid nobody logged), so the order cannot
        # be worked out from the amounts alone.
        self.bid_order_source = "recorded" if "BidNumber" in bids and bids["BidNumber"].notna().all() else "reconstructed"
        by = "BidNumber" if self.bid_order_source == "recorded" else "BidAmount"
        bids = bids[bids["playerId"].isin(players["playerId"])].sort_values(["playerId", by], kind="mergesort").reset_index(drop=True)
        self.non_monotone_ladders = [p for p, g in bids.groupby("playerId") if not g["BidAmount"].is_monotonic_increasing]

        self.player_df, self.order_decision = resolve_auction_order(
            players, self.auction_max_purse, bid_df=bids, as_recorded=self.season in CALLED_IN_TIME_ORDER)
        self.player_df["role"] = self.player_df["role"].apply(_normalize_role)
        self.teams = sorted(set(bids["Team"].dropna()) | set(self.player_df["playsForTeam"].dropna()))
        self.bids_on = {p: g.reset_index(drop=True) for p, g in bids.groupby("playerId")}
        self.no_bids = bids.iloc[:0]

    # ---- the state of the teams ---------------------------------------

    def _start(self):
        """Every team before the first player: its purse and squad after the players it kept."""
        self.team_state = {team: {
            "remaining_purse": self.auction_max_purse, "players_bought": 0, "remaining_slots": self.squad_size,
            "overseas_bought": 0, **{c: 0 for c in KIND_COUNTS.values()}, **empty_team_archetype_counts(),
        } for team in self.teams}
        kept = self.player_df["auctionStatus"].isin(BEFORE_THE_AUCTION)
        for _, player in self.player_df[kept].iterrows():
            self._buy(player)
        self.player_df = self.player_df[~kept].reset_index(drop=True)
        for team, lakh in OFFICIAL_PURSES.get(self.season, {}).items():
            self.team_state[team]["remaining_purse"] = lakh
        base = self.player_df["basePrice"]
        self.reserve = float(base[base > 0].min()) if (base > 0).any() else 0.0

    def _buy(self, player):
        """The buyer pays, and its squad grows."""
        team, price = player["playsForTeam"], player["auctionPrice"]
        if pd.isna(team):
            return
        state, who = self.team_state[team], (player["playerId"], player["playerName"], team)
        if pd.isna(price):
            self.special_cases["sale_price_missing"].append(who)
            price = 0.0
        elif pd.notna(player["basePrice"]) and price < player["basePrice"]:
            self.special_cases["sale_price_below_base"].append((*who, price, player["basePrice"]))
        if player["auctionStatus"] not in BEFORE_THE_AUCTION and price > self.max_bid(team) + 1e-6:
            self.special_cases["winner_over_max_bid"].append((*who, price, self.max_bid(team)))
        state["remaining_purse"] -= price
        state["players_bought"] += 1
        state["remaining_slots"] -= 1
        if _flag_is_missing(player["isPlayerOverseas"]):
            self.special_cases["overseas_flag_blank"].append(who)
        state["overseas_bought"] += _flag_is_true(player["isPlayerOverseas"])
        state[KIND_COUNTS[player["role"]]] += 1
        # He counts in every role he has, so these counts do not add up to the size of the squad.
        apply_purchase(state, tags_for(self.archetype_tags, player["playerId"]))

    def max_bid(self, team):
        """B_max, the most `team` can pay now."""
        state = self.team_state[team]
        return float(state["remaining_purse"]) - max(0, self.min_squad_size - state["players_bought"] - 1) * self.reserve

    def _able(self, team, player):
        """Whether `team` can open the bidding for `player`."""
        state, base = self.team_state[team], player["basePrice"]
        if state["remaining_slots"] <= 0:
            return False
        if _flag_is_true(player["isPlayerOverseas"]) and state["overseas_bought"] >= self.overseas_limit:
            return False
        return pd.isna(base) or self.max_bid(team) >= float(base)

    # ---- what the bids say --------------------------------------------

    def _bids_of_teams(self, bids):
        """{team: (last bid, the first higher amount after it or nan)} of every team that bid."""
        amounts, out = bids["BidAmount"].to_numpy(dtype=float), {}
        for i, team in enumerate(bids["Team"].to_numpy()):
            # Strictly higher: a team that joins at the standing amount is recorded with that amount.
            higher = amounts[i + 1:][amounts[i + 1:] > amounts[i]]
            out[team] = (amounts[i], float(higher[0]) if len(higher) else np.nan)
        return out

    def _buyer(self, player, bid):
        """
        (buyer, team whose top bid was matched or None). With a right to match, the old team pays
        the top bid without having bid itself.
        """
        team = player["playsForTeam"]
        if team in bid:
            return team, None
        if team in self.teams:
            top = max((t for t in self.teams if t in bid), key=lambda t: bid[t][0], default=None)
            self.special_cases["buyer_absent_from_ladder"].append(
                (player["playerId"], player["playerName"], player["auctionStatus"], team, top))
            return team, top
        self.special_cases["unresolvable_buyer"].append((player["playerId"], player["playerName"], team))
        return None, None

    def _at_least(self, lower, team, winner=False):
        """Worth at least `lower`, and nothing else is known but what the team could pay."""
        upper = self.max_bid(team)
        if not upper > lower:                       # the purse in the files is too small for the price
            self.special_cases["winner_upper_fallback"].append((team, lower, upper))
            upper = 2.0 * lower
        return dict(lower=lower, upper=upper, winner=winner, observation_type="right")

    def _what_it_shows(self, player):
        """{team: lower, upper, winner, observation_type, could_bid, last_bid} for one player."""
        blank = dict(lower=np.nan, upper=np.nan, winner=False, observation_type="unknown", could_bid=True, last_bid=np.nan)
        out = {team: dict(blank) for team in self.teams}
        bid = self._bids_of_teams(self.bids_on.get(player["playerId"], self.no_bids))
        sold, price = player["auctionStatus"] != UNSOLD, player["auctionPrice"]
        buyer, matched = self._buyer(player, bid) if sold else (None, None)
        for team, row in out.items():
            who = (player["playerId"], player["playerName"], team)
            last, following = bid.get(team, (np.nan, np.nan))
            row["last_bid"] = last if sold else np.nan
            if team == buyer:
                row.update(self._at_least(price, team, winner=True))
            elif team not in bid:
                row["could_bid"] = self._able(team, player)
                if row["could_bid"]:
                    row.update(lower=0.01, upper=player["basePrice"], observation_type="left")
                else:
                    self.special_cases["ineligible_never_bidder"].append(who)
            elif not sold:
                continue                            # a bid on a player the file calls unsold: no label
            elif team == matched:
                row.update(self._at_least(last, team))
            else:
                if pd.isna(following):              # its last bid is the last in the file: the price went past it
                    following = price
                    self.special_cases["next_bid_backfilled"].append(who)
                if following <= last and last >= price - 1e-6:
                    # Matched at the top, never outbid.
                    self.special_cases["matched_at_top"].append(who)
                    row.update(self._at_least(last, team))
                elif pd.isna(following) or following <= last:
                    self.special_cases["dropped_bad_interval"].append((*who, last, following))
                    row["last_bid"] = np.nan
                else:
                    declined = following + self.bid_increment(following)
                    if self.max_bid(team) < declined:       # it could not have paid the bid it declined
                        self.special_cases["outbid_at_purse_limit"].append((*who, last, declined))
                        row.update(self._at_least(last, team))
                    else:
                        row.update(lower=last, upper=declined, observation_type="interval")
        return out

    # ---- the rows ------------------------------------------------------

    def _auction_state(self, called, left):
        """What is still to come, the player called included, and which teams want it."""
        kinds, pool = left["role"], pool_archetype_counts(left["playerId"].to_numpy(), self.archetype_tags)
        demand = archetype_demand(self.team_state)
        scarce = scarcity(pool, demand)
        return {
            "auction_order": called + 1, "players_completed": called, "players_remaining": len(left),
            "remaining_batters": int((kinds == "BATTER").sum()), "remaining_bowlers": int((kinds == "BOWLER").sum()),
            "remaining_allrounders": int((kinds == "ALL-ROUNDER").sum()),
            "remaining_wicketkeepers": int((kinds == "WICKETKEEPER").sum()),
            "remaining_overseas": int(left["isPlayerOverseas"].map(_flag_is_true).sum()),
            **auction_archetype_features(pool),
            **{f"{a}_demand": int(demand[a]) for a in ARCHETYPES},
            **{f"{a}_scarcity": float(scarce[a]) for a in ARCHETYPES},
        }, pool, demand

    def replay(self):
        """
        The rows as a frame, players in the order they were called. attrs["auction_state_columns"]
        and attrs["team_state_columns"] name the state before each player.
        """
        self._start()
        rows, auction, squad = [], {}, {}
        for called, (_, player) in enumerate(self.player_df.iterrows()):
            left, own = self.player_df.iloc[called:], tags_for(self.archetype_tags, player["playerId"])
            auction, pool, demand = self._auction_state(called, left)
            shows, ids = self._what_it_shows(player), left["playerId"].to_numpy()
            roles = {f"role12_{a}": float(a in own) for a in ARCHETYPES}
            for team in self.teams:
                squad = dict(self.team_state[team])
                squad.update(team_archetype_features(squad))
                squad.update(focus_features(own, squad, pool, demand, ids, self.archetype_tags))
                rows.append({**{c: team if c == "team" else player[c] for c in PLAYER_COLUMNS}, **auction, **squad, **shows[team], **roles})
            if player["auctionStatus"] != UNSOLD:
                self._buy(player)
        out = pd.DataFrame(rows)
        out.attrs["auction_state_columns"], out.attrs["team_state_columns"] = list(auction), list(squad)
        return out

    def quality_report(self):
        """After replay(): {"problems": what cannot be true of a real auction, "special_cases": counts, "order": ...}."""
        problems = [(team, what) for team, s in self.team_state.items() for what, wrong in (
            ("negative purse", s["remaining_purse"] < 0), ("over the squad size", s["remaining_slots"] < 0),
            ("over the overseas limit", s["overseas_bought"] > self.overseas_limit)) if wrong]
        counts = {k: len(v) for k, v in self.special_cases.items() if v}
        for name, found in (("unreadable_prices", self.unreadable_prices), ("bids_out_of_order", self.non_monotone_ladders)):
            if found:
                counts[name] = len(found)
        return {"problems": problems, "special_cases": counts, "order": self.order_decision["method"],
                "warning": self.order_decision["warning"], "bid_order": self.bid_order_source}
