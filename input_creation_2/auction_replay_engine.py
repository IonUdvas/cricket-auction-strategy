import numpy as np
import pandas as pd

from input_creation_2.archetypes import (
    ARCHETYPES,
    apply_purchase,
    archetype_demand,
    auction_archetype_features,
    build_archetype_tags,
    empty_team_archetype_counts,
    focus_features,
    pool_archetype_counts,
    scarcity,
    tags_for,
    team_archetype_features,
)
import re

from input_creation_2.auction_order import resolve_auction_order
from input_creation_2.money import parse_money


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
    """A yes/no flag from the roster CSV. Blank and unknown are False."""
    if _flag_is_missing(value):
        return False
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes", "y")
    return bool(value)


####################################################################
# The artificial upper bound on a winning observation.
#
# A winner tells us the buyer valued the player at AT LEAST the
# hammer price. It says nothing about the ceiling, so the row is
# right-censored and the interval needs some finite upper end for the
# likelihood to be computable. This constant is that end, as a
# multiple of the price: [P, WINNER_UPPER_MULTIPLE * P).
#
# It is a MODELLING CHOICE, not a fact about the auction, and it is
# the leading suspect for top-of-market compression: the likelihood
# is indifferent between any prediction inside the band and penalises
# predictions above it, so a larger multiple is what lets the model
# chase a marquee price. That makes it something to sweep.
#
# It lives at module scope, and _winner_upper_bound reads it through
# the module namespace at CALL time rather than binding it in
# __init__, precisely so that
#
#     import input_creation_2.auction_replay_engine as eng
#     eng.WINNER_UPPER_MULTIPLE = 3.0
#
# actually changes the next build. Before this existed the value was
# the literal 2 inside _winner_upper_bound, and that assignment
# created a new module attribute nobody read -- a sweep over it
# returned four identical rows and looked like a null result rather
# than like a broken experiment.
#
# If you set this, remember the data cache: src.sweep keys builds on
# it (see _build_key), but any cache of your own must be cleared.
####################################################################
WINNER_UPPER_MULTIPLE = 2.0


class AuctionReplayEngine:
    """
    Replays an IPL auction exactly once.
    During replay, the engine simultaneously constructs

        • auction_state_df
        • team_state_df
        • bid_summary_df
        • training_df
    Every row corresponds to one
        Player × Team
    observed immediately BEFORE the player's auction outcome is applied.
    """

    STATUS_SOLD = "SOLD"
    STATUS_UNSOLD = "UNSOLD"
    STATUS_RETAINED = "RETAINED"
    STATUS_RTM = "RTM"
    STATUS_TRADED = "TRADED"
    STATUS_DRAFTED = "DRAFTED"

    # Acquisitions that happened before the hammer fell. All three move
    # a team's purse and squad exactly like a sale, and none of them is
    # a market-clearing valuation, so all three are applied to team
    # state and then removed from the bidding pool.
    PREAUCTION_STATUSES = (STATUS_RETAINED, STATUS_TRADED, STATUS_DRAFTED)

    # Indian players the source lists by country of birth. 12636: Jhathavedh
    # Subramanyan, born in Hong Kong, who plays for Hyderabad. As an overseas
    # player he was the Sunrisers' ninth of 2024, one more than the rules
    # allow, and cost them their last overseas place for 28 lots.
    NOT_OVERSEAS = (12636,)

    ####################################################################
    # Team aliases
    ####################################################################

    TEAM_ALIASES = {
        "DD": "DC",
        "KXIP": "PBKS",
    }

    ####################################################################
    # Constructor
    ####################################################################

    def __init__(
        self,
        bid_df,
        player_df,
        auction_max_purse,
        squad_size=25,
        overseas_limit=8,
        archetype_df=None,
        bid_increment=None,
        ineligible_never_bidders="drop",
        min_squad_size=None,
        slot_reserve_price=None,
        winner_upper="max_bid",
        winner_upper_cap=None,
    ):
        """
        bid_increment : callable(amount_lakh) -> increment_lakh, or None.
            The step the auctioneer requires above `amount`. When given,
            an outbid team's upper bound is the next bid PLUS one step:
            it was outbid at N and declined to bid N + step, so its value
            is below N + step, not below N (review finding M10). Build it
            with input_creation_2.bid_increments.increment_fn(). None
            keeps the bound at N.
        ineligible_never_bidders : "drop", "raise_bound" or "base_price".
            A team that never bid on a lot gets (0.01, basePrice): "not
            interested at the opening price". That is only evidence when
            the team COULD bid. One with no squad slot, at the overseas
            cap, or without the money for the base price could not, and
            its silence says nothing about its value (review finding H1).
            "drop" gives it no label ("unknown"), sold or unsold: what
            kept it out is its squad and purse before the lot, which the
            model is given, so leaving the row out does not bias the fit.
            "raise_bound" is the earlier rule: (0.01, sale price) on a
            sold lot, dropped on an unsold one. That bound is false for
            a team that would have outbid the buyer. "base_price" is the
            original (0.01, basePrice) for every never-bidder.

            Whatever the rule, every row carries could_bid (metadata,
            never a feature): False for these teams, True otherwise.
        min_squad_size : int or None.
            The minimum squad a team must finish with (18 in the IPL).
            A team must keep enough money to fill its remaining minimum
            slots at the cheapest base price, so the most it can bid is

                remaining_purse - max(0, min_squad_size - bought - 1)
                                  * slot_reserve_price

            (review finding L5). With it, a team whose maximum bid is
            below the base price counts as unable to bid (H1), and an
            outbid team that could not afford the bid it declined is
            right-censored at its last bid instead of being given an
            upper bound it never chose. None turns the rule off.
        slot_reserve_price : float (lakh) or None.
            The price reserved per unfilled minimum slot. None takes the
            lowest base price in this edition's roster, which is the
            cheapest a slot can be filled for (20 L up to 2024, 30 L
            from 2025).
        winner_upper : "max_bid" or "multiple".
            The upper end of a right-censored row (winner, RTM-displaced,
            matched at the top, outbid past its means). In an English
            auction the runner-up sets the price, so the price says only
            that the winner valued the player at least that much: a team
            that would have gone to 8 Cr can buy at 2 Cr. "max_bid" caps
            the row at the most the team could have bid on this lot
            (its purse, less the L5 reserve when min_squad_size is set),
            which is a real, team-specific limit and keeps the interval
            finite. "multiple" is the old [P, WINNER_UPPER_MULTIPLE x P).
            When the team's maximum is not above the price (bad data),
            the multiple is used and the row is counted.
        winner_upper_cap : float > 1 or None.
            Under "max_bid", also cap the row at this multiple of the
            price: upper = min(max bid, cap x price). None: no cap. For
            the ablation of how loose the winner's bound may be.

            winner_upper="split" separates the two kinds of win:

              contested    another team entered the ladder (or the
                           winner matched a rival's bid by RTM), so the
                           runner-up set the price. The winner's value
                           is bounded by what it could pay and, since a
                           war that stops at P rarely hides a value far
                           above it, by 2P: [P, min(max bid, 2P)).
              uncontested  nobody else bid (single bidder, floor
                           acquisition). The price is the base price
                           and says nothing about how far above it the
                           winner would have gone, so the row is
                           right-censored: it carries right_censored =
                           True and the loss scores it as P(V >= P)
                           when its open-right mode is on (it is turned
                           on for "split", see src.training).

            Every row also carries contested_lot (lot-level) and
            right_censored, in the bid-summary block, which is metadata
            and never a feature.
        """
        if winner_upper_cap is not None and not winner_upper_cap > 1:
            raise ValueError(
                f"winner_upper_cap must be > 1 or None, got "
                f"{winner_upper_cap!r}")
        if winner_upper not in ("max_bid", "multiple", "split"):
            raise ValueError(
                f"winner_upper must be 'max_bid', 'multiple' or 'split', got "
                f"{winner_upper!r}"
            )
        if ineligible_never_bidders not in ("drop", "raise_bound", "base_price"):
            raise ValueError(
                f"ineligible_never_bidders must be 'drop', 'raise_bound' or "
                f"'base_price', got {ineligible_never_bidders!r}"
            )

        self.bid_df = bid_df.copy()
        self.player_df = player_df.copy()

        # Archetype tags turn three coarse role counters into eleven that
        # match how a squad is actually built. Optional: without the table
        # the engine keeps emitting the legacy BATTER/BOWLER/ALL-ROUNDER
        # counters and nothing downstream changes.
        self.archetype_tags = (
            build_archetype_tags(archetype_df)
            if archetype_df is not None else None
        )

        self.auction_max_purse = auction_max_purse
        self.squad_size = squad_size
        self.overseas_limit = overseas_limit
        self.bid_increment = bid_increment
        self.ineligible_never_bidders = ineligible_never_bidders
        self.min_squad_size = min_squad_size
        self.slot_reserve_price = slot_reserve_price
        self.winner_upper = winner_upper
        self.winner_upper_cap = winner_upper_cap

        ############################################################
        # Internal state
        ############################################################

        self.teams = None
        self.team_state = None

        ############################################################
        # Output buffers
        ############################################################

        self.outputs = {
            "training": [],
            "auction_state": [],
            "team_state": [],
            "bid_summary": [],
        }

        ############################################################
        # Data-quality diagnostics
        #
        # Every one of these was previously a silent recovery that
        # produced a plausible-looking training row.  They are counted
        # instead, and surfaced by `quality_report()` so a bad roster
        # or bid file shows up as a number rather than as a model that
        # mysteriously underprices RTM players.
        ############################################################

        self.diagnostics = {
            "buyer_absent_from_ladder": [],
            "unresolvable_buyer": [],
            "next_bid_backfilled": [],
            "matched_at_top": [],
            "dropped_bad_interval": [],
            "sale_price_below_base": [],
            "sale_price_missing": [],
            "ineligible_never_bidder": [],
            "overseas_flag_blank": [],
            "outbid_at_purse_limit": [],
            "winner_over_max_bid": [],
            "winner_upper_fallback": [],
        }

        ############################################################
        # Normalize all inputs
        ############################################################

        self._normalize_inputs()


    def _normalize_inputs(self):
        """
        Normalize all auction inputs into a consistent internal schema.

        Responsibilities
        ----------------
        1. Normalize team aliases
        2. Parse all monetary columns
        3. Normalize auction status
        4. Sort player and bid tables
        5. Discover participating teams
        """

        self.player_df = self.player_df.copy()
        self.bid_df = self.bid_df.copy()

        # ---------------------------------------------------------
        # Normalize team aliases
        # ---------------------------------------------------------

        self.player_df["playsForTeam"] = (
            self.player_df["playsForTeam"]
            .replace(self.TEAM_ALIASES)
        )

        self.bid_df["Team"] = (
            self.bid_df["Team"]
            .replace(self.TEAM_ALIASES)
        )

        self.bid_df["playsForTeam"] = (
            self.bid_df["playsForTeam"]
            .replace(self.TEAM_ALIASES)
        )

        # Players whose overseas flag is wrong in the source.
        flagged = self.player_df["playerId"].isin(self.NOT_OVERSEAS)
        if "isPlayerOverseas" in self.player_df and flagged.any():
            self.player_df["isPlayerOverseas"] = (
                self.player_df["isPlayerOverseas"].mask(flagged, False))

        # ---------------------------------------------------------
        # Parse monetary columns
        # ---------------------------------------------------------

        money_cols = [
            "basePrice",
            "auctionPrice",
        ]

        for col in money_cols:
            self.player_df[col] = (
                self.player_df[col]
                .apply(self._parse_price)
            )

        money_cols = [
            "BidAmount",
            "basePrice",
            "auctionPrice",
        ]

        for col in money_cols:
            self.bid_df[col] = (
                self.bid_df[col]
                .apply(self._parse_price)
            )

        # ---------------------------------------------------------
        # Normalize auction status
        # ---------------------------------------------------------

        self.player_df["auctionStatus"] = (
            self.player_df["auctionStatus"]
            .astype(str)
            .str.strip()
            .str.upper()
        )

        self.bid_df["auctionStatus"] = (
            self.bid_df["auctionStatus"]
            .astype(str)
            .str.strip()
            .str.upper()
        )

        # ---------------------------------------------------------
        # Sort data
        # ---------------------------------------------------------

        # ---------------------------------------------------------
        # Bid ordering
        #
        # This used to sort on (playerId, BidAmount) and then OVERWRITE
        # BidNumber with a cumcount, i.e. it threw away the recorded
        # bid sequence and re-derived it from the amounts.  Two things
        # went wrong with that.
        #
        # First, sort_values defaults to quicksort, which is unstable,
        # so equal BidAmounts came out in arbitrary order and the
        # last_bid / next_bid ladder for those teams was arbitrary too.
        #
        # Second and worse: when the recorded auctionPrice is not the
        # maximum BidAmount in the ladder (RTM, an unlogged final bid,
        # a rounding difference), re-sorting by amount puts a LOSING
        # team last.  The last team in the ladder is the one team that
        # never receives a next_bid, so that team ended up with
        # upper = NaN -- which auction_dataset.py then filled with 0
        # and the loss turned into a width-0.001 interval asserting
        # that team's valuation to three decimal places.
        #
        # So: trust the recorded BidNumber when the file has one, and
        # fall back to a STABLE sort on amount when it doesn't.
        # ---------------------------------------------------------

        has_recorded_order = (
            "BidNumber" in self.bid_df.columns
            and self.bid_df["BidNumber"].notna().all()
        )

        if has_recorded_order:
            self.bid_df = (
                self.bid_df
                .sort_values(["playerId", "BidNumber"], kind="mergesort")
                .reset_index(drop=True)
            )
        else:
            self.bid_df = (
                self.bid_df
                .sort_values(["playerId", "BidAmount"], kind="mergesort")
                .reset_index(drop=True)
            )

            self.bid_df["BidNumber"] = (
                self.bid_df
                .groupby("playerId")
                .cumcount() + 1
            )

        self.bid_order_source = (
            "recorded" if has_recorded_order else "reconstructed"
        )

        # A ladder whose amounts fall as BidNumber rises means the
        # recorded order and the recorded amounts disagree; one of them
        # is wrong and the interval bounds built from them will be too.
        self.non_monotone_ladders = sorted(
            pid
            for pid, grp in self.bid_df.groupby("playerId")
            if not grp["BidAmount"].is_monotonic_increasing
        )
        
        # TRADED and DRAFTED used to be absent here, so every traded or
        # drafted player was discarded before the replay began -- and
        # with them, the purse they cost. 49 players across seven
        # seasons, including the entire 2022 GT/LSG draft (KL Rahul at
        # 17 Cr, Hardik Pandya and Rashid Khan at 15 Cr each), Cameron
        # Green's 17.5 Cr trade to RCB in 2024 and Sanju Samson's 18 Cr
        # move to CSK in 2026.
        #
        # The rows themselves are no great loss: a trade fee and a draft
        # pick are negotiated, not bid, so they are not valuations. The
        # purse is the loss. GT began the 2022 auction 3800 lakh down
        # and LSG 3020 lakh down -- 42% and 34% of the purse -- and the
        # engine had both starting at the full 9000. Every team_state
        # feature for those franchises was wrong for the whole auction.
        VALID_STATUSES = {
            self.STATUS_SOLD,
            self.STATUS_UNSOLD,
            self.STATUS_RETAINED,
            self.STATUS_RTM,
            self.STATUS_TRADED,
            self.STATUS_DRAFTED,
        }

        self.player_df = (
            self.player_df[
                self.player_df["auctionStatus"].isin(VALID_STATUSES)
            ]
            .reset_index(drop=True)
        )

        # NOTE: no global sort_values("BidNumber") here any more.
        # BidNumber is a WITHIN-player counter, so sorting the whole
        # frame by it interleaved every player's first bid, then every
        # player's second bid, and so on.  Nothing downstream wanted
        # that -- _build_bid_summary re-sorts per player anyway -- and
        # it destroyed the only global ordering the frame had.

        valid_player_ids = set(self.player_df["playerId"])

        self.bid_df = (
            self.bid_df[
                self.bid_df["playerId"].isin(valid_player_ids)
            ]
            .reset_index(drop=True)
        )

        # Auction order.
        #
        # This used to be an unconditional `self.player_df.iloc[::-1]`
        # on the assumption the file arrives newest-first. The
        # assumption is load-bearing -- auction_order,
        # players_remaining and every purse trajectory come from it --
        # and nothing checked it, so a forward-ordered file produced a
        # well-formed frame describing an auction that ran backwards.
        #
        # resolve_auction_order prefers an explicit lot/timestamp
        # column when the file has one, and otherwise picks a direction
        # by testing which one keeps every team's running spend inside
        # its purse. See input_creation_2/auction_order.py.
        self.player_df, self.order_decision = resolve_auction_order(
            self.player_df,
            self.auction_max_purse,
            bid_df=self.bid_df,
        )

        # ---------------------------------------------------------
        # Participating teams
        # ---------------------------------------------------------

        self.teams = sorted(
            set(self.bid_df["Team"].dropna())
            |
            set(self.player_df["playsForTeam"].dropna())
        )

        CANONICAL_ROLES = {"BATTER", "BOWLER", "ALL-ROUNDER", "WICKETKEEPER"}

        def _normalize_role(role):
            """
            Collapse any raw role string onto one of the four
            canonical roles. Exact aliases are checked first;
            anything else falls back to keyword matching so
            compound labels (e.g. "Bowler Allrounder",
            "Batting Allrounder", "WK-Batsman") still land on the
            right bucket instead of silently becoming their own
            unrecognized category -- which previously caused
            _increment_role_count and _snapshot_auction_state's
            remaining_bowlers/remaining_allrounders to undercount
            any player whose role wasn't an exact-match string.
            """
            role = str(role).upper().strip()

            exact_aliases = {
                "WK-BATTER": "WICKETKEEPER",
                "ALLROUNDER": "ALL-ROUNDER",
            }

            if role in exact_aliases:
                return exact_aliases[role]

            if role in CANONICAL_ROLES:
                return role

            compact = role.replace("-", "").replace(" ", "")

            if "ALLROUNDER" in compact:
                return "ALL-ROUNDER"
            if "WK" in compact or "WICKETKEEPER" in compact:
                return "WICKETKEEPER"
            if "BOWL" in compact:
                return "BOWLER"
            if "BAT" in compact:
                return "BATTER"

            # Nothing matched -- fail loudly rather than silently
            # dropping this player out of every role-based count.
            raise ValueError(
                f"Unrecognized player role: {role!r}. Add it to "
                f"_normalize_role's alias/keyword handling."
            )

        self.player_df["role"] = self.player_df["role"].apply(_normalize_role)


    def _parse_price(self, value):
        """
        Convert auction prices into numeric values (Lakhs).

        Delegates to input_creation_2.money.parse_money, which is the
        single implementation shared with the salary history in
        player_features/demographics.py. The two used to be separate
        regexes that disagreed on "13.00 Crore" (this one: 13 lakh,
        by luck; that one: None, silently) -- see money.py.

        Unparseable values are collected on the engine rather than
        dropped, and surface in quality_report().
        """
        if not hasattr(self, "_unparseable_prices"):
            self._unparseable_prices = []

        return parse_money(
            value,
            require_unit=False,
            unparseable=self._unparseable_prices,
        )

    def _initialize_team_state(self):
        """
        Initialize the dynamic state maintained for each team during
        the auction replay.

        Returns
        -------
        dict
            Dictionary keyed by team name.
        """

        self.team_state = {
            team: {
                # Purse remaining
                "remaining_purse": self.auction_max_purse,
                # Number of players already acquired
                "players_bought": 0,
                # Squad slots remaining
                "remaining_slots": self.squad_size,
                # Overseas players already acquired
                "overseas_bought": 0,
                # Role composition
                "batters_bought": 0,
                "bowlers_bought": 0,
                "allrounders_bought": 0,
                "wicketkeepers_bought": 0,

                # Archetype counters live alongside the legacy role
                # counters rather than replacing them, so an ablation is a
                # column selection rather than a rebuild.
                **(empty_team_archetype_counts()
                   if self.archetype_tags is not None else {}),
            }
            for team in self.teams
        }

    def _apply_preauction_events(self):
        """
        Apply all auction events that occurred before the first player
        entered the auction: retentions, trades and draft picks.
        """
        preauction = self.player_df[
            self.player_df["auctionStatus"].isin(self.PREAUCTION_STATUSES)
        ]
        for _, player in preauction.iterrows():
            # A retention is economically identical to a sale: one
            # player leaves the pool, one team's purse/slot/role
            # counters move. Reuse _apply_sale so this can never
            # drift out of sync with how a normal sale is applied.
            self._apply_sale(player)

        ############################################################
        # Remove retained players from the auction replay
        ############################################################

        self.player_df = (
            self.player_df[
                ~self.player_df["auctionStatus"].isin(
                    self.PREAUCTION_STATUSES
                )
            ]
            .reset_index(drop=True)
        )
        

    def _increment_role_count(self, state, role):
        role = role.upper()

        mapping = {
            "BATTER": "batters_bought",
            "BOWLER": "bowlers_bought",
            "ALL-ROUNDER": "allrounders_bought",
            "WICKETKEEPER": "wicketkeepers_bought",
        }

        key = mapping.get(role)

        if key is not None:
            state[key] += 1

    def _archetypes_of(self, player_id):
        if self.archetype_tags is None:
            return ()
        return tags_for(self.archetype_tags, player_id)

    def _snapshot_auction_state(
        self,
        auction_order,
    ):
        """
        Construct auction-level features immediately before the
        current player is auctioned.
        """

        remaining = self.player_df.iloc[auction_order:]

        return {
            "auction_order": auction_order + 1,
            "players_completed": auction_order,
            "players_remaining": len(self.player_df) - auction_order,
            "remaining_batters":
                (remaining["role"] == "BATTER").sum(),
            "remaining_bowlers":
                (remaining["role"] == "BOWLER").sum(),
            "remaining_allrounders":
                (remaining["role"] == "ALL-ROUNDER").sum(),
            "remaining_wicketkeepers":
                (remaining["role"] == "WICKETKEEPER").sum(),
            "remaining_overseas":
                int(remaining["isPlayerOverseas"].map(_flag_is_true).sum()),
            **self._archetype_auction_state(remaining),
        }

    def _archetype_auction_state(self, remaining):
        """
        Per-archetype supply, demand and scarcity over the un-auctioned pool.

        Supply is a count of players still to come; demand is a count of teams
        that still want the archetype AND have a slot to put him in. The ratio
        is what makes a fourth right-arm seamer cheap in a year with thirty of
        them and expensive in a year with four.
        """
        if self.archetype_tags is None:
            return {}

        pool = pool_archetype_counts(
            remaining["playerId"].to_numpy(),
            self.archetype_tags,
        )
        demand = archetype_demand(self.team_state)
        scarce = scarcity(pool, demand)

        out = auction_archetype_features(pool)
        out.update({f"{a}_demand": int(demand[a]) for a in ARCHETYPES})
        out.update({f"{a}_scarcity": float(scarce[a]) for a in ARCHETYPES})
        return out
    
    def _build_bid_summary(
        self,
        player,
    ):
        """
        Construct valuation observations for every team for a single player.
        Parameters
        ----------
        player : pd.Series
            Row from self.player_df.
        Returns
        -------
        dict
            {
                team_name : {
                    "lower": ...,
                    "upper": ...,
                    "winner": ...,
                    "observation_type": ...
                }
            }

        Notes
        -----
        This function is PURE.
        It never modifies team state.
        """

        player_bid_df = (
            self.bid_df[
                self.bid_df["playerId"] == player["playerId"]
            ]
            .sort_values("BidNumber")
            .reset_index(drop=True)
        )       

        status = player["auctionStatus"]

        if status == self.STATUS_SOLD:
            return self._summary_sold(
                player,
                player_bid_df,
            )

        elif status == self.STATUS_RTM:
            return self._summary_rtm(
                player,
                player_bid_df,
            )

        elif status == self.STATUS_RETAINED:
            return self._summary_retained(
                player,
                player_bid_df,
            )
        elif status == self.STATUS_UNSOLD:
            return self._summary_unsold(
                player,
                player_bid_df,
            )

        else:
            raise ValueError(
                f"Unknown auction status: {status}"
            )
        

    def _empty_team_summary(self):
        """
        Create an empty valuation dictionary for every team.
        """

        return {
            team: {
                "lower": np.nan,
                "upper": np.nan,
                "winner": False,
                "observation_type": "unknown",
            }
            for team in self.teams

        }

    def _winner_upper_bound(
        self,
        winning_bid,
        team=None,
        contested=False,
    ):
        """
        The upper bound of a right-censored row. With `team` and
        winner_upper="max_bid": the most that team could bid on this lot
        (see __init__). Otherwise, or as the fallback, the old artificial
        bound WINNER_UPPER_MULTIPLE x bid.

        The multiple is read from the module global on every call, so
        monkeypatching WINNER_UPPER_MULTIPLE takes effect on the next
        build. Do NOT cache it on self: an engine constructed before
        the assignment would keep the old value and the sweep would
        silently measure nothing.
        """
        multiple = globals().get("WINNER_UPPER_MULTIPLE", 2.0)

        if not multiple or multiple <= 1.0:
            raise ValueError(
                f"WINNER_UPPER_MULTIPLE must be > 1 (got {multiple!r}). "
                f"A multiple of 1 collapses the winner interval to a "
                f"point, and <1 inverts it; the loss clamps both to "
                f"lower + 1e-3 and the row becomes a near-certain "
                f"assertion carrying a huge NLL."
            )

        mode = getattr(self, "winner_upper", "multiple")
        if team is not None and mode in ("max_bid", "split"):
            limit = self.max_bid(team)
            if pd.notna(limit) and pd.notna(winning_bid) and limit > winning_bid:
                cap = getattr(self, "winner_upper_cap", None)
                if cap is not None:
                    limit = min(limit, cap * winning_bid)
                # A contested win: the runner-up set the price, and the
                # winner's value is read as at most twice it.
                if mode == "split" and contested:
                    limit = min(limit, 2.0 * winning_bid)
                return float(limit)
            self.diagnostics["winner_upper_fallback"].append(
                (team, winning_bid, limit))

        return winning_bid * multiple
    
    def _extract_team_bid_history(
        self,
        player_bid_df,
        base_price,
    ):

        history = {}
        # initialize
        for team in self.teams:
            history[team] = {   
                "entered": False, 
                "all_bids": [], 
                "last_bid": np.nan,  
                "previous_bid": np.nan,
                "next_bid": np.nan,
            }
    
        # collect bids
        for _, row in player_bid_df.iterrows():
            history[row["Team"]]["all_bids"].append(row["BidAmount"])
    
        # fill last/previous
        for team in self.teams:
            bids = history[team]["all_bids"]    
            if len(bids) == 0:
                continue    
            history[team]["entered"] = True    
            history[team]["last_bid"] = bids[-1]    
            history[team]["previous_bid"] = (
                bids[-2] if len(bids) >= 2 else base_price
            )
    
        ############################################################
        # next_bid = the first later bid STRICTLY GREATER than this
        # team's LAST bid, i.e. the amount it declined to match.
        #
        # Strictly greater, not literally the next row: the source
        # records a tie-in whenever a new team joins at the standing
        # amount (Rishabh Pant 2025: DC 20.75 | LSG 20.75 | LSG 27.00),
        # and DC was outbid by 27, not by its own 20.75.
        #
        # From the LAST bid only (review finding M2). This used to loop
        # over every bid the team placed and overwrite next_bid only when
        # a higher bid followed. When the team's last bid had no higher
        # bid after it -- the ladder ends below the sale price -- the
        # value from an EARLIER bid survived:
        #
        #     MI 20 | CSK 25 | MI 30, sold to CSK at 35
        #
        # left MI with next_bid 25 from its first bid, the interval
        # [30, 25) was empty, and the row was dropped. Now next_bid is
        # NaN there, and _summary_sold falls back to the sale price.
        ############################################################

        bids = player_bid_df.reset_index(drop=True)
        amounts = bids["BidAmount"].to_numpy(dtype=float)
        last_position = {
            team: i for i, team in enumerate(bids["Team"].to_numpy())
        }

        for team, i in last_position.items():
            later = amounts[i + 1:]
            above = later[later > amounts[i]]
            if len(above):
                history[team]["next_bid"] = float(above[0])
    
        return history
    
    def _resolve_purchase(self, player, history):
        """
        Work out who actually paid for this player, and who (if anyone)
        held the top bid but did not get him.

        Returns (winning_team, winning_bid, displaced_team).

        The old code took `playsForTeam` as the winner and left it at
        that.  On a normal sale that is right.  On an RTM it is not:
        the RTM-exercising team matches the top bid without ever
        appearing in the bid ladder, so `playsForTeam` had
        entered == False and fell into the "never entered" branch --
        the team that just paid 9 crore was labelled as valuing the
        player below his base price.  Meanwhile the genuine top bidder
        was scored as an ordinary losing bidder, and being last in the
        ladder had no next_bid, so his upper bound was NaN.

        One player, two corrupted rows, no error raised.
        """

        declared = player["playsForTeam"]
        winning_bid = player["auctionPrice"]

        entered = [t for t in self.teams if history[t]["entered"]]

        top_team = None
        if entered:
            top_team = max(entered, key=lambda t: history[t]["last_bid"])

        # Normal sale: the buyer is in the ladder.
        if declared in entered:
            return declared, winning_bid, None

        # RTM: the buyer never bid, but did pay.  The top bidder is
        # displaced rather than outbid -- nobody ever went above him,
        # so he is right-censored at his own last bid, not bounded
        # above by a bid that does not exist.
        if pd.notna(declared) and declared in self.teams:
            self.diagnostics["buyer_absent_from_ladder"].append(
                (player["playerId"], player["playerName"],
                 player["auctionStatus"], declared, top_team)
            )
            return declared, winning_bid, top_team

        # No usable buyer at all.  Emitting a winner row here would be
        # inventing one, so the caller gets None and every bidding team
        # is recorded as an interval against the sale price.
        self.diagnostics["unresolvable_buyer"].append(
            (player["playerId"], player["playerName"], declared)
        )
        return None, winning_bid, None

    def _reserve_price(self):
        """Lakh reserved per unfilled minimum slot (L5)."""
        if self.slot_reserve_price is not None:
            return float(self.slot_reserve_price)
        cached = getattr(self, "_slot_reserve_cache", None)
        if cached is None:
            base = pd.to_numeric(self.player_df.get("basePrice"),
                                 errors="coerce")
            base = base[base > 0] if base is not None else base
            cached = float(base.min()) if base is not None and len(base) else 0.0
            self._slot_reserve_cache = cached
        return cached

    def max_bid(self, team):
        """
        The most `team` can bid right now: its purse less the money it
        must keep for the minimum squad (review finding L5). The purse
        itself when the rule is off.
        """
        state = (self.team_state or {}).get(team)
        if state is None:
            return np.nan
        purse = float(state["remaining_purse"])
        if getattr(self, "min_squad_size", None) is None:
            return purse
        # This lot fills one of the slots, so it is not reserved for.
        unfilled = max(0, int(self.min_squad_size)
                       - int(state["players_bought"]) - 1)
        return purse - unfilled * self._reserve_price()

    def _ineligibility(self, team, player):
        """
        Why `team` could not have bid on `player` at the opening price,
        or None if it could. Read from team state just before this lot.
        """
        state = (self.team_state or {}).get(team)
        if state is None:
            return None
        if state["remaining_slots"] <= 0:
            return "no_squad_slot"
        if (_flag_is_true(player.get("isPlayerOverseas"))
                and state["overseas_bought"] >= self.overseas_limit):
            return "overseas_cap"
        base = player.get("basePrice")
        if pd.notna(base) and state["remaining_purse"] < float(base):
            return "purse_below_base"
        if pd.notna(base) and self.max_bid(team) < float(base):
            return "purse_reserve"
        return None

    def _never_bidder(self, player, team, upper_if_ineligible):
        """
        The row for a team that never entered the ladder (and did not win).

        (0.01, basePrice) when it could have bid. When it could not, see
        `ineligible_never_bidders` in __init__.
        """
        base_price = player["basePrice"]
        row = {"lower": 0.01, "upper": base_price, "winner": False,
               "observation_type": "left"}

        why = self._ineligibility(team, player)
        row["could_bid"] = why is None
        if why is None or self.ineligible_never_bidders == "base_price":
            return row

        self.diagnostics["ineligible_never_bidder"].append(
            (player["playerId"], player["playerName"], team, why)
        )
        if self.ineligible_never_bidders == "raise_bound" and pd.notna(
                upper_if_ineligible) and (
                pd.isna(base_price) or upper_if_ineligible > base_price):
            row["upper"] = float(upper_if_ineligible)
            return row
        # No bound to give: the team could not have shown its value.
        return {"lower": np.nan, "upper": np.nan, "winner": False,
                "observation_type": "unknown", "could_bid": False}

    def _summary_sold(
        self,
        player,
        player_bid_df,
    ):
        """
        Construct valuation observations for a sold player.
        """

        summary = self._empty_team_summary()

        history = self._extract_team_bid_history(
            player_bid_df,
            player["basePrice"]
        )

        base_price = player["basePrice"]

        winner, winning_bid, displaced = self._resolve_purchase(
            player, history
        )

        # Contested: some team other than the winner entered the ladder.
        # Under RTM the buyer never enters but the displaced top bidder
        # did, so a matched sale is contested too. A single bidder, or a
        # sale with no ladder at all, is not.
        contested = any(
            history[t]["entered"] for t in self.teams if t != winner
        )
        split = getattr(self, "winner_upper", None) == "split"

        for team in self.teams:
            info = history[team]
            summary[team]["contested_lot"] = bool(contested)

            ####################################################
            # Never entered bidding
            ####################################################

            if not info["entered"]:

                # The RTM buyer never bids, so "did not enter" must not
                # be read as "did not want him".
                if team == winner:
                    summary[team].update({
                        "lower": winning_bid,
                        "upper": self._winner_upper_bound(
                            winning_bid, team, contested=contested),
                        "winner": True,
                        "observation_type": "right",
                    })
                    if split:
                        summary[team]["right_censored"] = not contested
                    continue

                summary[team].update(
                    self._never_bidder(player, team, winning_bid)
                )

                continue

            ####################################################
            # Winner
            ####################################################

            if team == winner:
                summary[team].update({
                    "previous_bid": info["previous_bid"],
                    "last_bid": info["last_bid"],
                    "lower": winning_bid,
                    "upper": self._winner_upper_bound(
                        winning_bid, team, contested=contested),
                    "winner": True,
                    "observation_type": "right",
                })
                if split:
                    summary[team]["right_censored"] = not contested

                continue

            ####################################################
            # Top bidder displaced by RTM
            #
            # Never outbid, so there is no upper bound on what he was
            # willing to pay -- same censoring shape as a winner, minus
            # the winner flag.
            ####################################################

            if team == displaced:
                summary[team].update({
                    "previous_bid": info["previous_bid"],
                    "last_bid": info["last_bid"],
                    "lower": info["last_bid"],
                    "upper": self._winner_upper_bound(info["last_bid"], team),
                    "winner": False,
                    "observation_type": "right",
                })

                continue

            ####################################################
            # Losing bidder
            #
            # upper is the bid this team declined to match.  When the
            # ladder does not record one (this team placed the final
            # logged bid), the sale price is the correct bound: they
            # were outbid by it.  Falling through with NaN is what
            # produced the width-0.001 intervals.
            ####################################################

            upper = info["next_bid"]
            lower = info["last_bid"]

            if pd.isna(upper):
                upper = winning_bid
                self.diagnostics["next_bid_backfilled"].append(
                    (player["playerId"], player["playerName"], team)
                )

            ################################################
            # Matched at the top, not outbid.
            #
            # Under RTM the bidding stops and the original team
            # MATCHES the standing bid, so the top bidder's last
            # bid equals the sale price. That leaves upper == lower
            # and these rows were being discarded as degenerate --
            # 19 of them in 2018, 14 in 2025, and they are the most
            # informative rows in the file. Arshdeep Singh's 18 Cr
            # in 2025 was one: SRH bid it, PBKS matched it, and
            # SRH's row said only "unusable" instead of "SRH valued
            # Arshdeep at 18 Cr or more".
            #
            # A team that was matched rather than outbid was never
            # asked to go higher, so there is no upper bound on
            # what it would have paid: right-censored, exactly like
            # the winner and like the ladder-absent RTM case that
            # `displaced` already covers.
            ################################################

            matched_at_top = (
                pd.notna(lower)
                and pd.notna(winning_bid)
                and upper <= lower
                and lower >= winning_bid - 1e-6
            )

            if matched_at_top:
                summary[team].update({
                    "previous_bid": info["previous_bid"],
                    "last_bid": lower,
                    "lower": lower,
                    "upper": self._winner_upper_bound(lower, team),
                    "winner": False,
                    "observation_type": "right",
                })
                self.diagnostics["matched_at_top"].append(
                    (player["playerId"], player["playerName"], team, lower)
                )
                continue

            # Still unusable -> record it as unknown rather than emit a
            # degenerate interval.  A team cannot have been outbid by a
            # number at or below its own bid.
            if pd.isna(upper) or pd.isna(lower) or upper <= lower:
                self.diagnostics["dropped_bad_interval"].append(
                    (player["playerId"], player["playerName"], team,
                     lower, upper)
                )
                continue

            ################################################
            # Outbid at `upper`, so the bid this team declined is
            # upper + one increment (review finding M10).
            ################################################
            if self.bid_increment is not None:
                step = self.bid_increment(upper)
                if pd.notna(step) and step > 0:
                    upper = upper + float(step)

            ################################################
            # Outbid beyond what the team could pay (review
            # finding L5). Declining a bid it could not afford says
            # nothing about its value, only that it was worth at
            # least its own last bid and at most what it could pay:
            # [last bid, max bid), the same shape as a winner's row.
            ################################################
            if getattr(self, "min_squad_size", None) is not None:
                limit = self.max_bid(team)
                if pd.notna(limit) and limit < upper:
                    summary[team].update({
                        "previous_bid": info["previous_bid"],
                        "last_bid": lower,
                        "lower": lower,
                        "upper": self._winner_upper_bound(lower, team),
                        "winner": False,
                        "observation_type": "right",
                    })
                    self.diagnostics["outbid_at_purse_limit"].append(
                        (player["playerId"], player["playerName"], team,
                         lower, upper, limit)
                    )
                    continue

            summary[team].update({
                "previous_bid": info["previous_bid"],
                "last_bid": lower,
                "lower": lower,
                "upper": upper,
                "winner": False,
                "observation_type": "interval",
            })

        return summary
    
    def _summary_unsold(
        self,
        player,
        player_bid_df,
    ):
        """
        Construct valuation observations for an unsold player.
        """
        summary = self._empty_team_summary()
        history = self._extract_team_bid_history(
            player_bid_df,
            player["basePrice"]
        )
        base_price = player["basePrice"]

        for team in self.teams:
            info = history[team]

            ###############################################
            # Never entered
            ###############################################

            if not info["entered"]:
                summary[team].update(
                    self._never_bidder(player, team, np.nan)
                )

                continue

        return summary
    
    def _summary_retained(
        self,
        player,
        player_bid_df=None,
    ):
        """
        Construct valuation observations for retained players.

        Not reached by replay(): retained, traded and drafted players are
        charged to their team's purse in _apply_preauction_events and then
        removed from the pool before the first lot, so they produce no
        training rows. That is intended -- a retention price is set by the
        retention slabs, not by bidding -- and kept here only for callers
        that build a summary for a single retained player by hand.
        """

        summary = self._empty_team_summary()
        retained_team = player["playsForTeam"]
        retained_price = player["auctionPrice"]

        for team in self.teams:
            if team == retained_team:
                summary[team].update({
                    "lower": retained_price,
                    "upper": self._winner_upper_bound(
                        retained_price
                    ),
                    "winner": True,
                    "observation_type": "right",
                })

            else:

                summary[team].update({
                    "lower": np.nan,
                    "upper": np.nan,
                    "winner": False,
                    "observation_type": "unknown",
                })

        return summary
    
    def _summary_rtm(self, player, player_bid_df):
        """
        RTM purchases are treated identically to normal sales for
        valuation-interval purposes, for now.
        """
        return self._summary_sold(player, player_bid_df)

    def _player_metadata(
        self,
        player,
        team,
    ):
        """
        Static metadata for a Player × Team training row.
        """
        return {
            "playerId": player["playerId"],
            "playerName": player["playerName"],
            "team": team,
            "role": player["role"],
            "country": player["country"],
            "countryId": player["countryId"],
            "cappedStatus": player["cappedStatus"],
            "isPlayerOverseas": player["isPlayerOverseas"],
            "basePrice": player["basePrice"],
            "auctionPrice": player["auctionPrice"],
            "auctionStatus": player["auctionStatus"],
            "playsForTeam": player["playsForTeam"],
        }
    
    def _build_player_training_rows(
        self,
        player,
        auction_order,
    ):
        """
        Construct all training rows for a single player.
        One row is produced for every team.
        This function is PURE.
        It snapshots the current auction state but DOES NOT modify it.
        """

        ############################################################
        # Auction-wide state
        ############################################################

        auction_state = self._snapshot_auction_state(
            auction_order
        )

        ############################################################
        # Bid summary
        ############################################################

        bid_summary = self._build_bid_summary(
            player
        )

        ############################################################
        # Archetype focus
        ############################################################
        #
        # Sending every archetype's state on every row asks the model
        # to learn that wrist-spin supply is irrelevant while an
        # opener is being sold. The focus block sends only the
        # archetypes THIS player carries, reduced to fixed width
        # because the number of them varies from one to four.
        # It is team-specific, so it is built inside the team loop.
        ############################################################

        own_archetypes = self._archetypes_of(player["playerId"])
        remaining_ids = (
            self.player_df.iloc[auction_order:]["playerId"].to_numpy()
            if self.archetype_tags is not None else []
        )
        pool_counts = (
            pool_archetype_counts(remaining_ids, self.archetype_tags)
            if self.archetype_tags is not None else {}
        )
        demand_counts = (
            archetype_demand(self.team_state)
            if self.archetype_tags is not None else {}
        )

        ############################################################
        # One row per team
        ############################################################

        for team in self.teams:
            ########################################################
            # Components
            ########################################################
            player_info = self._player_metadata(
                player,
                team,
            )

            team_state = self.team_state[team].copy()
            interval = bid_summary[team].copy()

            # Label metadata for the loss (bid-summary block, never a
            # feature). Outside "split" every right row is open-ended
            # in the loss's open-right mode, as before; under "split"
            # only an uncontested win is (set in _summary_sold).
            #
            # Placed right after the four keys every summary starts
            # with, so the frame's column order (the union over rows in
            # order of first appearance, which every edition must agree
            # on) does not depend on whether the first row's team bid.
            meta = {
                "contested_lot": bool(interval.pop("contested_lot", False)),
                "right_censored": bool(interval.pop(
                    "right_censored",
                    getattr(self, "winner_upper", None) != "split"
                    and interval.get("observation_type") == "right",
                )),
                # False: a never-bidder with no slot, overseas room or
                # money for the base price (_never_bidder).
                "could_bid": bool(interval.pop("could_bid", True)),
            }
            if self.archetype_tags is not None:
                for tag in ARCHETYPES:
                    meta[f"role12_{tag}"] = float(tag in own_archetypes)
            head = {k: interval.pop(k)
                    for k in ("lower", "upper", "winner", "observation_type")
                    if k in interval}
            interval = {**head, **meta, **interval}

            if self.archetype_tags is not None:
                team_state.update(team_archetype_features(team_state))
                team_state.update(focus_features(
                    own_archetypes,
                    team_state,
                    pool_counts,
                    demand_counts,
                    remaining_ids,
                    self.archetype_tags,
                ))

            ########################################################
            # Individual outputs
            ########################################################

            auction_state_row = {
                **player_info,
                **auction_state,
            }

            # auction_state is deliberately NOT spread in here.
            # team_state_df.columns is what becomes
            # attrs["team_state_columns"], so including auction_state
            # made all eight auction-level features members of BOTH
            # column groups -- and AuctionAdjustmentNetwork
            # concatenates both groups, so auction_order,
            # players_remaining and friends were fed to the model
            # twice, at double weight against remaining_purse.
            team_state_row = {
                **player_info,
                **team_state,
            }

            bid_summary_row = {
                **player_info,
                **interval,
            }

            training_row = {
                **player_info,
                **auction_state,
                **team_state,
                **interval,
            }

            ########################################################
            # Save
            ########################################################

            self.outputs["auction_state"].append(
                auction_state_row
            )

            self.outputs["team_state"].append(
                team_state_row
            )

            self.outputs["bid_summary"].append(
                bid_summary_row
            )

            self.outputs["training"].append(
                training_row
            )

    def _apply_sale(
        self,
        player,
    ):
        """
        Apply a successful auction sale to the team state.
        """

        team = player["playsForTeam"]

        if pd.isna(team):
            return

        state = self.team_state[team]

        ############################################################
        # Purse
        ############################################################

        price = player["auctionPrice"]

        # Subtracting NaN turns a team's purse into NaN for the rest of
        # the auction, and every team_state feature after that point is
        # NaN too -- which the dataset then filled with 0, i.e. "this
        # team has no money left", for every subsequent player.
        if pd.isna(price):
            self.diagnostics["sale_price_missing"].append(
                (player["playerId"], player["playerName"], team)
            )
            price = 0.0

        elif (
            pd.notna(player["basePrice"])
            and price < player["basePrice"]
        ):
            self.diagnostics["sale_price_below_base"].append(
                (player["playerId"], player["playerName"],
                 price, player["basePrice"])
            )

        # A sale above the L5 maximum bid means the rule (or the data)
        # is off for this team: counted, not corrected.
        if (getattr(self, "min_squad_size", None) is not None
                and str(player.get("auctionStatus", "")).upper()
                not in self.PREAUCTION_STATUSES
                and price > self.max_bid(team) + 1e-6):
            self.diagnostics["winner_over_max_bid"].append(
                (player["playerId"], player["playerName"], team,
                 price, self.max_bid(team))
            )

        state["remaining_purse"] -= price

        ############################################################
        # Squad
        ############################################################

        state["players_bought"] += 1
        state["remaining_slots"] -= 1

        ############################################################
        # Overseas
        ############################################################

        # `if player["isPlayerOverseas"]:` counted a blank flag as
        # overseas: one empty cell makes the column object-typed, and
        # NaN is truthy (review finding L3). Blank is not overseas.
        flag = player["isPlayerOverseas"]
        if _flag_is_missing(flag):
            self.diagnostics["overseas_flag_blank"].append(
                (player["playerId"], player["playerName"], team)
            )
        if _flag_is_true(flag):
            state["overseas_bought"] += 1

        ############################################################
        # Role
        ############################################################

        self._increment_role_count(
            state,
            player["role"],
        )

        ############################################################
        # Archetypes
        ############################################################
        #
        # A player increments EVERY archetype he carries, so these
        # counters do not sum to players_bought. That is deliberate:
        # they count role coverage, not bodies. Jadeja fills a
        # middle-order slot, a finisher slot, a finger-spin slot and a
        # bowling-allrounder slot at once, which is exactly why a team
        # pays for him.
        ############################################################

        if self.archetype_tags is not None:
            apply_purchase(
                state,
                self._archetypes_of(player["playerId"]),
            )

    def _apply_retention(
        self,
        player,
    ):
        """
        Retentions are applied before the auction begins.

        Therefore this method intentionally does nothing.
        """
        return
    
    def _apply_unsold(
        self,
        player,
    ):
        """
        Unsold players do not modify team state.
        """
        return

    def _apply_rtm(
        self,
        player,
    ):
        """
        Apply an RTM purchase.

        For now, an RTM buy is treated identically to a normal sale
        for team-state purposes (purse/slot/overseas/role counters).
        RTM-specific valuation modelling (bid_summary bounds) is a
        separate TODO — see _summary_rtm.
        """

        self._apply_sale(player)

    def _apply_player_result(
        self,
        player,
    ):
        """
        Advance the auction state by applying the current player's
        auction outcome.
        """
        status = player["auctionStatus"]
        if status == self.STATUS_SOLD:
            self._apply_sale(player)

        elif status == self.STATUS_RETAINED:
            self._apply_retention(player)

        elif status == self.STATUS_UNSOLD:
            self._apply_unsold(player)

        elif status == self.STATUS_RTM:
            self._apply_rtm(player)

        else:
            raise ValueError(
                f"Unknown auction status: {status}"
            )
        
    def replay(
        self,
    ):
        """
        Replay the auction exactly once.

        Returns
        -------
        dict

            {
                "training": DataFrame,
                "auction_state": DataFrame,
                "team_state": DataFrame,
                "bid_summary": DataFrame,
            }
        """

        ############################################################
        # Reset outputs
        ############################################################

        self.outputs = {
            "training": [],
            "auction_state": [],
            "team_state": [],
            "bid_summary": [],
        }

        ############################################################
        # Initialize auction state
        ############################################################

        self._initialize_team_state()
        self._apply_preauction_events()

        ############################################################
        # Replay
        ############################################################

        for auction_order, (_, player) in enumerate(
            self.player_df.iterrows()
        ):
            self._build_player_training_rows(
                player,
                auction_order,
            )

            self._apply_player_result(
                player,
            )

        ############################################################
        # Post-replay invariants
        #
        # A replay that ends with a team overdrawn, or over the squad
        # or overseas limit, did not describe a real auction -- most
        # often because the roster arrived in an order the engine
        # guessed wrong (see the iloc[::-1] in _normalize_inputs).
        ############################################################

        self._check_final_state()

        ############################################################
        # Convert to DataFrames
        ############################################################

        return {
            key: pd.DataFrame(value)
            for key, value in self.outputs.items()
        }

    def _check_final_state(self):

        self.final_state_violations = []

        for team, state in self.team_state.items():

            if state["remaining_purse"] < 0:
                self.final_state_violations.append(
                    (team, "negative purse", state["remaining_purse"])
                )

            if state["remaining_slots"] < 0:
                self.final_state_violations.append(
                    (team, "over squad size", state["remaining_slots"])
                )

            if state["overseas_bought"] > self.overseas_limit:
                self.final_state_violations.append(
                    (team, "over overseas limit", state["overseas_bought"])
                )

    def quality_report(self):
        """
        Everything the replay had to recover from, as counts.

        Call this after replay().  A healthy auction is all zeros with
        bid_order_source == "recorded".
        """

        report = {
            key: len(value)
            for key, value in self.diagnostics.items()
        }

        report["bid_order_source"] = self.bid_order_source
        report["auction_order_method"] = self.order_decision["method"]
        report["auction_order_column"] = self.order_decision["column"]
        report["auction_order_warning"] = self.order_decision["warning"]
        report["non_monotone_ladders"] = len(self.non_monotone_ladders)
        report["final_state_violations"] = len(
            getattr(self, "final_state_violations", [])
        )
        report["unparseable_prices"] = len(
            getattr(self, "_unparseable_prices", [])
        )

        return report