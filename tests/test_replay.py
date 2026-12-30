"""The replay of an auction: what the bids of each team say, and the state it was in."""

import numpy as np
import pandas as pd
import pytest

from input_creation_2 import auction_replay_engine as eng, bid_increments as steps
from input_creation_2.archetypes import ARCHETYPES
from input_creation_2.money import parse_money
from tests.toy import INCREMENTS, bids, players, replay, row, tight_purses, two_sales


def interval(rows, player, team):
    r = row(rows, player, team)
    return r["observation_type"], r["lower"], r["upper"]


# ---- the files ------------------------------------------------------------

def test_money():
    assert 9.2 * 100 != 920.0                              # the reason for the rounding
    assert parse_money("9.20 Cr") == 920.0 and parse_money("20.75 Cr") == 2075.0 and parse_money("30 L") == 30.0
    assert parse_money(919.9999999999999) == 920.0 and parse_money("--") is None


def test_flags():
    assert all(eng._flag_is_true(v) for v in (True, "True", 1))
    assert not any(eng._flag_is_true(v) for v in (np.nan, "", False, "false"))


def test_bid_steps():
    assert [steps.increment_for(INCREMENTS, 2025, p) for p in (30, 100, 499.99, 2700)] == [5, 10, 20, 25]      # a band holds its start
    assert np.isnan(steps.increment_for(INCREMENTS, 2019, 30))
    with pytest.raises(KeyError):
        steps.increment_fn(INCREMENTS, 2019)


@pytest.mark.parametrize("start,problem", [(120, "gap"), (90, "overlap")])
def test_bid_steps_with_a_hole_are_refused(start, problem):
    table = INCREMENTS.copy()
    table.loc[1, "from_lakh"] = start
    with pytest.raises(ValueError, match=problem):
        steps.validate_increment_table(table)
    with pytest.raises(ValueError, match="missing"):
        steps.validate_increment_table(INCREMENTS.drop(columns="increment_lakh"))


# ---- what the bids say ----------------------------------------------------

def test_an_outbid_team_declined_the_next_step():
    engine, rows = replay(*two_sales())
    assert interval(rows, 1, "MI") == ("interval", 30.0, 40.0)     # the price went to 35 past its last bid: it declined 40
    assert interval(rows, 2, "MI") == ("interval", 50.0, 65.0)
    assert not engine.special_cases["dropped_bad_interval"]


def test_a_buyer_is_worth_at_least_the_price_and_at_most_what_it_could_pay():
    _, rows = replay(*two_sales())
    assert interval(rows, 1, "CSK") == ("right", 35.0, 1000.0) and interval(rows, 2, "RCB") == ("right", 60.0, 1000.0)
    _, rows = replay(*two_sales(), min_squad_size=3)
    assert interval(rows, 1, "CSK") == ("right", 35.0, 960.0)      # two more places at the lowest base price


def test_a_silent_team_is_below_the_base_price():
    _, rows = replay(*two_sales())
    assert interval(rows, 1, "RCB") == ("left", 0.01, 20.0) and row(rows, 1, "RCB")["could_bid"]


def test_an_equal_amount_is_not_a_higher_bid():
    roster = players({"playerId": 1, "basePrice": 200, "auctionPrice": 2700, "playsForTeam": "LSG"})
    _, rows = replay(roster, bids((1, "DC", 2075, 1), (1, "LSG", 2075, 2), (1, "LSG", 2700, 3)), purse=12000)
    assert interval(rows, 1, "DC") == ("interval", 2075.0, 2725.0)


def test_a_right_to_match_leaves_the_top_bidder_open():
    roster = players({"playerId": 1, "basePrice": 20, "auctionPrice": 60, "playsForTeam": "MI", "auctionStatus": "RTM"},
                     {"playerId": 2, "basePrice": 20, "auctionPrice": 20, "playsForTeam": "CSK"})
    _, rows = replay(roster, bids((1, "RCB", 40, 1), (1, "CSK", 60, 2), (2, "CSK", 20, 1)))
    assert interval(rows, 1, "MI")[:2] == ("right", 60.0) and row(rows, 1, "MI")["winner"]
    assert interval(rows, 1, "CSK")[:2] == ("right", 60.0) and not row(rows, 1, "CSK")["winner"]
    assert interval(rows, 1, "RCB")[:2] == ("interval", 40.0)


# ---- money and places -----------------------------------------------------

def test_the_most_a_team_can_pay_keeps_the_lowest_base_price_for_every_open_place():
    engine, _ = replay(*tight_purses(), purse=100, min_squad_size=3)
    assert engine.reserve == 20.0
    assert engine.max_bid("MI") == 0.0                             # 20 left, one more place to keep money for
    assert engine.max_bid("CSK") == 60.0                           # 100 - 2 x 20
    engine, _ = replay(*tight_purses(), purse=100)
    assert engine.max_bid("CSK") == 100.0                          # without a minimum squad it is the purse


def test_a_team_that_ran_out_of_money_is_worth_at_least_its_last_bid():
    _, rows = replay(*tight_purses(), purse=100)
    assert interval(rows, 1, "CSK") == ("interval", 20.0, 85.0)
    engine, rows = replay(*tight_purses(), purse=100, min_squad_size=3)
    assert interval(rows, 1, "CSK") == ("right", 20.0, 60.0)       # it could not have paid 85
    assert len(engine.special_cases["outbid_at_purse_limit"]) == 1


def test_a_team_that_could_not_bid_says_nothing():
    engine, rows = replay(*tight_purses(), purse=100, min_squad_size=3)
    silent = row(rows, 2, "CSK")                                   # base price 70, and it can pay 60
    assert silent["observation_type"] == "unknown" and np.isnan(silent["lower"]) and not silent["could_bid"]
    assert (2, "P2", "CSK") in engine.special_cases["ineligible_never_bidder"]
    assert "could_bid" not in rows.attrs["team_state_columns"] + rows.attrs["auction_state_columns"]


@pytest.mark.parametrize("abroad", [True, False])
def test_overseas_places_count_for_overseas_players_only(abroad):
    roster = players({"playerId": 9, "basePrice": 20, "auctionPrice": 20, "playsForTeam": "MI", "auctionStatus": "RETAINED", "isPlayerOverseas": True},
                     {"playerId": 1, "basePrice": 20, "auctionPrice": 40, "playsForTeam": "CSK", "isPlayerOverseas": abroad})
    _, rows = replay(roster, bids((1, "CSK", 40, 1)), overseas_limit=1)
    assert row(rows, 1, "MI")["could_bid"] == (not abroad)


def test_a_purse_too_small_for_the_price_is_counted_and_gets_a_finite_end():
    engine, rows = replay(*tight_purses(), purse=70)
    assert interval(rows, 1, "MI") == ("right", 80.0, 160.0)
    assert engine.special_cases["winner_over_max_bid"] and engine.special_cases["winner_upper_fallback"]
    assert ("MI", "negative purse") in engine.quality_report()["problems"]


def test_a_blank_overseas_flag_is_not_overseas():
    roster, ladder = two_sales()
    roster["isPlayerOverseas"] = [np.nan, True]
    engine, _ = replay(roster, ladder)
    assert engine.team_state["CSK"]["overseas_bought"] == 0 and engine.team_state["RCB"]["overseas_bought"] == 1
    assert len(engine.special_cases["overseas_flag_blank"]) == 1


def test_an_indian_player_listed_by_country_of_birth_is_not_overseas():
    roster = players({"playerId": 12636, "basePrice": 20, "auctionPrice": 20, "playsForTeam": "SRH", "isPlayerOverseas": True})
    assert replay(roster, bids((12636, "SRH", 20, 1)))[0].team_state["SRH"]["overseas_bought"] == 0


def test_kept_players_cost_money_and_give_no_rows():
    roster = players({"playerId": 9, "basePrice": "2 Cr", "auctionPrice": "18 Cr", "auctionStatus": "RETAINED", "playsForTeam": "MI"},
                     {"playerId": 1, "basePrice": "20 Lakh", "auctionPrice": "35 Lakh", "playsForTeam": "CSK"})
    engine, rows = replay(roster, bids((1, "MI", "20 Lakh", 1), (1, "CSK", "35 Lakh", 2)), purse=12000)
    assert 9 not in set(rows["playerId"])
    assert row(rows, 1, "MI")["remaining_purse"] == 12000 - 1800 and engine.team_state["CSK"]["remaining_purse"] == 12000 - 35


# ---- roles ----------------------------------------------------------------

def test_a_player_counts_in_every_role_he_has():
    roster = players({"playerId": 1, "basePrice": 20, "auctionPrice": 20, "playsForTeam": "MI"},
                     {"playerId": 2, "basePrice": 20, "auctionPrice": 40, "playsForTeam": "CSK", "role": "BOWLER"})
    ladder = bids((1, "MI", 20, 1), (2, "MI", 20, 1), (2, "CSK", 40, 2))
    _, rows = replay(roster, ladder, tags={1: ("opener", "top_order"), 2: ("pace", "RA")})
    first = rows.loc[rows["auction_order"] == 1, "playerId"].iloc[0]
    second = rows[(rows["auction_order"] == 2)]
    buyer = second[second["players_bought"] == 1].iloc[0]
    assert sum(buyer[f"{a}_bought"] for a in ARCHETYPES) == 2       # one player, two roles
    assert buyer["batters_bought"] + buyer["bowlers_bought"] == 1
    before = rows[rows["auction_order"] == 1].iloc[0]
    assert before["players_remaining"] == 2 and before["opener_remaining"] == 1 and first in (1, 2)
    _, other = replay(roster, ladder)                              # the roles never change what the bids say
    labels = ["playerId", "team", "lower", "upper", "observation_type", "winner"]
    pd.testing.assert_frame_equal(rows[labels], other[labels])
