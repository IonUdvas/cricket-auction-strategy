"""The order in which the players were called, worked out from the times and the bids in the files."""

import pandas as pd
import pytest

import input_creation_2.auction_order as AO

# A buys player 1 for 90 of its 100 and bid 50 on player 2, so player 2 was called first.
LOTS = pd.DataFrame({"playerId": [1, 2], "playsForTeam": ["A", "B"],
                     "auctionPrice": [90.0, 60.0], "auctionStatus": ["SOLD", "SOLD"],
                     "playerName": ["p1", "p2"]})
LADDER = pd.DataFrame({"playerId": [1, 2, 2], "Team": ["A", "A", "B"],
                       "BidAmount": [90.0, 50.0, 60.0]})


def test_the_bids_tell_the_direction():
    assert AO._bid_infeasibility(LOTS, LADDER, 100) == 40.0
    assert AO._bid_infeasibility(LOTS.iloc[::-1].reset_index(drop=True), LADDER, 100) == 0.0


def test_players_are_called_in_the_order_of_their_times():
    late, early = 1_732_443_600, 1_732_440_000
    ordered, decision = AO.resolve_auction_order(LOTS.assign(updatedTime=[late, early]), 100, LADDER, verbose=False)
    assert list(ordered["playerId"]) == [2, 1]
    assert decision["method"] == "recorded times" and decision["warning"] is None
    text = LOTS.assign(updatedTime=["2024-11-24 11:00", "2024-11-24 10:00"])
    assert list(AO.resolve_auction_order(text, 100, LADDER, verbose=False)[0]["playerId"]) == [2, 1]


def test_without_times_the_order_is_unknown():
    for lots in (LOTS, LOTS.assign(updatedTime=1_732_440_000)):
        with pytest.raises(ValueError):
            AO.resolve_auction_order(lots, 100, LADDER, verbose=False)


def test_listed_players_who_were_never_called_are_not_lots():
    # 3 and 4 carry the list's stamp; 5 opened the auction unsold; 6 is a stale stamp.
    t0 = 1_732_440_000
    lots = pd.DataFrame({
        "playerId": [1, 2, 3, 4, 5, 6], "playsForTeam": ["A", "B", None, None, None, "B"],
        "auctionPrice": [90.0, 60.0, None, None, None, 1.0],
        "auctionStatus": ["SOLD", "SOLD", "UNSOLD", "UNSOLD", "UNSOLD", "SOLD"],
        "updatedTime": [t0 + 7200, t0, t0 - 20000, t0 - 30000, t0 - 600, t0 + 10 ** 7]})
    ladder = pd.concat([LADDER, pd.DataFrame({"playerId": [6], "Team": ["B"], "BidAmount": [1.0]})])
    ordered, decision = AO.resolve_auction_order(lots, 100, verbose=False, bid_df=ladder)
    assert [p for p in ordered["playerId"] if p != 6] == [5, 2, 1]
    # a lot number is not a time
    assert not AO.uncalled_players(lots, ladder, [3, 4, 1, 2, 5, 6]).any()


def test_rows_edited_after_the_auction_are_placed_by_their_bids():
    # 40 lots a minute apart; A buys lot 20 for 90 of its 100, and lot 101 is
    # stamped the next morning although A had bid 50 on it.
    t0 = 1_732_440_000
    n = 40
    lots = pd.DataFrame({"playerId": range(n), "playerName": "x", "playsForTeam": "C",
                         "auctionPrice": 1.0, "auctionStatus": "SOLD",
                         "updatedTime": [t0 + 60 * i for i in range(n)]})
    lots.loc[20, ["playsForTeam", "auctionPrice"]] = ["A", 90.0]
    late = pd.DataFrame({"playerId": [101], "playerName": ["star"], "playsForTeam": ["B"],
                         "auctionPrice": [60.0], "auctionStatus": ["SOLD"], "updatedTime": [t0 + 15 * 3600]})
    lots = pd.concat([lots, late], ignore_index=True)
    ladder = pd.DataFrame({"playerId": [5, 20, 101, 101], "Team": ["A", "A", "A", "B"],
                           "BidAmount": [100.0, 90.0, 50.0, 60.0]})
    assert AO._late_edits(lots["updatedTime"]).tolist() == [False] * n + [True]
    ordered, decision = AO.resolve_auction_order(lots, 100, verbose=False, bid_df=ladder)
    ids = list(ordered["playerId"])
    assert ids.index(101) == ids.index(20) - 1          # as late as A could still pay
    assert [i for i in ids if i != 101] == list(range(n))   # nobody else moves
    assert decision["bid_infeasibility"] == 0


def test_preauction_spend_is_charged_up_front_including_drafted():
    lots = pd.DataFrame({
        "playerId": [1, 7], "playsForTeam": ["A", "A"],
        "auctionPrice": [50.0, 60.0], "auctionStatus": ["SOLD", "DRAFTED"]})
    ladder = pd.DataFrame({"playerId": [1], "Team": ["A"], "BidAmount": [50.0]})
    # A drafted 60 of 100 before the auction, so its bid of 50 is short by 10,
    # even though the drafted row sits after the lot in the file.
    assert AO._bid_infeasibility(lots, ladder, 100) == 10.0
    assert AO.DEFAULT_MAX_REPAIRS >= 20
