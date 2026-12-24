"""
Tests for the silent-team labels (input_creation_2/silent_teams.py).

Run:  python -m pytest tests/test_silent_teams.py
"""

import numpy as np
import pandas as pd
import pytest

from input_creation_2.silent_teams import could_bid, max_bids, relabel_silent_teams


def _frame(price=500.0, status="left", **changes):
    """Winner A, outbid B, silent C (rich) and D (poor), and E, who could not bid."""
    f = pd.DataFrame({
        "auction_year": 2024, "playerId": 1, "team": list("ABCDE"), "basePrice": 100.0,
        "auctionPrice": price, "winner": [True, False, False, False, False],
        "observation_type": ["right", "interval", status, status, status],
        "lower": [500.0, 475.0, 0.01, 0.01, 0.01],
        "upper": [2000.0, 525.0, 100.0, 100.0, 500.0],
        "remaining_purse": [3000.0, 3000.0, 3000.0, 400.0, 50.0], "players_bought": 17})
    f.attrs["player_feature_columns"] = ["x"]
    return f.assign(**changes)


def test_a_silent_team_is_bounded_by_the_sale_price():
    f = _frame()
    out = relabel_silent_teams(f)
    assert out["upper"].tolist() == [2000.0, 525.0, 500.0, 100.0, 500.0]
    assert out["observation_type"].tolist() == ["right", "interval", "left", "unknown", "left"]
    assert out["could_bid"].tolist() == [True, True, True, True, False]
    assert out.attrs == f.attrs and f["upper"][2] == 100.0      # the input is not changed


def test_lots_sold_at_base_and_unsold_lots_keep_their_labels():
    for price in (100.0, np.nan):
        f = _frame(price=price)
        out = relabel_silent_teams(f)
        pd.testing.assert_frame_equal(out[f.columns], f)


def test_the_reserve_counts_towards_what_a_team_could_pay():
    f = _frame(players_bought=13)            # four more minimum slots at 100 each
    assert max_bids(f, 18).tolist() == [2600.0, 2600.0, 2600.0, 0.0, -350.0]
    f.loc[2, "remaining_purse"] = 850.0      # 850 - 400 < 500
    assert relabel_silent_teams(f)["observation_type"][2] == "unknown"
    assert relabel_silent_teams(f, min_squad_size=None)["upper"][2] == 500.0


def test_could_bid_is_read_when_the_build_has_it():
    f = _frame(could_bid=[True, True, False, True, True], upper=100.0)
    assert could_bid(f).tolist() == [True, True, False, True, True]
    assert relabel_silent_teams(f)["upper"][2] == 100.0


def test_modes():
    f = _frame()
    assert relabel_silent_teams(f, "base_price") is f
    with pytest.raises(ValueError):
        relabel_silent_teams(f, "price")
