"""What the silence of a team says (input_creation_2/silent_teams.py)."""

import numpy as np
import pandas as pd

from input_creation_2.silent_teams import relabel_silent_teams


def _frame(price=500.0, status="left", **changes):
    """Winner A, outbid B, silent C (rich) and D (short of the price), and E, who could not bid."""
    f = pd.DataFrame({
        "auction_year": 2024, "playerId": 1, "team": list("ABCDE"), "basePrice": 100.0,
        "auctionPrice": price, "winner": [True, False, False, False, False],
        "observation_type": ["right", "interval", status, status, status],
        "lower": [500.0, 475.0, 0.01, 0.01, 0.01],
        "upper": [2000.0, 525.0, 100.0, 100.0, 510.0],
        "could_bid": [True, True, True, True, False]})
    f.attrs["player_feature_columns"] = ["x"]
    return f.assign(**changes)


def test_a_silent_team_is_bounded_by_the_next_bid():
    f = _frame()
    out = relabel_silent_teams(f)
    assert out["upper"].tolist() == [2000.0, 525.0, 525.0, 525.0, 510.0]     # price + one step, as for B
    assert out["observation_type"].tolist() == ["right", "interval", "left", "left", "left"]
    assert out.attrs == f.attrs and f["upper"][2] == 100.0      # the input is not changed


def test_lots_sold_at_base_and_unsold_lots_keep_their_labels():
    for price in (100.0, np.nan):
        f = _frame(price=price)
        out = relabel_silent_teams(f)
        pd.testing.assert_frame_equal(out[f.columns], f)
