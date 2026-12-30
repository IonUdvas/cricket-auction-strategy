"""Prices from mock auctions (valuation_model/mock_prices.py)."""

import numpy as np
import pandas as pd
import pytest

from valuation_model.mock_prices import attach_mock_prices, load_mock_prices

MOCKS = pd.DataFrame({"auction_year": 2025, "player": ["Rishabh Pant", "rishabh  pant", "Jake Fraser-McGurk", "Steve Smith"],
                      "mock_price_lakh": [3200.0, 800.0, 200.0, np.nan], "run_by": ["a", "b", "a", "a"]})


def test_several_mocks_of_a_player_are_averaged_in_logs():
    lots = pd.DataFrame({"auction_year": [2025, 2025, 2024, 2025], "playerName": ["Rishabh Pant ", "Nobody", "Rishabh Pant", "Steve Smith"]})
    got = attach_mock_prices(lots, load_mock_prices(MOCKS))["mock_price"]
    assert got[0] == pytest.approx(1600.0) and got[1:].isna().all()      # other auctions and players no mock sold have none


def test_the_same_mock_listing_a_player_twice_is_refused():
    with pytest.raises(ValueError):
        load_mock_prices(MOCKS.assign(run_by="a"))
