import numpy as np
import pandas as pd
import pytest

from valuation_model.mock_prices import (
    attach_mock_prices, fit_weight, load_mock_prices, move_prices, shift_values)


def _rows():
    return pd.DataFrame({
        "auction_year": [2025, 2025, 2025, 2025],
        "player": ["Rishabh Pant", "rishabh  pant", "Jake Fraser-McGurk", "Steve Smith"],
        "mock_price_lakh": [3200.0, 800.0, 200.0, np.nan],
        "run_by": ["a", "b", "a", "a"]})


def test_missing_mock_leaves_the_price_unchanged():
    lots = pd.DataFrame({"auction_year": [2025, 2025, 2024],
                         "playerName": ["Rishabh Pant ", "Nobody", "Rishabh Pant"]})
    lots = attach_mock_prices(lots, load_mock_prices(_rows()))
    ours = np.array([400.0, 123.4, 77.0])
    new = move_prices(ours, lots.mock_price, 0.5)
    # mocks 3200 and 800 average to 1600; halfway from 400 is 800
    assert new[0] == pytest.approx(800.0)
    assert (new[1:] == ours[1:]).all()


def test_runs_without_any_mocks():
    lots = attach_mock_prices(pd.DataFrame({"auction_year": [2022], "playerName": ["X"]}))
    assert move_prices([50.0], lots.mock_price, 0.9)[0] == 50.0
    assert fit_weight([50.0], lots.mock_price, [80.0]) == 0.5


def test_weight_is_the_best_on_a_grid():
    rng = np.random.default_rng(0)
    ours, mock = np.exp(rng.normal(5, 1, 60)), np.exp(rng.normal(6, 1, 60))
    real = move_prices(ours, mock, 0.37) * np.exp(rng.normal(0, 0.3, 60))
    loss = lambda w: np.abs(np.log(move_prices(ours, mock, w) / real)).sum()
    w = fit_weight(ours, mock, real)
    assert loss(w) <= min(loss(v) for v in np.linspace(0, 1, 501)) + 1e-9


def test_values_move_together_and_only_for_that_lot():
    p = pd.DataFrame({"auction_year": 2025, "auction_order": [1, 1, 2, 2],
                      "predicted_mu_effective": [5.0, 6.0, 4.0, 3.0]})
    out = shift_values(p, pd.DataFrame({"auction_year": [2025], "auction_order": [1],
                                        "step": [0.7]}))
    assert np.allclose(out.predicted_mu_effective, [5.7, 6.7, 4.0, 3.0])


def test_the_same_mock_listing_a_player_twice_is_refused():
    rows = _rows().assign(run_by="a")
    with pytest.raises(ValueError):
        load_mock_prices(rows)
