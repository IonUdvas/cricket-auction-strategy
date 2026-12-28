import numpy as np
import pandas as pd
import pytest

from valuation_model.ceilings import LotAuction
from valuation_model.mock_prices import (
    MockNews, attach_mock_prices, fit_weight, learn_trust, load_mock_prices, move_prices,
    shift_values)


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


# ---- a mock as news about the shared part of the values ------------------

def _frame(mu=(7.0, 6.8, 6.5), tau=1.0, top=20000.0):
    """One lot; every team's limit is its value, up to `top`."""
    f = pd.DataFrame({"auction_year": 2025, "auction_order": 3, "team": list("ABC"), "basePrice": 50.0,
                      "could_bid": True, "predicted_mu": mu, "predicted_mu_effective": mu,
                      "predicted_sigma": 0.5, "predicted_tau": tau})
    curve = np.tile(np.geomspace(50.0, top, 8), (3, 1))
    return f, curve, curve


def _news(mock, trust=(0.0, 0.5)):
    lots = pd.DataFrame({"auction_year": [2025], "auction_order": [3], "mock_price": [mock]})
    return MockNews(lots, {2025: trust})


def _simulated(f, bids, values):
    return LotAuction(f.assign(predicted_tau=0.0), bids, values).price()


def test_news_is_the_textbook_rule_where_price_follows_value():
    z = np.linspace(-5, 5, MockNews.POINTS)
    shift, spread = MockNews.posterior(2.0 + 0.8 * z, 0.8, 3.0, 0.2, 0.6)
    rho = 0.8 ** 2 / (0.8 ** 2 + 0.6 ** 2)
    assert shift == pytest.approx(rho * (3.0 - 0.2 - 2.0), abs=1e-3)
    assert spread == pytest.approx(0.8 * np.sqrt(1 - rho), abs=1e-3)


def test_without_earlier_mocks_the_trust_is_one_half():
    f, bids, values = _frame()
    gap = 1.0
    mock = 50.0 * np.exp(_simulated(f, bids, values) + gap)
    out = _news(mock, (0.0, None))(f, bids, values)
    assert np.allclose(out.predicted_mu_effective - f.predicted_mu_effective, gap / 2, atol=0.05)
    assert np.allclose(out.predicted_mu - f.predicted_mu, gap / 2, atol=0.05)
    assert np.allclose(out.predicted_tau, np.sqrt(0.5), atol=0.02)


def test_a_lot_without_a_mock_is_untouched():
    f, bids, values = _frame()
    f = f.assign(auction_order=4)
    out = _news(900.0)(f, bids, values)
    pd.testing.assert_frame_equal(out[f.columns], f)
    assert (out.mock_shift == 0).all()


def test_a_mock_at_base_says_he_is_worth_little_but_not_how_little():
    f, bids, values = _frame(mu=(4.0, 3.8, 3.5))
    out = _news(50.0, (0.0, 0.1))(f, bids, values)
    assert (out.predicted_mu_effective < f.predicted_mu_effective).all()
    # a price that says exactly how much he is worth leaves less doubt
    clear = _news(800.0, (0.0, 0.1))(f, bids, values)
    assert (out.predicted_tau > 2 * clear.predicted_tau).all()


def test_trust_is_learned_from_earlier_auctions_only():
    lots = pd.DataFrame({"auction_year": [2023, 2023, 2024, 2024, 2025],
                         "mock_price": [200.0, 50.0, 300.0, np.nan, 1e6],
                         "price": [100.0, 100.0, 100.0, 100.0, 1.0]})
    trust = learn_trust(lots, (2023, 2024, 2025))
    assert trust[2023] == (0.0, None)
    assert trust[2024] == pytest.approx((0.0, np.log(2)))
    gaps = np.log([2.0, 0.5, 3.0])
    assert trust[2025] == pytest.approx((0.0, np.sqrt((gaps ** 2).mean())))
    assert learn_trust(lots, (2025,), overshoot=True)[2025] == pytest.approx((gaps.mean(), gaps.std()))


def test_a_mock_above_our_price_never_lowers_the_values():
    f, bids, values = _frame()
    ours = 50.0 * np.exp(_simulated(f, bids, values))
    for times in (1.2, 2.0, 5.0):
        out = _news(times * ours, (0.0, 1.5))(f, bids, values)
        assert (out.predicted_mu_effective > f.predicted_mu_effective).all()
