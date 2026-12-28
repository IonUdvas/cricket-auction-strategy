import numpy as np
import pandas as pd
import pytest

from valuation_model.market_update import average_runs, main, update_values

TEAMS = list("ABCDE")


def _teams(purse=5000.0, runs=(0, 1), base=100.0):
    """Two runs, two lots, five teams whose limit is 80% of their value."""
    rows = []
    for run in runs:
        for lot in (1, 2):
            for k, team in enumerate(TEAMS):
                price = np.geomspace(base, purse, 8)
                rows.append({"auction_year": 2025, "auction_order": lot, "team": team, "run": run,
                             "basePrice": base, "predicted_mu_effective": np.log(150.0 + 20 * k) + 0.05 * run,
                             "predicted_sigma": 0.4, "predicted_tau": 0.3,
                             **{f"price_{j}": price[j] for j in range(8)},
                             **{f"worth_{j}": price[j] / 0.8 for j in range(8)}})
    return pd.DataFrame(rows)


def _update(final, **kw):
    prices = pd.DataFrame({"auction_year": 2025, "auction_order": [1, 2], "final_price": final})
    return update_values(_teams(**kw), prices)


def test_the_simulated_auction_gives_the_final_price():
    lots, teams = _update([900.0, 110.0])
    assert np.allclose(lots.price_after, [900.0, 110.0], rtol=1e-6)
    assert list(lots.note) == ["raised", "lowered"]
    assert (lots.final_price == [900.0, 110.0]).all()
    # one factor for every team and run, and limits that follow the curves
    factor = teams.value_after / teams.value
    assert np.allclose(factor, np.where(teams.auction_order == 1, *lots.factor))
    up = teams[teams.auction_order == 1]
    assert np.allclose(up.limit_after, 0.8 * up.value_after)


def test_the_buyers_limit_is_never_below_the_price():
    lots, _ = _update([900.0, 110.0])
    assert (lots.buyer_limit >= lots.simulated_price - 1e-9).all()
    assert (lots.buyer_limit_after >= lots.price_after - 1e-9).all()


def test_a_final_price_at_base_leaves_the_values_alone():
    lots, teams = _update([100.0, 100.0])
    assert (lots.simulated_price > 100.0).all()
    assert (lots["shift"] == 0).all() and set(lots.note) == {"at base"}
    assert np.allclose(teams.value_after, teams.value)


def test_a_price_nobody_can_pay_is_said_to_be_out_of_reach():
    lots, teams = _update([900.0, 900.0], purse=500.0)
    assert set(lots.note) == {"out of reach"}
    assert np.allclose(lots.price_after, 500.0, rtol=0.01)
    assert (teams.limit_after <= 500.0 + 1e-6).all()


def test_teams_that_cannot_bid_have_a_value_but_no_limit():
    t = _teams()
    out = (t.team == "E")
    t.loc[out, [c for c in t if c.startswith(("price_", "worth_"))]] = np.nan
    prices = pd.DataFrame({"auction_year": [2025], "auction_order": [1], "final_price": [600.0]})
    lots, teams = update_values(t, prices)
    assert lots.price_after[0] == pytest.approx(600.0, rel=1e-6)
    assert teams.limit_after[out].isna().all()
    assert teams.value_after[out & (teams.auction_order == 1)].notna().all()
    assert len(average_runs(teams)) == 10


def test_the_files_of_the_notebook(tmp_path):
    t = _teams().assign(playerId=7, playerName="X", auctionPrice=500.0)
    t["value_lakh"] = np.exp(t.predicted_mu_effective)
    for run, g in t.groupby("run"):
        g.drop(columns=["run", "predicted_mu_effective"]).to_csv(
            tmp_path / f"team_values_and_limits{'' if run == 0 else '_run2'}.csv", index=False)
    pd.DataFrame({"auction_year": 2025, "auction_order": [1, 2], "final_with_mocks": [700.0, 100.0]}
                 ).to_csv(tmp_path / "final_prices.csv", index=False)
    main(str(tmp_path))
    lots = pd.read_csv(tmp_path / "market_update.csv")
    assert lots.price_after[0] == pytest.approx(700.0, rel=1e-3) and lots.note[1] == "at base"
    assert len(pd.read_csv(tmp_path / "team_values_updated.csv")) == 10
