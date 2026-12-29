"""The tables of the notebook, on small made-up auctions with answers worked out by hand."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src import auction_model_explain as explain, auction_model_report as report, price_only


def players(**columns):
    n = len(columns["base"])
    d = pd.DataFrame({"auction_year": 2026, "auction_order": np.arange(1, n + 1), "player": [f"Player {c}" for c in "ABCDEFGH"[:n]], **columns})
    return d.assign(paid=d["paid"].astype(float))


def test_the_forecast_is_the_likeliest_of_the_three_outcomes():
    p = players(base=[100.0] * 4, paid=[np.nan, 100.0, 300.0, 100.0], chance_sold=[0.3, 0.9, 0.9, 0.55], chance_war=[0.5, 0.2, 0.8, 0.45])
    real, ours = report.outcome(p)
    assert real.tolist() == [0, 1, 2, 1]
    assert ours.tolist() == [0, 1, 2, 0]               # the last one: unsold 0.45, base price 0.30, war 0.25
    table = report.confusion(p).loc[2026]
    assert table.loc["base price"].tolist() == [1, 1, 0] and table.to_numpy().sum() == 4


def test_following_the_mocks_leaves_everyone_they_did_not_sell_unsold():
    p = players(base=[100.0, 100.0, 50.0, 50.0], paid=[400.0, 200.0, 50.0, np.nan], chance_sold=0.5, chance_war=0.5, typical=1.0, expected=1.0)
    mocks = pd.DataFrame({"auction_year": 2026, "player": ["Player A", "Player A", "Player B", "Player C"], "run_by": ["x", "y", "x", "x"], "mock_price_lakh": [200.0, 800.0, np.nan, 50.0]})
    q = report.follow_mocks(p, mocks)
    assert np.allclose(q["typical"], [400, 100, 50, 50]) and q["chance_sold"].tolist() == [1, 0, 1, 0]
    assert report.outcome(q)[1].tolist() == [2, 0, 1, 0]
    assert len(report.follow_mocks(p.assign(auction_year=2025), mocks)) == 0


def test_simulated_auctions_next_to_the_real_one():
    p = players(base=[100.0, 100.0], paid=[400.0, np.nan], chance_sold=1.0, chance_war=0.5, real_hands=[3, 0])
    samples = {(2026, 1): (100.0, np.log([2.0, 1.0]), np.array([2, 0])), (2026, 2): (100.0, np.array([np.nan, 0.0]), np.array([0, 0]))}
    t = report.looks_real(p, samples)[2026]
    assert t.loc["players unsold", ["simulated", "real"]].tolist() == [0.5, 1]
    assert t.loc["players in a war", ["simulated", "real"]].tolist() == [0.5, 1]
    assert t.loc["money spent", ["simulated", "real"]].tolist() == [2.0, 4.0]


def test_the_difference_of_two_forecasts_is_on_the_same_players():
    p = players(base=[50.0] * 6, paid=[100.0, 200.0, 400.0, 800.0, 50.0, np.nan], typical=[100.0, 200.0, 400.0, 800.0, 50.0, 50.0], expected=[1.0, 2, 3, 4, 0.5, 9], range_error=0.0)
    q = p.assign(typical=p["typical"] * 2, range_error=0.5).iloc[::-1]
    d = report.difference(p, q, {"2026": [2026]}, draws=40)
    assert np.isclose(d.loc[("2026", "price error"), "difference"], -np.log(2)) and np.isclose(d.loc[("2026", "range error"), "high"], -0.5)
    assert np.isclose(d.loc[("2026", "Spearman"), "difference"], 0)


def made_up(rows=60):
    """A 'network' whose value is a known sum, with one lot per five rows."""
    rng = np.random.default_rng(0)
    x, team = rng.normal(size=(rows, 3)), np.tile(np.arange(5), rows // 5)
    x[:, 1] = np.repeat(x[::5, 1], 5)
    weight = np.array([0.0, 2.0, 0.5])
    return SimpleNamespace(x=x, team=team, roles=["opener"], columns=["opener", "ctx_basePrice", "focus_team_needed_max"], lot=np.repeat(np.arange(rows // 5), 5),
                           rows=pd.DataFrame({"team": team}), value=lambda x_=None, t=None: (x if x_ is None else x_) @ weight + 0.1 * (team if t is None else t))


def test_the_parts_of_a_value_add_up_and_go_to_the_right_ideas():
    n = made_up()
    part, start = explain.shapley(n, times=20)
    assert np.allclose(part.sum(axis=1) + start, n.value())
    assert np.allclose(part["Roles and style"], 0)
    shares = explain.drivers({(2026, 0): part}, {(2026, 0): n})
    assert shares["level", 2026].idxmax() == "Base price and last salary"
    assert shares["between teams", 2026].idxmax() == "The team's needs and squad"


def test_every_input_has_an_idea():
    ideas = {explain.group_of(c) for c in ("bat_average", "recent_bat_average", "ipl_matches", "age", "venue_bat_fit_home", "last_salary", "opener_needed", "overseas_used",
                                           "remaining_slots", "worth_scarcity", "focus_demand_max", "remaining_batters", "finisher_scarcity", "players_remaining")}
    assert len(ideas) == 9
    assert explain.group_of("worth_scarcity") == explain.group_of("focus_scarcity_max") == explain.group_of("remaining_batters") == "Scarcity and demand"
    assert explain.group_of("remaining_slots") == explain.group_of("needed_total") == "The team's needs and squad"


def test_teams_with_the_same_taste_are_alike():
    rng, lots = np.random.default_rng(0), 40
    taste, level = rng.normal(size=lots), 5 * rng.normal(size=lots)
    values = {"A": taste, "B": taste + 0.1 * rng.normal(size=lots), "C": -taste, "D": rng.normal(size=lots)}
    t = pd.concat([pd.DataFrame({"auction_year": 2026, "auction_order": range(lots), "team": k, "value_middle": v + level}) for k, v in values.items()])
    s = explain.similarity(t)
    assert s.loc["A", "B"] > 0.9 and s.loc["A", "C"] < -0.5


def test_the_price_only_network_sees_no_team_and_no_auction():
    rng, n = np.random.default_rng(0), 60
    frame = pd.DataFrame({"auction_year": np.repeat([2020, 2021, 2022], n // 3), "auction_order": np.tile(np.arange(n // 3), 3), "playerName": "x", "basePrice": 50.0, "ctx_basePrice": 50.0,
                          "bat_average": rng.normal(30, 5, n), "opener": rng.integers(0, 2, n).astype(float), "venue_bat_fit_home": rng.normal(size=n), "focus_scarcity_max": rng.normal(size=n)})
    frame["auctionPrice"] = 50 * np.exp(np.maximum(0, (frame["bat_average"] - 28) / 5))
    frame.attrs = {"player_feature_columns": ["bat_average", "ctx_basePrice", "venue_bat_fit_home"], "role_columns": ["opener"], "team_state_columns": [], "auction_state_columns": ["focus_scarcity_max"]}
    assert price_only.inputs_of(frame) == (["bat_average", "ctx_basePrice"], ["opener"])
    before, now = frame[frame["auction_year"] < 2022].copy(), frame[frame["auction_year"] == 2022].reset_index(drop=True)
    before.attrs = now.attrs = frame.attrs
    p, steps, _ = price_only.forecast(before, now, runs=1)
    other = now.assign(focus_scarcity_max=9.0, venue_bat_fit_home=9.0, auctionPrice=now["auctionPrice"].to_numpy()[::-1]); other.attrs = frame.attrs
    assert np.allclose(p["typical"], price_only.forecast(before, other, runs=1)[0]["typical"])        # neither the price of this auction nor its state matters
    assert (p["typical"] >= p["base"]).all() and p["expected"].corr(p["paid"], method="spearman") > 0.5


def test_a_limit_is_averaged_over_the_runs_that_have_one():
    """A run in which the team would not pay the base price must not wipe out the others."""
    log, none = np.log, -np.inf
    rows = pd.DataFrame({"team": ["A", "A", "B", "B"], "average player": log(100.0), "value": log([300.0, 200.0, 150.0, 150.0]),
                         "limit": [log(250.0), none, none, none], "limit in a war": [log(400.0), none, none, none], "base price": log(200.0)})
    d = explain._over_runs(rows, top=2)
    assert list(d.columns) == ["A", "B"]
    assert d.loc[explain.PAYS].tolist() == [1, 0]
    assert d.loc["limit", "A"] == pytest.approx(2.5) and d.loc["limit in a war", "A"] == pytest.approx(4.0)
    assert np.isnan(d.loc["limit", "B"])
