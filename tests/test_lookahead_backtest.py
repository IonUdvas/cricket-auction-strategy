"""
Tests for the decision and market tests of the lookahead
(valuation_model/lookahead_backtest.py) and attach_replay_state.

Run:  python -m pytest tests/test_lookahead_backtest.py
"""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy.optimize")

from test_lookahead import TEAMS, _edition, _tag_table

from valuation_model.lookahead import LookaheadParams, ROLES
from valuation_model.lookahead_backtest import (
    default_increment,
    eligible_rows,
    follow_policy,
    market_metrics,
    market_sim,
    price_metrics,
    policy_table,
)
from valuation_model.lookahead_replay import attach_replay_state, run_lookahead
from valuation_model.war_model import fit_war_model


def _market_frame(n_lots=12, seed=21):
    """_edition plus the columns the market simulation reads."""
    f = _edition(n_lots=n_lots, seed=seed)
    f["upper_bid"] = np.where(f["winner"], f["remaining_purse"], f["basePrice"])
    f["observation_type"] = np.where(f["winner"], "interval", "left")
    return f


def test_actual_policy_reproduces_the_recorded_purchases():
    frame = _edition(n_lots=12, seed=20)
    tags = _tag_table(12, seed=20)
    for team in TEAMS:
        lots, s = follow_policy(frame, tags, team, "actual")
        mine = frame[(frame["team"] == team) & frame["winner"]]
        assert s["bought"] == len(mine)
        assert s["spend"] == pytest.approx(mine["auctionPrice"].sum())
        assert set(lots.loc[lots["won"], "playerId"]) == set(mine["playerId"])


def test_value_policy_never_pays_above_value_and_beats_the_winner_by_a_step():
    frame = _edition(n_lots=12, seed=22)
    tags = _tag_table(12, seed=22)
    for team in TEAMS:
        lots, s = follow_policy(frame, tags, team, "value")
        won = lots[lots["won"]]
        assert (won["paid"] <= won["value"] + 1e-6).all()
        other = won[won["sold"] & (won["winner"] != team)]
        assert np.allclose(other["paid"],
                           other["price"] + other["price"].map(default_increment))
        assert s["purse_left"] == pytest.approx(
            frame[frame["team"] == team].sort_values("auction_order")
                 ["remaining_purse"].iloc[0] - s["spend"])


def test_policy_state_follows_its_own_purchases():
    frame = _edition(n_lots=12, seed=23)
    tags = _tag_table(12, seed=23)
    lots, s = follow_policy(frame, tags, "A", "lookahead", price_draws=32)
    assert s["bought"] == int(lots["won"].sum())
    assert s["role_slots_short_end"] <= s["role_slots_short_start"] + 1e-9
    assert (lots.loc[~lots["eligible"], "won"] == False).all()  # noqa: E712
    assert {"objective", "war_spend", "needed_bought", "value_per_lakh"} <= set(s)


def test_decisions_read_nothing_from_later_lots():
    frame = _edition(n_lots=12, seed=24)
    tags = _tag_table(12, seed=24)
    wm = fit_war_model({y: _edition(n_lots=40, seed=y).assign(auction_year=y)
                        for y in (2021, 2022, 2023)}, _tag_table(40, seed=0), l2=5.0)
    kw = dict(params=LookaheadParams(bench_factor=0.5), war_model=wm)
    before, _ = follow_policy(frame, tags, "B", "lookahead", **kw)
    later = frame["auction_order"] > 6
    noisy = frame.copy()
    rng = np.random.default_rng(5)
    noisy.loc[later, "auctionPrice"] = rng.uniform(1, 5000, later.sum())
    noisy.loc[later, "auctionStatus"] = "sold"
    noisy.loc[later, "remaining_purse"] = rng.uniform(1, 9000, later.sum())
    for a in ROLES:
        noisy.loc[later, f"{a}_needed"] = rng.integers(0, 3, later.sum())
    after, _ = follow_policy(noisy, tags, "B", "lookahead", **kw)
    cols = ["ceiling", "won", "paid"]
    early = before["auction_order"] <= 6
    pd.testing.assert_frame_equal(before.loc[early, cols], after.loc[early, cols])


def test_policy_table_covers_every_team_and_policy():
    frame = _edition(n_lots=10, seed=25)
    t, lots = policy_table(frame, _tag_table(10, seed=25), price_draws=16)
    assert len(t) == len(TEAMS) * 3
    assert set(t["policy"]) == {"actual", "value", "lookahead"}
    assert len(lots) == 10 * len(TEAMS) * 3
    with pytest.raises(ValueError):
        follow_policy(frame, _tag_table(10, seed=25), "A", "greedy")


def test_market_sim_with_a_neutral_lookahead_matches_the_network():
    frame = _market_frame()
    look = run_lookahead(frame, _tag_table(12, seed=21), price_draws=16)
    neutral = look.assign(reservation=look["value"], eligible=True)
    a = market_sim(frame, n_draws=500)
    b = market_sim(frame, neutral, n_draws=500)
    pd.testing.assert_frame_equal(a, b)
    m = market_metrics(a)
    assert {"MdAPE", "contested_auc", "buyer_top3", "spearman"} <= set(m)


def test_market_sim_war_estimate_is_the_contested_draws_median():
    frame = _market_frame(seed=28)
    s = market_sim(frame, n_draws=500)
    assert "war_estimate" in s
    some = s["p_contested"] > 0
    # A war's price is above base; the overall median sits at or below it.
    assert (s.loc[some, "war_estimate"] > s.loc[some, "base"]).all()
    assert (s.loc[some, "war_estimate"] >= s.loc[some, "estimate"] - 1e-9).all()
    assert s.loc[~some, "war_estimate"].isna().all()
    m = market_metrics(s)
    if (s["actual"] > s["base"] * (1 + 1e-6)).any():
        assert {"medAE_contested", "mean_abs_log_contested",
                "war_size_mean_abs_log"} <= set(m)


def test_price_metrics_separates_contested_lots():
    base = np.array([20.0, 20.0, 20.0, 50.0, 50.0])
    actual = np.array([20.0, 20.0, 200.0, 50.0, 500.0])
    # "Base everywhere" is perfect on the median and blind to the wars.
    m = price_metrics(base, actual, base, p_contested=[0, 0, 1, 0, 1],
                      war_price=[np.nan, np.nan, 200.0, np.nan, 250.0])
    assert m["medAE"] == 0.0 and m["MdAPE"] == 0.0
    assert m["share_contested"] == pytest.approx(0.4)
    assert m["mean_abs_log_contested"] == pytest.approx(np.log(10.0))
    assert m["medAE_contested"] == pytest.approx((180.0 + 450.0) / 2)
    assert m["mean_abs_log_atbase"] == 0.0
    assert m["contested_auc"] == 1.0
    assert m["war_size_mean_abs_log"] == pytest.approx(np.log(2.0) / 2)
    assert m["war_size_n"] == 2
    assert price_metrics(base[:2], actual[:2], base[:2]) == {"n": 2}


def test_market_sim_drops_teams_with_no_reservation():
    frame = _market_frame(seed=26)
    look = run_lookahead(frame, _tag_table(12, seed=26), price_draws=16)
    none = look.assign(reservation=0.0)
    s = market_sim(frame, none, n_draws=200)
    assert np.allclose(s["estimate"], s["base"])
    assert (s["p_contested"] == 0).all()


def test_attach_replay_state_adds_only_missing_columns():
    replay = _edition(n_lots=6, seed=27)
    state = ["overseas_bought"] + [f"{a}_needed" for a in ROLES]
    preds = replay.drop(columns=state)
    out = attach_replay_state(preds, replay)
    pd.testing.assert_frame_equal(out[state], replay[state])
    assert (out["remaining_purse"] == preds["remaining_purse"]).all()
    with pytest.warns(UserWarning):
        attach_replay_state(preds.assign(playerId="nobody"), replay)


def test_eligible_rows_reads_could_bid_before_the_label():
    frame = pd.DataFrame({
        "basePrice": [20.0, 20.0, 20.0], "upper_bid": [20.0, 35.0, 35.0],
        "observation_type": ["left", "left", "interval"],
        "winner": [False, False, False]})
    # A saved frame without the column: a raised bound marks the team.
    assert eligible_rows(frame).tolist() == [True, False, True]
    frame["could_bid"] = [False, True, True]
    assert eligible_rows(frame).tolist() == [False, True, True]
