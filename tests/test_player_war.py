"""
Tests for the player war model (valuation_model/player_war.py) and the
held-out predictions it is fitted on (src/held_out.py).

Run:  python -m pytest tests/test_player_war.py
"""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy.optimize")

from test_lookahead import _edition, _tag_table

from src.held_out import hold_out
from valuation_model.player_war import (
    MARKET_FEATURES,
    NETWORK_FEATURES,
    NETWORK_PRICE,
    PLAYER_FEATURES,
    PLAYER_ROLES,
    NetworkFirstModel,
    PlayerWarModel,
    fit_network_first_model,
    fit_player_war_model,
    mean_network_features,
    network_features,
    network_first_forecast,
    player_features,
    player_war_table,
    share_contested_so_far,
)
from valuation_model.war_model import (
    WarModel,
    mixture_mean,
    mixture_quantile,
    two_part_forecast,
)


def _table(n=600, seed=0, player_effect=2.0):
    """Lots over four editions; only pl_matches moves the chance of a war."""
    rng = np.random.default_rng(seed)
    names = PlayerWarModel().features
    t = pd.DataFrame(rng.standard_normal((n, len(names))), columns=list(names))
    t["auction_year"] = np.repeat([2019, 2020, 2021, 2022], n // 4)
    t["auction_order"] = np.tile(np.arange(n // 4), 4)
    t["playerId"] = np.arange(n)
    t["base"], t["sold"] = 100.0, 1.0
    p = 1 / (1 + np.exp(-player_effect * t["pl_matches"]))
    t["contested"] = (rng.random(n) < p).astype(float)
    size = 1.5 + 0.5 * t["nn_top2"] + 0.2 * rng.standard_normal(n)
    t["log_multiple"] = np.where(t["contested"] > 0, size, np.nan)
    t["price"] = np.where(t["contested"] > 0, 100 * np.exp(size), 100.0)
    return t


PLAYER_COLUMNS = ("has_history", "exp_matches", "bat_runs", "bat_balls", "bat_fours",
                  "bat_sixes", "bowl_runs", "bowl_balls", "bowl_wickets", "age",
                  "age_is_missing", "last_salary", "last_salary_is_missing", "capped",
                  *PLAYER_ROLES)


def _with_players(f):
    """f with every player column it lacks, all zero."""
    return f.assign(**{c: 0.0 for c in PLAYER_COLUMNS if c not in f})


def _frame(year=2023, **kwargs):
    f = _with_players(_edition(**kwargs))
    f["auction_year"] = year
    return f


# ---------------------------------------------------------------------
# One specification for every edition
# ---------------------------------------------------------------------

def test_no_input_names_the_edition_or_its_kind():
    names = PlayerWarModel().features
    assert not [n for n in names if "mega" in n or "year" in n or "edition" in n]
    assert len(set(names)) == len(names)


def test_the_same_lots_get_the_same_inputs_whatever_the_year():
    f = _frame(2023)                                    # a mini auction
    tags = _tag_table(f["playerId"].nunique())
    a = player_war_table(f, tags)
    b = player_war_table(f.assign(auction_year=2025), tags)   # a mega auction
    cols = list(MARKET_FEATURES + PLAYER_FEATURES)
    pd.testing.assert_frame_equal(a[cols], b[cols])
    assert "mega" not in a


# ---------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------

def test_player_features_shrink_rates_and_fill_gaps():
    f = pd.DataFrame({
        "auction_year": 2023, "auction_order": [1, 1, 2, 3], "basePrice": 50.0,
        "bat_runs": [24, 24, 24000, 0], "bat_balls": [10, 10, 10000, 0],
        "age": [np.nan, np.nan, 33, 27], "age_is_missing": [1, 1, 0, 0],
        "last_salary": [0, 0, 200, np.nan], "last_salary_is_missing": [1, 1, 0, 1]})
    p = player_features(_with_players(f))
    assert len(p) == 3 and not p.isna().any().any()
    # 240 off ten balls says little; 240 off ten thousand is his rate
    assert p["pl_strike_rate"][0] < 145 and p["pl_strike_rate"][1] > 235
    assert p["pl_strike_rate"][2] == pytest.approx(130)
    assert p["pl_age"].tolist() == [27, 33, 27]
    assert p["pl_no_salary"].tolist() == [1, 0, 1]
    assert p["pl_log_salary"].tolist() == pytest.approx([0, np.log(4), 0])


def test_a_missing_player_column_raises_but_venue_is_optional():
    f = _frame()
    assert (player_features(f)[["pl_venue_bat", "pl_venue_bowl"]] == 0).all().all()
    with pytest.raises(KeyError, match="bowl_runs"):
        player_features(f.drop(columns="bowl_runs"))


def test_each_edition_uses_its_own_tags():
    """The same player needed in one edition and not in the other."""
    f = _frame(2023)
    tags = _tag_table(f["playerId"].nunique())
    for c in tags.columns:
        f[f"role12_{c}"] = f["playerId"].map(tags[c]).astype(int)
    g = f.assign(auction_year=2025, **{f"role12_{c}": 0 for c in tags.columns})
    g["role12_untagged"] = 1
    both = pd.concat([f, g], ignore_index=True)
    t = player_war_table(both)
    cols = list(MARKET_FEATURES)
    pd.testing.assert_frame_equal(t.loc[t["auction_year"] == 2023, cols],
                                  player_war_table(f, tags)[cols])
    assert not np.allclose(t.loc[t["auction_year"] == 2023, "needy"],
                           t.loc[t["auction_year"] == 2025, "needy"])


def _predictions(mu, observation="right", upper=100.0):
    return pd.DataFrame({
        "auction_year": 2023, "auction_order": 1, "team": list("ABC"),
        "basePrice": 100.0, "predicted_mu_effective": np.log(100.0) + np.array(mu),
        "predicted_sigma": 0.5, "predicted_tau": 0.3, "winner": False,
        "upper_bid": upper, "observation_type": observation, "auctionPrice": 100.0})


def test_network_features_rise_with_the_networks_values_and_ignore_the_price():
    low, high = _predictions([-2, -2, -2]), _predictions([1.5, 1, -2])
    a, b = network_features(low).iloc[0], network_features(high).iloc[0]
    assert b["nn_top1"] == pytest.approx(1.5) and b["nn_top2"] == pytest.approx(1.0)
    assert b["nn_war_logit"] > a["nn_war_logit"]
    pd.testing.assert_series_equal(
        network_features(high.assign(auctionPrice=9999.0)).iloc[0], b)


def test_network_features_leave_out_teams_that_could_not_bid():
    p = _predictions([3.0, 1.0, 0.5])
    p.loc[0, ["observation_type", "upper_bid"]] = ["left", 400.0]
    assert network_features(p).iloc[0]["nn_top1"] == pytest.approx(1.0)


def test_seeds_are_averaged_and_must_cover_the_same_lots():
    a, b = _predictions([1.0, 0.0, -1.0]), _predictions([3.0, 0.0, -1.0])
    assert mean_network_features([a, b])["nn_top1"][0] == pytest.approx(2.0)
    with pytest.raises(ValueError, match="different lots"):
        mean_network_features([a, b.assign(auction_order=2)])


def test_table_refuses_sold_lots_without_network_predictions():
    f = _frame()
    p = f.assign(predicted_mu_effective=np.log(f["basePrice"].astype(float)),
                 predicted_sigma=0.5)
    if "winner" not in p:
        p["winner"] = False
    table = player_war_table(f, _tag_table(f["playerId"].nunique()), network_features(p))
    assert not table[list(NETWORK_FEATURES)].isna().any().any()
    sold = table.loc[table["sold"] > 0, "auction_order"].iloc[0]
    with pytest.raises(ValueError, match="no network predictions"):
        player_war_table(f, _tag_table(f["playerId"].nunique()),
                         network_features(p[p["auction_order"] != sold]))


# ---------------------------------------------------------------------
# The fit
# ---------------------------------------------------------------------

def test_market_features_alone_give_the_war_models_chance():
    t = _table()
    a = PlayerWarModel(MARKET_FEATURES, learn_from_unsold=False).fit(t).predict(t)
    b = WarModel(features=MARKET_FEATURES).fit(t).predict(t)
    np.testing.assert_allclose(a["p_contested"], b["p_contested"], atol=1e-7)


def test_unsold_lots_teach_which_players_are_wanted():
    """Few sold lots, many unsold ones, one player effect behind both."""
    rng = np.random.default_rng(1)
    t = _table(n=1200, player_effect=1.0)
    wanted = 1 / (1 + np.exp(-(t["pl_age"] - 0.5)))
    t["sold"] = (rng.random(len(t)) < wanted).astype(float)
    t.loc[t["sold"] == 0, ["contested", "log_multiple", "price"]] = [0, np.nan, np.nan]
    both = PlayerWarModel().fit(t).coefficients()
    only = PlayerWarModel(learn_from_unsold=False).fit(t).coefficients()
    assert both.loc["pl_age", "sold_logit"] == both.loc["pl_age", "contested_logit"]
    assert both.loc["pl_age", "contested_logit"] > only.loc["pl_age", "contested_logit"] + 0.1
    assert both.loc["needy", "sold_logit"] != both.loc["needy", "contested_logit"]


def test_so_far_reads_only_earlier_lots_of_the_same_auction():
    t = pd.DataFrame({"auction_year": [1, 1, 1, 1, 2], "auction_order": [3, 1, 2, 4, 1],
                      "sold": [1.0, 1, 0, 1, 1], "contested": [0.0, 1, 0, 1, 1]})
    s = share_contested_so_far(t)
    assert s.tolist() == pytest.approx([0.5 / 11, 0, 0.5 / 11, 0, 0])
    # a lot's own result and any later one change nothing before it
    u = t.copy(); u.loc[u["auction_order"] >= 3, "contested"] = 1.0
    assert share_contested_so_far(u)[:3].tolist() == pytest.approx(s[:3].tolist())


def test_the_size_does_not_use_so_far():
    m = PlayerWarModel().fit(_table())
    assert "share_contested_so_far" not in m.size_features
    assert np.isnan(m.coefficients().loc["share_contested_so_far", "log_multiple"])


def test_player_and_network_inputs_move_the_chance_and_the_size():
    t = _table()
    m = fit_player_war_model(t)
    c = m.coefficients()
    assert c["contested_logit"].drop("intercept").abs().idxmax() == "pl_matches"
    assert c["log_multiple"].drop("intercept").abs().idxmax() == "nn_top2"
    fc = two_part_forecast(m, t)
    assert (fc["price_median"] >= t["base"] - 1e-9).all()


def test_penalties_grow_when_the_added_inputs_are_noise():
    noise = fit_player_war_model(_table(player_effect=0.0))
    signal = fit_player_war_model(_table(player_effect=2.0))
    assert noise.l2_chance > signal.l2_chance


def test_a_larger_penalty_shrinks_only_the_added_inputs():
    t = _table()
    small = PlayerWarModel(l2_chance=3.0).fit(t).coefficients()["contested_logit"]
    large = PlayerWarModel(l2_chance=1e6).fit(t).coefficients()["contested_logit"]
    added = list(PLAYER_FEATURES + NETWORK_FEATURES)
    assert large[added].abs().max() < 0.01 < small[added].abs().max()
    assert large[list(MARKET_FEATURES)].abs().max() > 0.01


def test_fit_needs_two_editions():
    t = _table()
    with pytest.raises(ValueError, match="two training editions"):
        fit_player_war_model(t[t["auction_year"] == 2019])


# ---------------------------------------------------------------------
# Held-out predictions
# ---------------------------------------------------------------------

def test_hold_out_never_trains_on_the_held_out_or_report_edition():
    train = pd.DataFrame({"auction_year": [2019, 2020, 2020, 2021], "x": range(4)})
    train.attrs["player_feature_columns"] = ["x"]
    report = pd.DataFrame({"auction_year": [2022], "x": [9]})
    tr, va, enc, roles = hold_out((train, report, "enc", ["r"]), 2020)
    assert sorted(tr["auction_year"].unique()) == [2019, 2021]
    assert va["x"].tolist() == [1, 2]
    assert tr.attrs == va.attrs == train.attrs and (enc, roles) == ("enc", ["r"])
    for year in (2022, 2018):
        with pytest.raises(ValueError, match="cannot hold out"):
            hold_out((train, report, None, None), year)


# ---------------------------------------------------------------------
# The network first
# ---------------------------------------------------------------------

def _network_table(seed=0):
    """Lots that behave as the network says, plus a market effect of `needy`."""
    t = _table(seed=seed, player_effect=0.0)
    rng = np.random.default_rng(seed + 1)
    p = 1 / (1 + np.exp(-(t["nn_war_logit"] + 1.5 * t["needy"])))
    t["contested"] = (rng.random(len(t)) < p).astype(float)
    t["nn_war_size"] = 0.6 + 0.2 * t["nn_war_size"]
    size = t["nn_war_size"] + 0.5 + 0.1 * rng.standard_normal(len(t))
    t["log_multiple"] = np.where(t["contested"] > 0, size, np.nan)
    t[NETWORK_PRICE] = np.where(t["nn_war_logit"] > 0, 0.5 * t["nn_war_size"], 0.0)
    return t


def test_without_evidence_the_networks_answer_stands():
    t = _network_table()
    m = NetworkFirstModel(l2=1e9, l2_chance=1e9, l2_size=1e9).fit(t)
    m.w_chance_[0] = m.w_size_[0] = 0.0
    out = m.predict(t)
    np.testing.assert_allclose(np.log(out["p_contested"] / (1 - out["p_contested"])),
                               t["nn_war_logit"], atol=1e-4)
    np.testing.assert_allclose(out["mult_mean"], t["nn_war_size"], atol=1e-4)


def test_corrections_learn_what_the_network_misses():
    m = fit_network_first_model(_network_table())
    names = ("intercept", "network", *m.corrections)
    chance = dict(zip(names, m.w_chance_))
    assert chance["needy"] > 1.0 and abs(chance["network"]) < 0.4
    assert m.w_size_[0] == pytest.approx(0.5, abs=0.05)


def test_the_forecast_never_goes_below_the_networks_price():
    t = _network_table()
    out = network_first_forecast(fit_network_first_model(t), t)
    assert (out["price_median"] >= out["network_price"] - 1e-9).all()
    assert out["raised"].any() and not out["raised"].all()
    np.testing.assert_allclose(out.loc[~out["raised"], "price_median"],
                               out.loc[~out["raised"], "network_price"])


def test_a_lot_with_no_war_expected_is_held_at_base():
    class Chance:
        def predict(self, table):
            return pd.DataFrame({"p_contested": np.where(table["needy"] > table["needy"].median(), 0.9, 0.2)},
                                index=table.index)

    t = _network_table()
    m = fit_network_first_model(t)
    out = network_first_forecast(m, t, chance=Chance())
    assert out["held"].any() and not out["held"].all()
    np.testing.assert_array_equal(out["held"], out["p_contested"] < 0.5)
    np.testing.assert_allclose(out.loc[out["held"], "price_median"], out.loc[out["held"], "base"])
    assert not (out["held"] & out["raised"]).any()
    # Every price is read with the chance the forecast reports, not with the
    # size model's own.
    mixture = [out[c] for c in ("base", "p_contested", "mult_mean", "mult_sd")]
    np.testing.assert_allclose(
        out.loc[~out["held"], "price_median"],
        np.maximum(mixture_quantile(0.5, *mixture), out["network_price"])[~out["held"]])
    np.testing.assert_allclose(out["price_mean"], mixture_mean(*mixture))
    np.testing.assert_allclose(out["price_q"], mixture_quantile(0.8, *mixture))
    np.testing.assert_allclose(out["price_high"], mixture_quantile(0.9, *mixture))


def test_network_price_is_the_median_of_the_simulated_auction():
    low = network_features(_predictions([-2.0, -2.0, -2.0]))[NETWORK_PRICE][0]
    high = network_features(_predictions([3.0, 3.0, -2.0]))[NETWORK_PRICE][0]
    assert low == 0.0                                   # one bidder at most: base
    assert high == pytest.approx(2.7, abs=0.15)         # the lower of two near 3
    assert NETWORK_PRICE not in PlayerWarModel().features


def test_the_shrinkage_can_be_set():
    f = _frame()
    tags = _tag_table(f["playerId"].nunique())
    usual = player_war_table(f, tags)
    pd.testing.assert_frame_equal(usual, player_war_table(f, tags, prior_lots=10, prior_balls=120))
    more = player_war_table(f.assign(bat_runs=60.0, bat_balls=30.0), tags, prior_lots=30, prior_balls=240)
    less = player_war_table(f.assign(bat_runs=60.0, bat_balls=30.0), tags)
    assert (more["pl_strike_rate"] < less["pl_strike_rate"]).all()
    a, b = more["share_contested_so_far"].abs(), less["share_contested_so_far"].abs()
    assert (a <= b).all() and (a < b).any()
