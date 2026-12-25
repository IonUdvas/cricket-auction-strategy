"""
Tests for the war-price model (valuation_model/war_model.py), the war
chest and tiers in the lookahead, and the target board
(valuation_model/target_board.py).

Run:  python -m pytest tests/test_war_model.py
"""

from dataclasses import replace
from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy.optimize")

from test_lookahead import TEAMS, _edition, _tag_table

from valuation_model.lookahead import (
    ROLES,
    LookaheadParams,
    need_adjusted_value,
)
from valuation_model.lookahead_replay import (
    EditionArrays,
    WarPricer,
    is_sold,
    run_lookahead,
    team_params,
)
from valuation_model.target_board import target_board
from valuation_model.war_model import (
    BASE_FEATURES,
    WAR_MULTIPLE,
    WarModel,
    _auc,
    add_prices,
    backtest,
    fit_war_model,
    lot_features,
    mixture_mean,
    mixture_quantile,
    mixture_upper_cvar,
    sample_prices,
    two_part_forecast,
    war_probability,
    war_training_table,
)


# ---------------------------------------------------------------------
# The price mixture
# ---------------------------------------------------------------------

def test_mixture_quantile_is_base_below_the_uncontested_mass():
    base = np.array([30.0, 30.0])
    p = np.array([0.3, 0.3])
    m, s = np.array([1.8, 1.8]), np.array([0.6, 0.6])
    assert np.allclose(mixture_quantile(0.5, base, p, m, s), base)
    assert np.allclose(mixture_quantile(0.7, base, p, m, s), base)
    hi = mixture_quantile(0.9, base, p, m, s)
    assert (hi > base).all()


def test_mixture_quantile_rises_with_q_and_never_falls_below_base():
    base, p, m, s = (np.array([20.0]), np.array([0.6]),
                     np.array([-0.5]), np.array([1.0]))
    qs = np.linspace(0.05, 0.99, 30)
    prices = np.array([mixture_quantile(q, base, p, m, s)[0] for q in qs])
    assert (np.diff(prices) >= -1e-9).all()
    assert (prices >= 20.0 - 1e-9).all()


def test_mixture_quantile_matches_sampled_prices():
    rng = np.random.default_rng(0)
    base, p, m, s = (np.array([30.0]), np.array([0.45]),
                     np.array([1.7]), np.array([0.7]))
    draws = sample_prices(200_000, base, p, m, s, rng)[:, 0]
    for q in (0.6, 0.8, 0.95):
        assert mixture_quantile(q, base, p, m, s)[0] == pytest.approx(
            np.quantile(draws, q), rel=0.03)


def test_war_probability_is_p_times_the_normal_tail():
    p, m, s = 0.4, 1.5, 0.8
    tail = 1 - NormalDist().cdf((np.log(WAR_MULTIPLE) - m) / s)
    assert war_probability(np.array([p]), np.array([m]), np.array([s]))[0] == \
        pytest.approx(p * tail)


def test_auc_handles_ties_and_extremes():
    assert _auc([1, 2, 3, 4], [0, 0, 1, 1]) == 1.0
    assert _auc([4, 3, 2, 1], [0, 0, 1, 1]) == 0.0
    assert _auc([1, 1, 1, 1], [0, 1, 0, 1]) == 0.5
    assert np.isnan(_auc([1, 2], [0, 0]))


# ---------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------

def _synthetic_table(n=1500, seed=0, years=(2021, 2022, 2023)):
    """Contested lots driven by scarcity, war size by the second purse."""
    rng = np.random.default_rng(seed)
    t = pd.DataFrame(rng.normal(size=(n, len(BASE_FEATURES))),
                     columns=list(BASE_FEATURES))
    logit = -0.3 + 1.5 * t["scarcity"]
    contested = rng.random(n) < 1 / (1 + np.exp(-logit))
    t["contested"] = contested.astype(float)
    mult = np.maximum(1.0 + 0.8 * t["log_rich2"] + rng.normal(0, 0.3, n), 0.01)
    t["log_multiple"] = np.where(contested, mult, np.nan)
    t["sold"] = 1.0
    t["base"] = 30.0
    t["price"] = np.where(contested, 30.0 * np.exp(mult), 30.0)
    t["auction_year"] = rng.choice(years, n)
    return t


def test_war_model_recovers_the_signs():
    model = WarModel().fit(_synthetic_table())
    coef = model.coefficients()
    assert coef.loc["scarcity", "contested_logit"] > 0.5
    assert abs(coef.loc["needy", "contested_logit"]) < 0.3
    assert coef.loc["log_rich2", "log_multiple"] > 0.3
    assert model.sd_mult_ == pytest.approx(0.3, abs=0.1)


def test_war_model_refuses_too_few_contested_lots():
    t = _synthetic_table(n=200)
    t["contested"] = 0.0
    t.loc[t.index[:5], "contested"] = 1.0
    with pytest.raises(ValueError):
        WarModel().fit(t)


def test_backtest_fits_on_earlier_editions_only():
    t = _synthetic_table()
    # Poison the test edition's outcomes: a fit that saw them would
    # learn the reversed sign.
    test = t["auction_year"] == 2023
    t.loc[test, "contested"] = (t.loc[test, "scarcity"] < 0).astype(float)
    metrics, scored = backtest(t, 2023)
    assert metrics["auc_contested"] < 0.3
    assert len(scored) == test.sum()
    assert {"p_contested", "p_war", "price_median", "price_q"} <= set(scored.columns)


def test_two_part_forecast_is_base_or_the_war_price():
    t = _synthetic_table()
    model = WarModel().fit(t)
    f = two_part_forecast(model, t, quantile=0.8)
    assert len(f) == len(t)
    for c in ("p_contested", "war_price", "price_median", "price_q", "p_war"):
        assert c in f
    assert (f["war_price"] >= f["base"] - 1e-9).all()
    likely = f["p_contested"] > 0.5
    # More likely than not at base: the point forecast is base.
    assert np.allclose(f.loc[~likely, "price_median"], f.loc[~likely, "base"])
    # Otherwise a point in the war part (at least base: the multiple is
    # floored at 1, so a war predicted below base reads as base).
    assert (f.loc[likely, "price_median"] >= f.loc[likely, "base"] - 1e-9).all()
    assert (f.loc[likely, "price_median"] > f.loc[likely, "base"]).mean() > 0.8
    assert (f["price_q"] >= f["price_median"] - 1e-9).all()
    np.testing.assert_allclose(
        f["price_median"],
        mixture_quantile(0.5, f["base"], f["p_contested"], f["mult_mean"], f["mult_sd"]))


def test_mixture_mean_is_the_average_of_the_sampled_prices():
    base, p = np.array([200.0, 30.0, 200.0]), np.array([0.95, 0.4, 0.0])
    m, s = np.array([1.2, 0.3, 1.0]), np.array([0.75, 0.75, 0.75])
    mean = mixture_mean(base, p, m, s)
    draws = sample_prices(400_000, base, p, m, s, np.random.default_rng(0))
    np.testing.assert_allclose(mean, draws.mean(0), rtol=0.01)
    assert mean[2] == pytest.approx(200.0)          # no war: the base price
    assert mean[0] > mixture_quantile(0.5, base, p, m, s)[0]    # long right tail


def test_one_sampled_price_in_ten_passes_the_high_price():
    f = pd.DataFrame({"base": [200.0, 30.0, 200.0], "p_contested": [0.95, 0.4, 0.05],
                      "mult_mean": [1.2, 0.3, 1.0], "mult_sd": 0.75})
    draws = sample_prices(400_000, f["base"], f["p_contested"], f["mult_mean"],
                          f["mult_sd"], np.random.default_rng(0))
    high = add_prices(f)["price_high"].to_numpy()
    passed = (draws > high * (1 + 1e-9)).mean(0)
    np.testing.assert_allclose(passed[:2], 0.1, atol=0.005)
    assert high[2] == 200.0 and passed[2] < 0.1     # a war is under 1 in 10: base


def test_upper_cvar_is_the_average_of_the_dearest_tenth():
    # A likely war; a war under 1 in 10; wars mostly floored at base; no war.
    base = np.array([200.0, 30.0, 200.0, 50.0])
    p, m = np.array([0.95, 0.05, 0.6, 0.0]), np.array([1.2, 1.0, -1.0, 1.0])
    s = np.full(4, 0.75)
    draws = np.sort(sample_prices(400_000, base, p, m, s, np.random.default_rng(0)), axis=0)
    cvar = mixture_upper_cvar(0.9, base, p, m, s)
    np.testing.assert_allclose(cvar, draws[-40_000:].mean(0), rtol=0.01)
    assert cvar[3] == pytest.approx(50.0)
    assert (cvar >= mixture_quantile(0.9, base, p, m, s) - 1e-9).all()
    np.testing.assert_allclose(mixture_upper_cvar(0.0, base, p, m, s),
                               mixture_mean(base, p, m, s))


def test_fit_war_model_sold_only_conditions_on_a_sale():
    frames = _editions()
    tags = _tag_table(40, seed=0)
    table = war_training_table(frames, tags)
    every = fit_war_model(frames, tags, l2=5.0)
    sold = fit_war_model(frames, tags, l2=5.0, sold_only=True)
    assert every.n_lots_ == len(table)
    assert sold.n_lots_ == int((table["sold"] > 0).sum())
    assert sold.n_contested_ == every.n_contested_


# ---------------------------------------------------------------------
# Features from the replay
# ---------------------------------------------------------------------

def _editions(n_lots=40, years=(2021, 2022, 2023)):
    return {y: _edition(n_lots=n_lots, seed=y).assign(auction_year=y)
            for y in years}


def test_lot_features_leave_out_the_planning_team():
    frame = _editions(years=(2023,))[2023]
    arr = EditionArrays(frame, _tag_table(40, seed=2023))
    lots = np.arange(3, 40)
    all_teams = lot_features(arr, 3, lots)
    without = lot_features(arr, 3, lots, exclude_team=0)
    elig = arr.eligible_now(3)[lots]
    assert np.allclose(all_teams["n_eligible"] - without["n_eligible"],
                       elig[:, 0].astype(float))
    assert (without["needy"] <= all_teams["needy"]).all()


def test_lot_features_read_only_the_current_state():
    frame = _editions(years=(2023,))[2023]
    tags = _tag_table(40, seed=2023)
    before = lot_features(EditionArrays(frame, tags), 10, np.arange(10, 40))
    later = frame["auction_order"] > 11
    noisy = frame.copy()
    rng = np.random.default_rng(1)
    noisy.loc[later, "remaining_purse"] = rng.uniform(1, 9000, later.sum())
    noisy.loc[later, "remaining_slots"] = rng.integers(0, 10, later.sum())
    noisy.loc[later, "auctionPrice"] = rng.uniform(1, 9000, later.sum())
    for a in ROLES:
        noisy.loc[later, f"{a}_needed"] = rng.integers(0, 3, later.sum())
    after = lot_features(EditionArrays(noisy, tags), 10, np.arange(10, 40))
    pd.testing.assert_frame_equal(before, after)


def test_a_right_to_match_sale_counts_as_sold():
    frame = _edition(n_lots=30, seed=11).assign(auction_year=2025)
    tags = _tag_table(frame["playerId"].nunique())
    want = war_training_table({2025: frame}, tags)
    lot = want.loc[want["contested"] > 0, "auction_order"].iloc[0]
    rtm = frame.assign(auctionStatus=frame["auctionStatus"].mask(
        frame["auction_order"] == lot, "RTM"))
    pd.testing.assert_frame_equal(war_training_table({2025: rtm}, tags), want)
    assert list(is_sold(pd.Series(["SOLD", "RTM", "UNSOLD", "RETAINED"]))) == [
        True, True, False, False]


def test_war_training_table_records_outcomes_per_edition():
    frames = _editions()
    tags = _tag_table(40, seed=0)
    table = war_training_table(frames, tags)
    assert len(table) == 3 * 40
    assert set(table["auction_year"]) == {2021, 2022, 2023}
    assert (table.loc[table["auction_year"] == 2022, "mega"] == 1).all()
    assert (table.loc[table["auction_year"] != 2022, "mega"] == 0).all()
    contested = (table["sold"] > 0) & (table["price"] > table["base"] * 1.0001)
    assert (table["contested"] == contested.astype(float)).all()
    assert np.isfinite(table.loc[contested, "log_multiple"]).all()
    # A single frame with auction_year gives the same table.
    one = war_training_table(pd.concat(frames.values(), ignore_index=True), tags)
    pd.testing.assert_frame_equal(table, one)


# ---------------------------------------------------------------------
# The war chest in the lookahead
# ---------------------------------------------------------------------

@pytest.fixture(scope="module")
def war_model():
    return fit_war_model(_editions(), _tag_table(40, seed=0), l2=5.0)


def test_war_pricer_plans_needed_roles_at_the_war_quantile(war_model):
    frame = _edition(n_lots=30, seed=11)
    arr = EditionArrays(frame, _tag_table(30, seed=11))
    pricer = WarPricer(arr, war_model, quantile=0.8)
    lots = np.arange(1, 30)
    for k in range(len(TEAMS)):
        plan, median, war, p = pricer.prices(0, lots, k)
        needed = (arr.roles[lots] @ (arr.deficit[0, k] > 0)) > 0
        assert np.allclose(plan[needed], war[needed])
        assert np.allclose(plan[~needed], median[~needed])
        assert (war >= median - 1e-9).all()
        assert ((p >= 0) & (p <= 1)).all()


def test_lookahead_with_a_war_model_reads_nothing_from_later_lots(war_model):
    frame = _edition(n_lots=12, seed=12)
    tags = _tag_table(12, seed=12)
    params = LookaheadParams(bench_factor=0.5)
    before = run_lookahead(frame, tags, params=params, war_model=war_model)
    assert {"p_contested", "price_war", "value_for_team"} <= set(before.columns)

    later = frame["auction_order"] > 6
    noisy = frame.copy()
    rng = np.random.default_rng(3)
    noisy.loc[later, "auctionPrice"] = rng.uniform(1, 5000, later.sum())
    noisy.loc[later, "auctionStatus"] = "sold"
    noisy.loc[later, "remaining_purse"] = rng.uniform(1, 9000, later.sum())
    noisy.loc[later, "players_bought"] = rng.integers(10, 25, later.sum())
    for a in ROLES:
        noisy.loc[later, f"{a}_needed"] = rng.integers(0, 3, later.sum())
    after = run_lookahead(noisy, tags, params=params, war_model=war_model)
    cols = ["ceiling", "reservation", "price_to_beat", "price_war", "p_contested"]
    early = before["auction_order"] <= 6
    pd.testing.assert_frame_equal(before.loc[early, cols].reset_index(drop=True),
                                  after.loc[early, cols].reset_index(drop=True))


def test_bench_factor_marks_down_only_players_outside_open_roles():
    r = np.zeros((3, len(ROLES)))
    r[0, ROLES.index("wicketkeeper")] = 1
    r[1, ROLES.index("opener")] = 1
    r[2, [ROLES.index("opener"), ROLES.index("wicketkeeper")]] = 1
    deficit = np.zeros(len(ROLES))
    deficit[ROLES.index("wicketkeeper")] = 1
    v = need_adjusted_value(np.array([100.0, 100.0, 100.0]), r, deficit, 0.4)
    assert list(v) == [100.0, 40.0, 100.0]
    assert need_adjusted_value(100.0, r[1], deficit, 0.4) == 40.0


def test_bench_factor_lowers_bids_on_players_the_team_does_not_need(war_model):
    frame = _edition(n_lots=12, seed=13)
    tags = _tag_table(12, seed=13)
    full = run_lookahead(frame, tags, params=LookaheadParams(bench_factor=1.0),
                         war_model=war_model)
    bench = run_lookahead(frame, tags, params=LookaheadParams(bench_factor=0.3),
                          war_model=war_model)
    marked = bench["value_for_team"] < bench["value"] - 1e-9
    assert marked.any()
    assert (bench.loc[marked, "ceiling"]
            <= full.loc[marked, "ceiling"] + 1e-6).all()


def test_team_params_sets_must_and_ignore_penalties():
    p = LookaheadParams(must_penalty=900.0)
    t = team_params(p, {"must": ["wicketkeeper"], "ignore": ["opener"]})
    assert t.role_penalty[ROLES.index("wicketkeeper")] == 900.0
    assert t.role_penalty[ROLES.index("opener")] == 0.0
    assert t.role_penalty[ROLES.index("finisher")] == p.role_penalty[ROLES.index("finisher")]
    assert team_params(p, None) is p
    with pytest.raises(ValueError):
        team_params(p, {"must": ["spinner"]})


def test_must_tier_raises_the_ceiling_for_that_role(war_model):
    frame = _edition(n_lots=12, seed=14)
    tags = _tag_table(12, seed=14)
    arr = EditionArrays(frame, tags)
    # A role team A is short of before lot 1, and a later lot carrying it.
    k = arr.teams.index("A")
    open_roles = np.flatnonzero(arr.deficit[0, k][:-1] > 0)
    role = next(m for m in open_roles if arr.roles[:, m].any())
    j = int(np.flatnonzero(arr.roles[:, role])[0])
    tiers = {"A": {"must": [ROLES[role]]}}
    plain = run_lookahead(frame, tags, war_model=war_model, teams=["A"])
    must = run_lookahead(frame, tags, war_model=war_model, teams=["A"],
                         role_tiers=tiers)
    at = lambda out: out.loc[out["auction_order"] == arr.order[j], "ceiling"].iloc[0]
    assert at(must) >= at(plain) - 1e-6
    assert set(must["team"]) == {"A"}


# ---------------------------------------------------------------------
# Target board
# ---------------------------------------------------------------------

def test_target_board_tiers_and_budget(war_model):
    frame = _edition(n_lots=15, seed=15)
    tags = _tag_table(15, seed=15)
    params = LookaheadParams(bench_factor=0.4)
    out = target_board(frame, tags, "B", at_order=4, war_model=war_model,
                       params=params)
    needs, budget, board = out["needs"], out["budget"], out["board"]

    assert len(board) == 15 - 3
    assert set(board["tier"]) <= {"primary", "backup", "reserve", "ignore"}
    assert (needs["deficit"] > 0).all()
    assert {"war_chest", "free_money", "max_bid", "money_dual"} <= set(budget)
    assert budget["war_chest"] <= budget["planned_spend_total"] + 1e-6
    assert budget["free_money"] == pytest.approx(budget["purse"] - budget["war_chest"])

    # Players who fill no open role are never primaries or backups, and
    # carry the bench markdown.
    outside = board["open_roles_filled"] == ""
    assert board.loc[outside, "tier"].isin(["reserve", "ignore"]).all()
    assert np.allclose(board.loc[outside, "value_for_team"],
                       0.4 * board.loc[outside, "value"])
    # Primaries are bought by the plan, and those picked for a role never
    # exceed its deficit (a player can be the pick for two roles).
    primaries = board[board["tier"] == "primary"]
    assert (primaries["planned"] >= 0.5).all()
    assert (primaries["primary_for"] != "").all()
    for _, need in needs.iterrows():
        picked = primaries["primary_for"].str.split(", ").apply(
            lambda r: need["role"] in r)
        assert picked.sum() <= np.ceil(need["deficit"])
    assert (board.loc[board["tier"] == "backup", "backup_for"] != "").all()
    low = board["tier"].isin(["reserve", "ignore"])
    assert (board.loc[low, ["primary_for", "backup_for"]] == "").all().all()
    assert (board["ceiling_if_next"] <= budget["max_bid"] + 1e-6).all()


def test_target_board_rejects_an_unknown_lot(war_model):
    frame = _edition(n_lots=8, seed=16)
    with pytest.raises(ValueError):
        target_board(frame, _tag_table(8, seed=16), "A", at_order=99,
                     war_model=war_model)


def test_lookahead_for_result_fits_the_war_model_on_training_editions():
    from types import SimpleNamespace
    from valuation_model.lookahead_replay import lookahead_for_result

    train_df = pd.concat(_editions().values(), ignore_index=True)
    preds = _edition(n_lots=8, seed=17).assign(auction_year=2024)
    state = [c for c in preds.columns if c.endswith("_needed")] + ["overseas_bought"]
    result = {"val_predictions": preds.drop(columns=state),
              "val_dataset": SimpleNamespace(training_df=preds[state].copy()),
              "train_df": train_df}
    archetypes = pd.DataFrame({
        "player_id": [f"p{j}" for j in range(40)],
        "opener": [j % 5 == 0 for j in range(40)],
        "top_order": False, "middle_order": False, "finisher": False,
        "finger_spin": [j % 7 == 0 for j in range(40)], "wrist_spin": False,
        "batting_allrounder": False, "bowling_allrounder": False,
        "wicketkeeper": [j % 6 == 1 for j in range(40)],
        "pace": [j % 3 == 2 for j in range(40)],
        "RA": [j % 3 == 2 for j in range(40)], "LA": False,
    })
    config = {"lookahead": {"war_model": "fit", "war_quantile": 0.9,
                            "bench_factor": 0.5}}
    rows, table = lookahead_for_result(result, config, archetype_df=archetypes)
    assert {"p_contested", "price_war"} <= set(rows.columns)
    assert "scarcity" in rows.attrs["war_model"]["contested_logit"]
    assert list(table["auction_year"]) == [2024] * 3
    with pytest.raises(ValueError):
        lookahead_for_result(result, {"lookahead": {"war_model": "yes"}},
                             archetype_df=archetypes)
