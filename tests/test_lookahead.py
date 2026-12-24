"""
Tests for the single-team lookahead (valuation_model/lookahead.py) and
its replay driver (valuation_model/lookahead_replay.py).

Run:  python -m pytest tests/test_lookahead.py
"""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy.optimize")

from valuation_model.lookahead import (
    NUM_ROLES,
    ROLES,
    LookaheadParams,
    Pool,
    TeamState,
    continuation_value,
    reservation_price,
    role_penalty_vector,
)
from valuation_model.lookahead_replay import (
    EditionArrays,
    compare_with_model,
    market_from_ceilings,
    price_to_beat,
    run_lookahead,
)


def roles(*names):
    r = np.zeros(NUM_ROLES)
    for n in names:
        r[ROLES.index(n)] = 1.0
    return r


def keeper_only_penalty(lam=300.0):
    p = np.zeros(NUM_ROLES)
    p[ROLES.index("wicketkeeper")] = lam
    return LookaheadParams(role_penalty=p, squad_penalty=0.0)


def keeper_pool():
    """One keeper still to come: worth 300, expected to cost 400."""
    return Pool(value=np.array([300.0]), price=np.array([400.0]),
                roles=roles("wicketkeeper")[None, :],
                overseas=np.zeros(1, dtype=bool))


# ---------------------------------------------------------------------
# Continuation LP
# ---------------------------------------------------------------------

def _random_case(seed):
    rng = np.random.default_rng(seed)
    m = 12
    pool = Pool(
        value=rng.lognormal(4.5, 0.6, m),
        price=rng.lognormal(4.2, 0.6, m),
        roles=(rng.random((m, NUM_ROLES)) < 0.25).astype(float),
        overseas=rng.random(m) < 0.3,
    )
    state = TeamState(purse=float(rng.uniform(200, 600)), slots=4, overseas=1,
                      deficit=rng.integers(0, 2, NUM_ROLES).astype(float),
                      squad_short=2)
    params = LookaheadParams(role_penalty=role_penalty_vector(120.0),
                             squad_penalty=150.0)
    return state, pool, params


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_duals_match_finite_differences(seed):
    state, pool, params = _random_case(seed)
    base = continuation_value(state, pool, params)
    h = 1e-3

    up = continuation_value(state.with_purse(state.purse + h), pool, params)
    down = continuation_value(state.with_purse(state.purse - h), pool, params)
    # pi is a subgradient of a concave function: between the slopes
    # either side of B.
    assert (base.value - down.value) / h + 1e-6 >= base.pi
    assert base.pi >= (up.value - base.value) / h - 1e-6

    # V is concave in the deficit too, and an integer deficit often sits
    # on a degenerate vertex, so rho_m is a subgradient: between the drop
    # from one less player needed and from one more.
    for m in range(NUM_ROLES):
        e = h * np.eye(NUM_ROLES)[m]
        more = continuation_value(replace(state, deficit=state.deficit + e),
                                  pool, params).value
        less = continuation_value(replace(state, deficit=state.deficit - e),
                                  pool, params).value
        assert (less - base.value) / h - 1e-4 <= base.rho[m]
        assert base.rho[m] <= (base.value - more) / h + 1e-4


def test_empty_pool_pays_every_penalty():
    params = keeper_only_penalty(300.0)
    state = TeamState(purse=500, slots=3, overseas=1,
                      deficit=roles("wicketkeeper"))
    cont = continuation_value(state, Pool.empty(), params)
    assert cont.value == pytest.approx(-300.0)
    assert cont.rho[ROLES.index("wicketkeeper")] == pytest.approx(300.0)


def test_greedy_matches_lp_when_the_plan_is_integral():
    params = keeper_only_penalty(300.0)
    state = TeamState(purse=1000, slots=3, overseas=1,
                      deficit=roles("wicketkeeper"))
    pool = Pool(value=np.array([300.0, 200.0]), price=np.array([400.0, 100.0]),
                roles=np.vstack([roles("wicketkeeper"), roles("opener")]),
                overseas=np.zeros(2, dtype=bool))
    lp = continuation_value(state, pool, params)
    greedy = continuation_value(state, pool, replace(params, solver="greedy"))
    assert greedy.value == pytest.approx(lp.value)
    np.testing.assert_allclose(greedy.plan, lp.plan)


# ---------------------------------------------------------------------
# Reservation price: the behaviour this module exists for
# ---------------------------------------------------------------------

def test_richer_team_with_open_needs_saves_money():
    """
    A batter worth 400 to both teams. The richer team (700) still needs
    a keeper who will cost 400, so it keeps that money back; the poorer
    team (500) has no needs left and bids its full value.
    """
    params = keeper_only_penalty(300.0)
    batter = roles("opener")
    rich_needy = TeamState(purse=700, slots=2, overseas=1,
                           deficit=roles("wicketkeeper"))
    poor_full = TeamState(purse=500, slots=2, overseas=1,
                          deficit=np.zeros(NUM_ROLES))

    rich = reservation_price(400.0, batter, False, 50.0, rich_needy,
                             keeper_pool(), params)
    poor = reservation_price(400.0, batter, False, 50.0, poor_full,
                             keeper_pool(), params)

    assert poor.ceiling == pytest.approx(400.0, abs=params.tol)
    # Up to 300 the batter costs nothing in keeper terms; past it every
    # lakh comes out of the keeper fund: 400 - p + (700 - p)/2 - 200 = 0.
    assert rich.ceiling == pytest.approx(1100.0 / 3.0, abs=params.tol)
    assert rich.ceiling < poor.ceiling
    assert rich.money_dual == pytest.approx(0.0)


def test_scarce_need_raises_the_ceiling_above_value():
    """The last keeper but one costs 400 later; this keeper is worth 250."""
    params = keeper_only_penalty(300.0)
    state = TeamState(purse=2000, slots=3, overseas=1,
                      deficit=roles("wicketkeeper"))
    c = reservation_price(250.0, roles("wicketkeeper"), False, 50.0, state,
                          keeper_pool(), params)
    # Buying now saves the -100 surplus of the later keeper.
    assert c.need_relief == pytest.approx(100.0)
    assert c.ceiling == pytest.approx(350.0, abs=params.tol)
    assert c.ceiling > c.value


def test_indifference_holds_at_an_interior_ceiling():
    state, pool, params = _random_case(3)
    c = reservation_price(180.0, roles("finisher"), False, 20.0, state,
                          pool, params)
    assert c.method in ("newton", "bisection")
    now = continuation_value(state, pool, params).value
    after = continuation_value(
        state.after_buying(roles("finisher"), False, c.reservation),
        pool, params).value
    assert 180.0 - c.reservation + after - now == pytest.approx(0.0,
                                                                abs=params.tol)


def test_greedy_solver_gives_a_close_ceiling():
    params = keeper_only_penalty(300.0)
    rich_needy = TeamState(purse=700, slots=2, overseas=1,
                           deficit=roles("wicketkeeper"))
    lp = reservation_price(400.0, roles("opener"), False, 50.0, rich_needy,
                           keeper_pool(), params)
    greedy = reservation_price(400.0, roles("opener"), False, 50.0, rich_needy,
                               keeper_pool(), replace(params, solver="greedy"))
    # The integer plan keeps the whole 400 for the keeper: 300 here.
    assert greedy.ceiling == pytest.approx(300.0, abs=1.0)
    assert greedy.ceiling <= lp.ceiling + 1.0


def test_ceiling_is_capped_by_the_legal_maximum_bid():
    params = keeper_only_penalty(300.0)
    state = TeamState(purse=500, slots=2, overseas=1,
                      deficit=np.zeros(NUM_ROLES), max_bid=260.0)
    c = reservation_price(400.0, roles("opener"), False, 50.0, state,
                          Pool.empty(), params)
    assert c.method == "cap"
    assert c.ceiling == pytest.approx(260.0)


def test_no_slot_or_no_overseas_room_means_no_bid():
    params = keeper_only_penalty()
    full = TeamState(purse=500, slots=0, overseas=1, deficit=np.zeros(NUM_ROLES))
    assert not reservation_price(400.0, roles("opener"), False, 50.0, full,
                                 Pool.empty(), params).eligible
    no_os = TeamState(purse=500, slots=3, overseas=0, deficit=np.zeros(NUM_ROLES))
    c = reservation_price(400.0, roles("opener"), True, 50.0, no_os,
                          Pool.empty(), params)
    assert not c.eligible and c.ceiling == 0.0


def test_below_base_means_no_bid():
    params = keeper_only_penalty(300.0)
    state = TeamState(purse=700, slots=2, overseas=1,
                      deficit=roles("wicketkeeper"))
    c = reservation_price(40.0, roles("opener"), False, 50.0, state,
                          keeper_pool(), params)
    assert c.reservation < 50.0
    assert c.ceiling == 0.0


def test_params_from_config():
    p = LookaheadParams.from_config({"lookahead": {
        "role_penalty": {"default": 80, "wicketkeeper": 250},
        "money_weight": 1.5, "solver": "greedy"}})
    assert p.role_penalty[ROLES.index("wicketkeeper")] == 250
    assert p.role_penalty[ROLES.index("opener")] == 80
    assert p.role_penalty[ROLES.index("untagged")] == 0
    assert p.money_weight == 1.5 and p.solver == "greedy"
    with pytest.raises(ValueError):
        LookaheadParams(money_weight=0.0)


# ---------------------------------------------------------------------
# Replay driver
# ---------------------------------------------------------------------

TEAMS = ("A", "B", "C")


def _tag_table(n_players, seed=0):
    rng = np.random.default_rng(seed)
    t = pd.DataFrame(rng.random((n_players, NUM_ROLES)) < 0.2,
                     columns=list(ROLES),
                     index=[f"p{j}" for j in range(n_players)])
    t["untagged"] = ~t.drop(columns="untagged").any(axis=1)
    return t


def _edition(n_lots=10, seed=0):
    """A small synthetic edition: every team has a row on every lot."""
    rng = np.random.default_rng(seed)
    rows = []
    purse = {t: float(rng.uniform(300, 900)) for t in TEAMS}
    bought = {t: int(rng.integers(12, 20)) for t in TEAMS}
    for j in range(n_lots):
        base = float(rng.choice([20.0, 50.0, 100.0]))
        winner = TEAMS[j % 3] if j % 4 else None
        price = base * float(rng.uniform(1, 4)) if winner else np.nan
        for t in TEAMS:
            row = {
                "auction_year": 2024, "auction_order": j + 1,
                "playerId": f"p{j}", "team": t, "basePrice": base,
                "isPlayerOverseas": bool(j % 3 == 0),
                "remaining_purse": purse[t], "remaining_slots": 25 - bought[t],
                "players_bought": bought[t], "overseas_bought": 6,
                "predicted_mu": float(rng.normal(np.log(base) + 0.7, 0.4)),
                "predicted_sigma": 0.4, "predicted_tau": 0.3,
                "predicted_mu_effective": float(rng.normal(np.log(base) + 0.7, 0.4)),
                "auctionPrice": price,
                "auctionStatus": "sold" if winner else "unsold",
                "winner": t == winner,
            }
            for a in ROLES:
                row[f"{a}_needed"] = int(rng.integers(0, 2)) if a != "untagged" else 0
            rows.append(row)
        if winner:
            purse[winner] -= price
            bought[winner] += 1
    return pd.DataFrame(rows)


def test_replay_runs_and_returns_a_row_per_lot_and_team():
    frame = _edition()
    out = run_lookahead(frame, _tag_table(10), params=LookaheadParams(),
                        price_draws=64)
    assert len(out) == 10 * len(TEAMS)
    elig = out[out["eligible"]]
    assert (elig["ceiling"] >= 0).all()
    assert (elig["ceiling"] <= frame["remaining_purse"].max() + 1e-6).all()
    bid = elig[elig["ceiling"] > 0]
    assert np.isfinite(bid["log_markdown"]).all()


def test_replay_reads_nothing_from_later_lots():
    """Outcomes and later team states of lots after lot 5 change nothing
    at or before lot 5."""
    frame = _edition(seed=1)
    tags = _tag_table(10, seed=1)
    params = LookaheadParams()
    before = run_lookahead(frame, tags, params=params, price_draws=64)

    later = frame["auction_order"] > 5
    noisy = frame.copy()
    rng = np.random.default_rng(9)
    noisy.loc[later, "auctionPrice"] = rng.uniform(1, 5000, later.sum())
    noisy.loc[later, "winner"] = ~noisy.loc[later, "winner"]
    noisy.loc[later, "auctionStatus"] = "sold"
    noisy.loc[later, "predicted_mu_effective"] = rng.normal(0, 5, later.sum())
    noisy.loc[later, "remaining_purse"] = rng.uniform(1, 9000, later.sum())
    noisy.loc[later, "remaining_slots"] = rng.integers(0, 10, later.sum())
    noisy.loc[later, "players_bought"] = rng.integers(10, 25, later.sum())
    for a in ROLES:
        noisy.loc[later, f"{a}_needed"] = rng.integers(0, 3, later.sum())
    after = run_lookahead(noisy, tags, params=params, price_draws=64)

    cols = ["ceiling", "reservation", "value", "price_to_beat", "money_dual"]
    early = before["auction_order"] <= 5
    pd.testing.assert_frame_equal(before.loc[early, cols].reset_index(drop=True),
                                  after.loc[early, cols].reset_index(drop=True))


def test_missing_row_takes_the_next_rows_state():
    frame = _edition(seed=2)
    gap = (frame["auction_order"] == 3) & (frame["team"] == "B")
    expected = frame[(frame["auction_order"] == 4) & (frame["team"] == "B")]
    arr = EditionArrays(frame[~gap], _tag_table(10, seed=2))
    k = arr.teams.index("B")
    assert not arr.has_row[2, k]
    assert arr.purse[2, k] == pytest.approx(float(expected["remaining_purse"].iloc[0]))


def test_missing_rows_after_a_last_purchase_take_the_state_after_it():
    """A team with no row after the purchase that filled its squad has a
    full squad from then on, not the free slot it had before buying."""
    frame = _edition(seed=2)
    won = frame[frame["winner"] & (frame["auction_order"] < 9)].iloc[-1]
    team, lot = won["team"], int(won["auction_order"])
    mine = frame["team"] == team
    frame.loc[mine, "remaining_slots"] += 1 - int(won["remaining_slots"])
    gone = mine & (frame["auction_order"] > lot)
    tags = _tag_table(10, seed=2)
    full, cut = EditionArrays(frame, tags), EditionArrays(frame[~gone], tags)
    k = full.teams.index(team)
    assert cut.slots[lot - 1, k] == 1                # before the purchase
    assert (cut.slots[lot:, k] == 0).all()
    assert not cut.eligible_now(lot)[:, k].any()
    assert cut.purse[lot, k] == pytest.approx(full.purse[lot, k])
    assert cut.bought[lot, k] == full.bought[lot, k]
    needed = cut.deficit[lot - 1, k] - cut.roles[lot - 1]
    assert np.array_equal(cut.deficit[lot, k], np.maximum(needed, 0))


def test_price_to_beat_with_one_rival_is_its_value_or_base():
    frame = _edition(n_lots=3, seed=3)
    frame = frame[frame["team"].isin(["A", "B"])].copy()
    frame["predicted_sigma"] = 1e-6
    frame["predicted_tau"] = 0.0
    frame["remaining_purse"] = 5000.0
    frame["remaining_slots"] = 5
    frame["overseas_bought"] = 0
    arr = EditionArrays(frame, _tag_table(3, seed=3))
    z = np.zeros((4, 3, 2))
    a = np.zeros((4, 3))
    p = price_to_beat(arr, 0, np.array([1, 2]), z, a)
    for jj, j in enumerate([1, 2]):
        exp_b = max(arr.base[j], np.exp(arr.mu[j, arr.teams.index("B")]))
        exp_a = max(arr.base[j], np.exp(arr.mu[j, arr.teams.index("A")]))
        assert p[jj, arr.teams.index("A")] == pytest.approx(exp_b, rel=1e-4)
        assert p[jj, arr.teams.index("B")] == pytest.approx(exp_a, rel=1e-4)


def test_market_rule_and_comparison_table():
    lots = pd.DataFrame({
        "auction_order": [1, 1, 1, 2, 2],
        "team": ["A", "B", "C", "A", "B"],
        "basePrice": [50.0, 50, 50, 100, 100],
        "ceiling": [300.0, 120, 0, 80, 90],
    })
    m = market_from_ceilings(lots).set_index("auction_order")
    assert m.loc[1, "pred_buyer"] == "A" and m.loc[1, "pred_price"] == 120.0
    assert not m.loc[2, "pred_sold"]

    frame = _edition(seed=4)
    out = run_lookahead(frame, _tag_table(10, seed=4), price_draws=32)
    table = compare_with_model(out, frame)
    assert set(table.index) == {"lookahead", "effective", "intrinsic"}
    assert "price_median_abs_log_err" in table.columns


def test_lookahead_for_result_runs_each_edition():
    from types import SimpleNamespace
    from valuation_model.lookahead_replay import lookahead_for_result

    a = _edition(n_lots=6, seed=5)
    b = _edition(n_lots=6, seed=6).assign(auction_year=2025)
    preds = pd.concat([a, b], ignore_index=True)
    state = [c for c in preds.columns if c.endswith("_needed")] + ["overseas_bought"]
    training_df = preds[state].copy()
    result = {"val_predictions": preds.drop(columns=state),
              "val_dataset": SimpleNamespace(training_df=training_df)}

    archetypes = pd.DataFrame({
        "player_id": [f"p{j}" for j in range(6)],
        "opener": [True, False, False, True, False, False],
        "top_order": False, "middle_order": False, "finisher": False,
        "finger_spin": False, "wrist_spin": False,
        "batting_allrounder": False, "bowling_allrounder": False,
        "wicketkeeper": [False, True, False, False, False, False],
        "pace": [False, False, True, False, True, False],
        "RA": [False, False, True, False, False, False],
        "LA": [False, False, False, False, True, False],
    })
    rows, table = lookahead_for_result(
        result, {"lookahead": {"price_draws": 16}}, archetype_df=archetypes)
    assert sorted(rows["auction_year"].unique()) == [2024, 2025]
    assert list(table["auction_year"]) == [2024] * 3 + [2025] * 3
