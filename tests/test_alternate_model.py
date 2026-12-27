"""The alternate method: bidding agent, limits, double training, prices."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from input_creation_2.archetypes import ARCHETYPE_TARGETS
from src import training as T
from src.alternate_model import CONFIG, forecast_prices, settings
from src.rl_double_training import (
    AGENT_DEFAULTS, Edition, _later_values, agent_settings, average_price, fit_follow,
    follow_of, lot_nll, role_targets, without_purse)
from valuation_model.bidding_agent import Agent, Game, simulate_rivals
from valuation_model.ceilings import simulate_market
from valuation_model.lookahead import NUM_ROLES, ROLES
from valuation_model.lookahead_backtest import market_sim


def edition(seed=0, lots=8, teams=("A", "B", "C")):
    """A small replayed auction with predictions and team states."""
    rng = np.random.default_rng(seed)
    state = {t: dict(purse=1000.0 + 200 * i, bought=14) for i, t in enumerate(teams)}
    rows = []
    for o in range(lots):
        price, buyer = float(rng.integers(20, 200)), teams[o % len(teams)]
        for t in teams:
            rows.append({
                "auction_year": 2024, "auction_order": o, "playerId": f"p{o}", "team": t,
                "basePrice": 20.0, "auctionPrice": price, "auctionStatus": "SOLD",
                "isPlayerOverseas": False, "winner": t == buyer, "could_bid": True,
                "observation_type": "right" if t == buyer else "left",
                "lower_bid": price if t == buyer else 0.01,
                "upper_bid": state[t]["purse"] if t == buyer else price + 5,
                "remaining_purse": state[t]["purse"], "players_bought": state[t]["bought"],
                "remaining_slots": 25 - state[t]["bought"], "overseas_bought": 2,
                "predicted_mu": rng.normal(4, 0.5), "predicted_sigma": 0.6,
                "predicted_tau": 0.8,
                **{f"{r}_needed": float(rng.random() < 0.3) for r in ROLES}})
        state[buyer]["purse"] -= price
        state[buyer]["bought"] += 1
    f = pd.DataFrame(rows)
    f["predicted_mu_effective"] = f["predicted_mu"]
    tags = pd.DataFrame(rng.random((lots, NUM_ROLES)) < 0.2, columns=list(ROLES),
                        index=pd.Index([f"p{o}" for o in range(lots)], name="playerId"))
    return f, tags


# ---- the bidding agent --------------------------------------------------

def game(lots=6, teams=3, purse=14.0, need=1.0):
    roles = np.zeros((lots, 1))
    roles[[1, 4]] = 1
    mu, sigma = np.full((lots, teams), np.log(4.0)), np.full((lots, teams), 0.5)
    start = dict(purse=np.full(teams, purse), slots=np.full(teams, 3.0),
                 overseas=np.full(teams, 8.0), short=np.zeros(teams),
                 deficit=np.full((teams, 1), need))
    return Game(np.ones(lots), roles, np.zeros(lots), mu, sigma, np.zeros(lots),
                mu, sigma, np.zeros(lots), start, 0.0)


def state(purse, slots, need):
    return dict(purse=[purse], slots=[slots], overseas=[8.0], short=[0.0], deficit=[[need]])


def test_simulated_teams_keep_to_purse_and_slots():
    log, beat, _ = simulate_rivals(game(), 300)
    assert (log["purse"] >= -1e-4).all() and (log["slots"] >= 0).all()
    assert (np.diff(log["purse"], axis=0) <= 1e-6).all()
    assert (beat >= 1.0).all()


def test_at_the_last_lot_with_nothing_missing_the_best_bid_is_the_value():
    agent = Agent(1, [20.0], 0.0)
    bids = np.array([[2.0, 5.0, 9.0]])
    v = agent.value_of_bids(game(), np.array([5]), state(14.0, 2.0, 0.0), bids)
    assert np.allclose(v, bids, rtol=1e-5)


def test_at_the_last_lot_a_missing_role_adds_its_penalty_to_the_bid():
    agent = Agent(1, [3.0], 0.0)
    g = game()
    g.roles[5] = 1
    v = agent.value_of_bids(g, np.array([5]), state(14.0, 2.0, 1.0), np.array([[5.0]]))
    assert v[0, 0] == pytest.approx(2.0, abs=1e-4)      # worth 2, bids 2 + 3


def test_value_behind_a_bid_rises_with_the_bid_whatever_the_network_says():
    agent = Agent(1, [20.0], 0.0)
    with torch.no_grad():
        for p in agent.net.parameters():
            p.add_(0.5 * torch.randn_like(p))
    v = agent.value_of_bids(game(), np.array([1]), state(14.0, 3.0, 1.0),
                            np.linspace(0.5, 13.5, 20)[None], clip=50)
    assert (np.diff(v[0]) > 0).all()


def exact_position_values(g, beat, penalty, grid, draws=600):
    """Backward induction for team 0 on a purse grid: W[lot, slots, need]."""
    L = len(g.base)
    W = np.zeros((L + 1, 4, 2, len(grid)))
    W[L] = grid - penalty * np.arange(2)[None, :, None]
    taste = np.random.default_rng(1).standard_normal(draws)
    for i in range(L - 1, -1, -1):
        price, v = beat[i, :draws, 0], np.exp(g.mu[i, 0] + g.sigma[i, 0] * taste)
        for need in (0, 1):
            left = max(need - int(g.roles[i, 0]), 0)
            W[i, 0, need] = W[i + 1, 0, need]
            for n in range(1, 4):
                buy = v[:, None] + np.interp(grid[None] - price[:, None], grid,
                                             W[i + 1, n - 1, left])
                buy = np.where(price[:, None] <= grid[None], buy, -np.inf)
                W[i, n, need] = np.maximum(buy, W[i + 1, n, need]).mean(axis=0)
    return W


def test_the_agent_learns_the_exact_best_policy_of_a_small_auction():
    g, grid = game(), np.linspace(0, 25, 126)
    market = simulate_rivals(g, 600)
    W = exact_position_values(g, market[1], 20.0, grid)
    learned = Agent(1, [20.0], 0.0).learn([g], [market], iterations=8, episodes=4000, steps=200)

    def error(agent):
        out = []
        for lot in (0, 2, 3):
            for purse, slots, need in ((14, 3, 1), (8, 2, 0), (6, 1, 1),
                                       (10, 2, 1), (8, 1, 0)):
                bids = np.array([2.0, 4.0, 6.0])
                left = max(need - int(g.roles[lot, 0]), 0)
                exact = (np.interp(purse, grid, W[lot + 1, slots, need])
                         - np.interp(purse - bids, grid, W[lot + 1, slots - 1, left]))
                got = agent.value_of_bids(g, np.array([lot]), state(purse, slots, need),
                                          bids[None], clip=50)[0]
                out.append(np.abs(np.log(got / exact)))
        return np.mean(out)

    assert error(learned) < 0.2
    # Tight money and last places are where bidding one's value is far off.
    assert error(learned) < 0.5 * error(Agent(1, [20.0], 0.0))


def test_config_block_and_defaults_agree():
    text = (Path(__file__).parents[1] / "configs" / "default.yaml").read_text()
    assert yaml.safe_load(text)["rl_double"] == AGENT_DEFAULTS
    with pytest.raises(ValueError, match="penalti"):
        agent_settings({"rl_double": {"penalties": 1}})


def test_later_values_use_the_training_adjustment_only():
    f, _ = edition()
    train = f.assign(predicted_mu_effective=f["predicted_mu"] + 0.2)
    held = f.assign(predicted_mu_effective=f["predicted_mu"] + 5.0)
    assert np.allclose(_later_values(train, held)[1]["predicted_mu"], f["predicted_mu"] + 0.2)


def test_the_value_network_does_not_see_the_purse():
    f, _ = edition()
    f.attrs["team_state_columns"] = ["remaining_purse", "remaining_slots"]
    assert without_purse(f).attrs["team_state_columns"] == ["remaining_slots"]
    assert f.attrs["team_state_columns"] == ["remaining_purse", "remaining_slots"]


def test_the_penalty_is_the_average_price_in_each_editions_own_money():
    f = pd.DataFrame({"auction_year": [2018, 2018, 2018, 2026], "winner": [True, True, False, True],
                      "auctionPrice": [80.0, 240.0, 8000.0, 500.0]})
    # 2018: 1% and 3% of 8,000. 2026: 4% of 12,500.
    assert average_price(f) == pytest.approx((2.0 + 4.0) / 2)


def test_role_targets_are_what_most_teams_end_with():
    f, tags = edition(lots=9)
    tags[:] = False
    tags.iloc[:, ROLES.index("opener")] = True        # everyone buys three openers
    for r in ROLES:
        f[f"{r}_needed"] = float(ARCHETYPE_TARGETS[r])
    for t, need in (("A", 0.0), ("B", 0.0), ("C", 2.0)):      # one team in three has no keeper
        f.loc[f["team"] == t, "wicketkeeper_needed"] = need
    got = dict(zip(ROLES, role_targets(f, tags)))
    assert got["opener"] == 3 and got["wicketkeeper"] == 0 and got["finisher"] == 0
    assert dict(zip(ROLES, role_targets(f, tags, share=0.5)))["wicketkeeper"] == 2


def test_a_lower_target_leaves_fewer_places_open():
    f, tags = edition()
    f["opener_needed"], f["wicketkeeper_needed"] = 2.0, 1.0
    full = np.array([float(ARCHETYPE_TARGETS[r]) for r in ROLES])
    lower = full.copy()
    lower[ROLES.index("opener")] -= 1
    lower[ROLES.index("wicketkeeper")] = 0
    make = lambda targets: Edition(f, tags, 2024, np.arange(len(f)), 18,
                                   {**AGENT_DEFAULTS, "paths": 2}, 0, targets)
    old, new = make(full).game.start["deficit"], make(lower).game.start["deficit"]
    assert (old[:, ROLES.index("opener")] == 2).all() and (new[:, ROLES.index("opener")] == 1).all()
    assert (new[:, ROLES.index("wicketkeeper")] == 0).all()
    assert np.array_equal(make(None).game.start["deficit"], old)


def test_follow_shares_by_kind_of_auction():
    curve = lambda best: [(x - best) ** 2 for x in (0.0, 0.3, 0.6, 1.0)]
    losses = pd.DataFrame([curve(0.1), curve(0.7), curve(0.7)], index=[2022, 2023, 2024],
                          columns=[0.0, 0.3, 0.6, 1.0])
    got = fit_follow(losses)
    # The mean of all three (best at 0.5) counts as one more auction.
    assert got["mega"] == pytest.approx((0.1 + 0.5) / 2, abs=0.011)
    assert got["mini"] == pytest.approx((0.7 + 0.7 + 0.5) / 3, abs=0.011)
    assert follow_of(got, 2025) == got["mega"] and follow_of(got, 2026) == got["mini"]
    assert follow_of(0.3, 2026) == 0.3


# ---- the auction with limits --------------------------------------------

def test_simulated_market_without_curves_is_market_sim():
    f, _ = edition()
    a, b = simulate_market(f, n_draws=300), market_sim(f, n_draws=300)
    assert np.allclose(a["estimate"], b["estimate"])
    assert np.allclose(a["p_contested"], b["p_contested"])


def test_identity_curves_change_nothing():
    """A team that bids its value: base is a bid, and nobody bids past his money."""
    f, _ = edition()
    c = np.repeat(np.geomspace(20, 1e5, 30)[None], len(f), axis=0)
    a, b = simulate_market(f, c, c, n_draws=300), simulate_market(f, n_draws=300)
    assert np.allclose(a["estimate"], b["estimate"], rtol=1e-6)


def test_held_out_likelihood_is_the_same_event_in_any_money():
    f, _ = edition()
    a = lot_nll(f, f["lower_bid"], f["upper_bid"])
    g = f.assign(predicted_mu_effective=f["predicted_mu_effective"] + np.log(2))
    assert lot_nll(g, 2 * f["lower_bid"], 2 * f["upper_bid"]) == pytest.approx(a, rel=1e-6)


# ---- the price ----------------------------------------------------------

def war_table(seed=0, years=(2021, 2022, 2023), lots=60):
    """What player_war_table returns: every feature noise, the price real."""
    from valuation_model.player_war import (
        MARKET_FEATURES, NETWORK_FEATURES, NETWORK_PRICE, PLAYER_FEATURES, SO_FAR_FEATURES)

    features = MARKET_FEATURES + SO_FAR_FEATURES + PLAYER_FEATURES + NETWORK_FEATURES
    rng = np.random.default_rng(seed)
    rows = []
    for y in years:
        for o in range(lots):
            up = max(rng.normal(0.2, 1.0), 0.0)
            rows.append({**{c: rng.normal() for c in features},
                         "auction_year": y, "auction_order": o, "playerId": f"p{y}{o}",
                         "base": 20.0, "price": 20.0 * np.exp(up), "sold": 1.0,
                         "contested": float(up > 0), "log_multiple": up,
                         NETWORK_PRICE: max(up + rng.normal(0, 0.3), 0.0)})
    return pd.DataFrame(rows)


def test_prices_do_not_depend_on_the_auction_being_priced():
    t = war_table()
    changed = t.copy()
    changed.loc[t["auction_year"] == 2023, ["price", "log_multiple", "contested"]] = [900.0, np.log(45.0), 1.0]
    a, b = forecast_prices(t, 2023), forecast_prices(changed, 2023)
    assert len(a) == 60
    assert np.allclose(a["price_median"], b["price_median"])
    assert (a["price_median"] >= 20.0).all()


def test_settings_are_put_back_after_a_fit():
    before = T.config["training"].get("budget_steps")
    with pytest.raises(RuntimeError):
        with settings(7):
            assert T.config["training"]["budget_steps"] == 7
            assert T.config["model"]["shared_effect"] is CONFIG["shared_effect"]
            raise RuntimeError
    assert T.config["training"].get("budget_steps") == before


def test_held_out_table_averages_the_seeds(monkeypatch):
    """One fit per seed and auction; the war model reads the mean of the runs."""
    import src.alternate_model as AM

    lots = pd.DataFrame({"auction_year": [2023, 2023, 2024], "auction_order": [0, 1, 0]})
    prep = (lots.iloc[:2], lots.iloc[2:])
    fitted, seen = [], {}

    def fit(p, seed, *_, **__):
        year = int(p[1]["auction_year"].iloc[0])
        fitted.append((seed, year))
        # The rows come back in another order for one seed.
        return f"run {seed}", p[1].assign(nn_top1=float(seed)).iloc[::-1 if seed else 1]

    monkeypatch.setattr(AM, "double_training", fit)
    monkeypatch.setattr(AM, "default_training", fit)
    monkeypatch.setattr(AM, "hold_out", lambda p, y: (None, p[0][p[0]["auction_year"] == y]))
    monkeypatch.setattr(AM.PW, "player_war_table", lambda f, network, **k: seen.update(k) or network)

    results, table = AM.held_out_table(prep, seeds=(0, 1))
    assert results == ["run 0", "run 1"]
    assert fitted == [(0, 2024), (0, 2023), (1, 2024), (1, 2023)]
    assert len(table) == 3 and (table["nn_top1"] == 0.5).all()
    assert seen == AM.WAR_PRIORS

    seen.clear()
    AM.held_out_table(prep, network="default", seeds=(0,))
    assert seen == {}                      # the default network keeps its war model


def test_config_and_code_agree_on_the_agent():
    given = yaml.safe_load((Path(__file__).parents[1] / "configs/default.yaml").read_text())["rl_double"]
    assert given["follow"] == AGENT_DEFAULTS["follow"] == {"mega": 0.0, "mini": 0.47}
