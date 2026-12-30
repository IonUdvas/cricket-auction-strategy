"""The bidding agent and the auctions it practises (valuation_model/bidding_agent.py, src/practice_auctions.py)."""

import numpy as np
import pandas as pd
import pytest
import torch

from input_creation_2.archetypes import ARCHETYPE_TARGETS
from src.practice_auctions import average_price, role_targets, without_purse
from valuation_model.bidding_agent import Agent, Game, simulate_rivals
from valuation_model.squads import NUM_ROLES, ROLES, EditionArrays, role_tables


# ---- the agent, on an auction of six players with one role ----------------

def game(lots=6, teams=3, purse=14.0, need=1.0):
    roles = np.zeros((lots, 1))
    roles[[1, 4]] = 1
    start = dict(purse=np.full(teams, purse), slots=np.full(teams, 3.0), overseas=np.full(teams, 8.0),
                 short=np.zeros(teams), deficit=np.full((teams, 1), need))
    return Game(np.ones(lots), roles, np.zeros(lots), np.full((lots, teams), np.log(4.0)), np.full((lots, teams), 0.5), np.zeros(lots), start, 0.0)


def state(purse, slots, need):
    return dict(purse=[purse], slots=[slots], overseas=[8.0], short=[0.0], deficit=[[need]])


def test_simulated_teams_keep_to_purse_and_places():
    log, beat, _ = simulate_rivals(game(), 300)
    assert (log["purse"] >= -1e-4).all() and (log["slots"] >= 0).all()
    assert (np.diff(log["purse"], axis=0) <= 1e-6).all() and (beat >= 1.0).all()


@pytest.mark.parametrize("money_weight", [1.0, 0.5])
def test_at_the_last_player_with_nothing_missing_the_plan_is_to_pay_what_money_is_worth(money_weight):
    bids = np.array([[2.0, 5.0, 9.0]])
    v = Agent(1, [20.0], 0.0, money_weight).value_of_bids(game(), np.array([5]), state(14.0, 2.0, 0.0), bids)
    assert np.allclose(v, money_weight * bids, rtol=1e-5)          # money left over is worth its weight, so a player worth 1 is bought up to 1 / weight


def test_at_the_last_player_a_missing_role_adds_its_penalty_to_the_bid():
    g = game()
    g.roles[5] = 1
    v = Agent(1, [3.0], 0.0).value_of_bids(g, np.array([5]), state(14.0, 2.0, 1.0), np.array([[5.0]]))
    assert v[0, 0] == pytest.approx(2.0, abs=1e-4)                 # worth 2, bids 2 + 3


def test_the_value_behind_a_bid_rises_with_the_bid_whatever_the_network_says():
    agent = Agent(1, [20.0], 0.0)
    with torch.no_grad():
        for p in agent.net.parameters():
            p.add_(0.5 * torch.randn_like(p))
    v = agent.value_of_bids(game(), np.array([1]), state(14.0, 3.0, 1.0), np.linspace(0.5, 13.5, 20)[None], clip=50)
    assert (np.diff(v[0]) > 0).all()


def exact_values(g, beat, penalty, grid, money_weight, draws=600):
    """Backward induction for team 0 on a grid of purses: W[player, places, need]."""
    L = len(g.base)
    W = np.zeros((L + 1, 4, 2, len(grid)))
    W[L] = money_weight * grid - penalty * np.arange(2)[None, :, None]
    taste = np.random.default_rng(1).standard_normal(draws)
    for i in range(L - 1, -1, -1):
        price, v = beat[i, :draws, 0], np.exp(g.mu[i, 0] + g.sigma[i, 0] * taste)
        for need in (0, 1):
            left = max(need - int(g.roles[i, 0]), 0)
            W[i, 0, need] = W[i + 1, 0, need]
            for n in range(1, 4):
                buy = v[:, None] + np.interp(grid[None] - price[:, None], grid, W[i + 1, n - 1, left])
                buy = np.where(price[:, None] <= grid[None], buy, -np.inf)
                W[i, n, need] = np.maximum(buy, W[i + 1, n, need]).mean(axis=0)
    return W


def test_the_agent_learns_the_exact_best_policy_of_a_small_auction():
    g, grid, weight = game(), np.linspace(0, 25, 126), 0.5
    market = simulate_rivals(g, 600)
    W = exact_values(g, market[1], 20.0, grid, weight)
    learned = Agent(1, [20.0], 0.0, weight).learn([g], [market], iterations=8, episodes=4000, steps=200)

    def error(agent):
        out, bids = [], np.array([2.0, 4.0, 6.0])
        for lot in (0, 2, 3):
            for purse, slots, need in ((14, 3, 1), (8, 2, 0), (6, 1, 1), (10, 2, 1), (8, 1, 0)):
                left = max(need - int(g.roles[lot, 0]), 0)
                exact = np.interp(purse, grid, W[lot + 1, slots, need]) - np.interp(purse - bids, grid, W[lot + 1, slots - 1, left])
                got = agent.value_of_bids(g, np.array([lot]), state(purse, slots, need), bids[None], clip=50)[0]
                out.append(np.abs(np.log(got / exact)))
        return np.mean(out)

    assert error(learned) < 0.2
    # Tight money and last places are where the agent before any learning is far off.
    assert error(learned) < 0.5 * error(Agent(1, [20.0], 0.0, weight))


# ---- the squads -----------------------------------------------------------

def edition(lots=8, teams=("A", "B", "C"), seed=0):
    """Rows of one auction: the teams buy in turn."""
    rng = np.random.default_rng(seed)
    held = {t: dict(purse=1000.0 + 200 * i, bought=14) for i, t in enumerate(teams)}
    rows = []
    for o in range(lots):
        price, buyer = float(rng.integers(20, 200)), teams[o % len(teams)]
        roles = {f"role12_{r}": float(rng.random() < 0.2) for r in ROLES}
        for t in teams:
            rows.append({"auction_year": 2024, "auction_order": o, "playerId": f"p{o}", "team": t, "basePrice": 20.0, "auctionPrice": price,
                         "isPlayerOverseas": False, "winner": t == buyer, "could_bid": True, "remaining_purse": held[t]["purse"],
                         "players_bought": held[t]["bought"], "remaining_slots": 25 - held[t]["bought"], "overseas_bought": 2,
                         "predicted_mu": rng.normal(4, 0.5), "predicted_sigma": 0.6, "predicted_tau": 0.8, **roles,
                         **{f"{r}_needed": float(rng.random() < 0.3) for r in ROLES}})
        held[buyer]["purse"] -= price
        held[buyer]["bought"] += 1
    return pd.DataFrame(rows)


def arrays(f, **kw):
    return EditionArrays(f, role_tables(f)[2024], **kw)


def test_the_most_a_team_can_pay():
    f = edition()
    a = arrays(f, min_squad_size=18)
    # 14 players held: 20 lakh kept back for each of the three places after this one.
    assert a.max_bid[0].tolist() == [1000 - 60, 1200 - 60, 1400 - 60]


def test_a_team_without_a_row_keeps_the_state_of_its_next_one():
    f = edition()
    gap = f[~((f["team"] == "B") & (f["auction_order"] == 3))]
    full, holed = arrays(f), arrays(gap)
    assert not holed.has_row[3, 1] and holed.purse[3, 1] == full.purse[3, 1] and holed.slots[3, 1] == full.slots[3, 1]


def test_after_its_last_row_a_team_has_paid_for_what_it_bought_there():
    f = edition()
    f = f[~((f["team"] == "B") & (f["auction_order"] > 4))]        # B buys player 4 and has no rows afterwards
    a = arrays(f)
    paid = f.loc[(f["auction_order"] == 4) & f["winner"], "auctionPrice"].iloc[0]
    assert a.purse[5, 1] == a.purse[4, 1] - paid and a.slots[5, 1] == a.slots[4, 1] - 1 and a.bought[5, 1] == a.bought[4, 1] + 1


def test_every_auction_has_its_own_table_of_roles():
    f = edition()
    later = f.assign(auction_year=2025, role12_opener=1.0 - f["role12_opener"])
    tables = role_tables(f, later)
    assert (tables[2024]["opener"] != tables[2025]["opener"]).all() and tables[2024].shape == (8, NUM_ROLES)


# ---- what the agent is told -----------------------------------------------

def test_the_value_network_does_not_see_the_purse():
    f = edition()
    f.attrs["team_state_columns"] = ["remaining_purse", "remaining_slots"]
    assert without_purse(f).attrs["team_state_columns"] == ["remaining_slots"]
    assert f.attrs["team_state_columns"] == ["remaining_purse", "remaining_slots"]


def test_the_penalty_is_the_average_price_in_the_money_of_each_season():
    f = pd.DataFrame({"auction_year": [2018, 2018, 2018, 2026], "winner": [True, True, False, True], "auctionPrice": [80.0, 240.0, 8000.0, 500.0]})
    assert average_price(f) == pytest.approx((2.0 + 4.0) / 2)      # 2018: 1% and 3% of 8,000 lakh. 2026: 4% of 12,500


def test_the_places_to_fill_are_what_most_teams_end_with():
    f = edition(lots=9)
    for r in ROLES:
        f[f"role12_{r}"], f[f"{r}_needed"] = float(r == "opener"), float(ARCHETYPE_TARGETS.get(r, 0))      # everyone buys three openers
    f["wicketkeeper_needed"] = f["team"].map({"A": 0.0, "B": 0.0, "C": 2.0})                               # one team in three has no keeper
    got = dict(zip(ROLES, role_targets(f, role_tables(f))))
    assert got["opener"] == 3 and got["wicketkeeper"] == 0 and got["finisher"] == 0
    assert dict(zip(ROLES, role_targets(f, role_tables(f), share=0.5)))["wicketkeeper"] == 2
