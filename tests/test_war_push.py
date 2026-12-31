"""Bidding wars: the push and its inverse, the likelihood, and whether training finds the numbers that made the bids."""
import numpy as np
import pandas as pd
import pytest
import torch

from valuation_model.losses import SharedEffectLikelihood
from input_creation_2.bid_increments import bids, nearest_bid, validate_increment_table
from valuation_model.war_forecast import FINAL, LIMIT, MIDDLE, PRICE, SIGMA, TAU, WORTH, believe, distributions, forecast, learn_bar, match_hands, pool, shortest_range, table
from valuation_model.war_push import (BAR, COLUMNS, POINTS, WarPushLoss, bar_of, label_rows, play, push_size, pushed, raise_hands, war_bids)


def test_push_has_an_inverse_and_stays_between_bar_and_room():
    y, room, bar = np.array([0.6, 1.0, 2.5]), np.array([3.0, 3.0, 2.6]), 0.4
    up = pushed(y, room, 1.4, bar)
    assert (up > y).all() and (up < room).all()
    np.testing.assert_allclose(pushed(up, room, -1.4, bar), y, rtol=1e-9)
    assert pushed([0.0, 0.3, 0.4, 2.0], 2.0, 1.4, bar).tolist() == [0.0, 0.3, 0.4, 2.0]           # at or below the bar, and at the most
    assert push_size(1.0, 0.0, 1.0, 2.0) == 1.0 and push_size(3.0, 0.0, 1.0, 2.0) == 1.5      # c (1 - 1/k)


def test_the_bar_is_a_percentage_that_falls_with_the_base_price():
    n = {"p": 0.4, "g": 0.5, "h": 1.0}
    np.testing.assert_allclose(np.exp(bar_of([25.0, 100.0, 400.0], 0.5, n)), [1.8, 1.4, 1.2])
    np.testing.assert_allclose(np.exp(bar_of(100.0, 1.0, n)), 1 + 0.4 * np.exp(0.5))                 # higher late in the auction
    np.testing.assert_allclose(np.exp(bar_of(20.0, 0.5, {"p": 0.0, "g": 0.0, "h": 0.0})), 1.25)       # never less than one bid step


def test_hands():
    limits, order = np.array([[1.0, 3.0, 2.0, -np.inf]] * 2), np.array([[0, 1, 2, 3], [1, 2, 0, 3]])
    assert raise_hands(limits, order).tolist() == [[True, True, True, False], [False, True, True, False]]


def test_keener_teams_speak_sooner():
    y = np.repeat(np.array([[2.0, 1.0, 1.5, 0.1]]), 4000, axis=0)
    noise = np.random.default_rng(0).gumbel(size=y.shape)
    n = [play(y, np.full(4, 4.0), 0.5, {"a": 0, "b": 1, "c": 0, "keen": k}, noise)[1].sum(axis=1).mean() for k in (0.0, 2.0, 50.0)]
    assert n[0] == pytest.approx(2 + 2 / 3, abs=0.03)              # random order: the third is heard unless it speaks after both others
    assert n[0] > n[1] > n[2] and n[2] == pytest.approx(2.0, abs=0.01)


def test_one_lot_by_hand():
    war, bar = {"a": 0.0, "b": 1.0, "c": 2.0, "keen": 0.0}, float(bar_of(100.0))
    noise = np.array([[3.0, 2.0, 1.0]])                                                              # speaking order 0, 1, 2
    after, meets = war_bids(np.array([[300.0, 200.0, 120.0]]), 100.0, np.array([[1000.0, 800.0, 900.0]]), bar, war, noise)
    want = 100 * np.exp(pushed(np.log([3.0, 2.0]), np.log([10.0, 8.0]), 1.0, bar))
    np.testing.assert_allclose(after[0], [*want, 120.0])
    np.testing.assert_allclose(meets[0], [want[1], want[0], want[0]])
    after, meets = war_bids(np.array([[300.0, 125.0, 0.0]]), 100.0, np.array([[1000.0, 800.0, 0.0]]), bar, war, noise)
    np.testing.assert_allclose(after[0], [300.0, 0.0, 0.0])                                          # one team above the bar: base price
    assert meets[0, 0] == 100.0


def test_labels():
    f = pd.DataFrame({"auction_year": 2024, "auction_order": [1, 1, 2, 2, 2, 3], "basePrice": 100.0,
                      "auctionPrice": [100.0, 100.0, 400.0, 400.0, 400.0, np.nan],
                      "observation_type": ["right", "left", "right", "interval", "left", "left"],
                      "lower": [100.0, 1.0, 400.0, 110.0, 1.0, 1.0], "upper": [900.0, 110.0, 900.0, 420.0, 420.0, 100.0], "players_completed": 1, "players_remaining": 1, "war_mega": 0.0})
    out = label_rows(f)
    assert out["upper"].tolist() == pytest.approx([900.0, 100 * (1 + BAR["p"]), 900.0, 420.0, 420.0, 100.0])
    assert out["lower"].tolist() == pytest.approx([100.0, 1.0, 400.0, 100 * (1 + BAR["p"]), 1.0, 1.0])
    assert out["war_hands"].tolist() == [0, 0, 2, 2, 2, 0]
    again = label_rows(out, {"p": 0.2, "g": 0.0, "h": 0.0})                                        # another bar on the same rows
    assert again["lower"].tolist() == pytest.approx([100.0, 1.0, 400.0, 120.0, 1.0, 1.0])
    assert again["upper"].tolist() == pytest.approx([900.0, 120.0, 900.0, 420.0, 420.0, 100.0])


def test_the_plan_share_is_learned_from_the_bids_as_they_stand():
    from src.auction_model import as_they_stand
    f = pd.DataFrame({"auction_year": 2024, "auction_order": [1, 1, 2, 2], "basePrice": 100.0, "auctionPrice": [100.0, 100.0, 400.0, 400.0],
                      "observation_type": ["right", "left", "right", "interval"], "lower": [100.0, 1.0, 400.0, 110.0], "upper": [900.0, 110.0, 900.0, 420.0],
                      "players_completed": 1, "players_remaining": 1, "war_mega": 0.0})
    f.attrs["team_state_columns"] = ["remaining_slots"]
    ruled = label_rows(label_rows(f), {"p": 0.9, "g": 0.0, "h": 0.0})
    back = as_they_stand(ruled)
    assert ruled["upper"].tolist()[1] > 110.0 and ruled["lower"].tolist()[3] > 110.0         # the war rule is in these
    assert back[["lower", "upper"]].equals(f[["lower", "upper"]]) and back.attrs == f.attrs   # and not in these


def three_players(hands, seed=0):
    rng, n = np.random.default_rng(seed), 12
    lower, upper = np.full(n, 0.01), np.full(n, 420.0)
    lower[[0, 4, 8]], upper[[0, 4, 8]] = 400.0, 2000.0          # the buyers
    lower[[1, 5]] = 380.0                                       # outbid
    war = np.zeros((n, len(COLUMNS)))
    war[:, 0], war[:, 1], war[:, 2], war[:, 3] = 100.0, bar_of(100.0), np.log(20.0), hands
    t = lambda v: torch.tensor(np.asarray(v, float))
    return dict(mu=t(np.log(250) + rng.normal(size=n)), sigma=t(np.full(n, 0.7)), tau=t(np.full(n, 0.6)), lower_bid=t(lower),
                upper_bid=t(upper), lot_index=torch.arange(3).repeat_interleave(4)), t(war)


def without_wars(a):
    return -float(SharedEffectLikelihood().lot_log_likelihood(**a).sum()) / len(a["mu"])


def test_without_a_war_bids_are_values():
    a, war = three_players(0)
    assert float(WarPushLoss()(**a, war=war)) == pytest.approx(without_wars(a), abs=1e-6)


def test_war_bids_are_read_before_the_push():
    a, war = three_players(3)
    got = float(WarPushLoss(learn_push=False, start={"a": 0.0, "b": 1.0, "c": {"mini": 1.5, "mega": 0}})(**a, war=war))
    back = lambda v: 100 * np.exp(pushed(np.log(v.numpy() / 100), np.log(20.0), -1.0, bar_of(100.0)))
    b = dict(a, lower_bid=torch.tensor(np.where(a["lower_bid"] < 1, 0.01, back(a["lower_bid"]))),
             upper_bid=torch.tensor(np.where(a["upper_bid"] == 2000, 2000.0, back(a["upper_bid"]))))      # the most he can pay stays
    assert got == pytest.approx(without_wars(b), abs=1e-6)


def auctions(L=1800, K=8, a=0.0, b=1.0, c=2.0, f=0.5, keen=4.0, seed=0):
    """Bids made by the rule itself: values -> limits -> hands -> push -> what a bid sheet would show."""
    rng = np.random.default_rng(seed)
    mu, sigma, tau = rng.normal(0.2, 0.9, (L, 1)) + rng.normal(0, 0.3, (L, K)), 0.5, 0.6
    room = np.log(rng.uniform(60, 300, (L, K)))         # wide enough that hardly any limit is cut off
    slope = rng.uniform(-0.6, 0.6, (L, K))                       # the plan: log(value / price) falls or rises with the price
    value = mu + tau * rng.normal(size=(L, 1)) + sigma * rng.normal(size=(L, K))
    y = np.minimum(value / (1 + f * slope / room), room)         # value = y + f * slope * y / room
    bar = float(bar_of(50.0))                                    # everything in base prices of 50 lakh
    fights = y >= bar
    hands = raise_hands(np.where(fights, y, -np.inf), np.argsort(-(keen * y + rng.gumbel(size=(L, K))), axis=1))
    n = hands.sum(1)
    war = fights.sum(1) >= 2
    top = np.where(fights, pushed(np.clip(y, 1e-6, None), room, push_size(np.maximum(n, 2) - 1.0, a, b, c)[:, None], bar), y)
    price = np.sort(np.where(fights, top, -np.inf), 1)[:, -2]
    winner = np.where(war, np.where(fights, top, -np.inf).argmax(1), y.argmax(1))
    lo, up = np.full((L, K), 1e-4), np.ones((L, K))
    for i in range(L):
        if war[i]:
            up[i] = np.exp(price[i]) * 1.03
            for j in np.flatnonzero(hands[i]):
                lo[i, j], up[i, j] = np.exp(min(top[i, j], price[i])) * 0.97, np.exp(min(top[i, j], price[i])) * 1.03
        elif y[i].max() >= 0:
            up[i] = np.exp(bar)
        if war[i] or y[i].max() >= 0:
            j = winner[i]
            lo[i, j], up[i, j] = (np.exp(price[i]) if war[i] else 1.0), np.exp(room[i, j])
        if war[i]:
            lo[i, hands[i]] = np.maximum(lo[i, hands[i]], np.exp(bar))
    t = lambda v: torch.tensor(np.asarray(v, float).reshape(-1))
    rule = slope[:, :, None] * np.linspace(0, 1, POINTS)
    columns = np.concatenate([np.stack([np.ones((L, K)), np.full((L, K), bar), room, np.where(war, np.maximum(n, 2), 0)[:, None].repeat(K, 1),
                                        np.zeros((L, K))], 2), rule], 2).reshape(L * K, -1)
    return dict(mu=t(mu), sigma=t(np.full((L, K), sigma)), tau=t(np.full((L, K), tau)), lower_bid=t(lo), upper_bid=t(up),
                lot_index=torch.arange(L).repeat_interleave(K), war=torch.tensor(columns))


@pytest.mark.parametrize("a,b,c,f", [(0.0, 1.0, 2.0, 0.5), (0.5, 3.0, 3.0, 0.2)])
def test_training_finds_the_numbers_that_made_the_bids(a, b, c, f):
    data = auctions(a=a, b=b, c=c, f=f)
    loss = WarPushLoss(start={"a": 0.3, "b": 2.0, "c": {"mini": 1.0, "mega": 1.0}, "f": {"mini": 0.4, "mega": 0.4}}, learn_f=True, num_nodes=24)
    best = torch.optim.LBFGS([p for p in loss.parameters() if p.requires_grad], lr=0.5, max_iter=40, line_search_fn="strong_wolfe")

    def closure():
        best.zero_grad(); value = loss(**data); value.backward()
        return value
    best.step(closure)
    got = loss.numbers()
    for rivals in (1.0, 2.0):                 # wars with more hands than three are few when keener teams speak first
        assert push_size(rivals, got["a"], got["b"], got["c"]["mini"]) == pytest.approx(push_size(rivals, a, b, c), abs=0.25)
    assert got["f"]["mini"] == pytest.approx(f, abs=0.1)


def lots(L=300, K=6, seed=0):
    rng = np.random.default_rng(seed)
    top = rng.uniform(1000, 3000, (L, K))
    grid = 50 * np.exp(np.log(top / 50)[:, :, None] * np.linspace(0, 1, POINTS))
    f = pd.DataFrame({"auction_year": 2024, "auction_order": np.repeat(np.arange(L), K), "basePrice": 50.0, "done": 0.5, "team": np.tile(np.arange(K), L),
                      MIDDLE: (np.log(50) + rng.normal(0.6, 0.9, (L, 1)) + rng.normal(0, 0.3, (L, K))).ravel(), SIGMA: 0.5, TAU: 0.6})
    f[PRICE] = grid.reshape(-1, POINTS)
    f[WORTH] = f[PRICE].to_numpy()
    return f


NUMBERS = {"a": 0.0, "b": 1.0, "c": {"mini": 1.5, "mega": 0.5}, "f": {"mini": 0, "mega": 0}, "keen": 4.0}


def test_a_forecast_adds_up():
    f = lots()
    f.loc[f["auction_order"] == 0, PRICE + WORTH] = np.nan                                           # nobody can bid: not in the forecast
    teams, samples = forecast(f, NUMBERS, None, draws=300)
    players = table(samples)
    assert len(players) == 299 and len(teams) == 299 * 6
    np.testing.assert_allclose(teams.groupby("auction_order")["chance_buys"].sum(), players["chance_sold"], atol=1e-9)
    y, hands = np.stack([v[1] for v in samples.values()]), np.stack([v[2] for v in samples.values()])
    assert y[hands > 0].min() >= bar_of(50.0) - 1e-9 and (hands[hands > 0] >= 2).all()              # a war ends above the bar
    assert set(np.unique(y[(hands == 0) & ~np.isnan(y)])) == {0.0}                                   # and without one it is the base price
    assert (teams["chance_hand"] >= teams["chance_buys"] - 1e-9).all() and (teams["wants_him"] >= teams["chance_hand"] - 1e-9).all()
    for columns in (LIMIT, FINAL):
        reach = teams[columns].to_numpy()
        assert (np.diff(reach, axis=1) <= 1e-9).all()                                                # the higher the price, the fewer reach it
        np.testing.assert_allclose(reach[:, 0], teams["wants_him"])
    assert (teams[FINAL].to_numpy() >= teams[LIMIT].to_numpy() - 1e-9).all()                         # the push only raises a bid
    louder = table(forecast(f, {**NUMBERS, "c": {"mini": 3.0, "mega": 0.5}}, None, draws=300)[1])
    np.testing.assert_allclose(louder["chance_war"], players["chance_war"])                          # the push never makes or ends a war
    assert (louder["expected"] >= players["expected"] - 1e-9).all()
    both = pool([(teams, samples), forecast(f, NUMBERS, None, draws=300, seed=1)])
    assert both[1][(2024, 5)][1].shape == (600,) and np.abs(both[0]["chance_buys"] - teams["chance_buys"]).max() < 0.15


def test_each_team_gets_one_normal():
    f = lots(L=60)
    d = distributions(forecast(f, NUMBERS, None, draws=20000)[0])
    np.testing.assert_allclose(d["value_middle"], f[MIDDLE])
    np.testing.assert_allclose(d["value_spread"], np.hypot(0.5, 0.6))
    wanted = f[MIDDLE].to_numpy() > np.log(50)                                                       # here a limit is the value itself, so its normal is known
    np.testing.assert_allclose(d["limit_middle"][wanted], f[MIDDLE][wanted], atol=0.06)
    np.testing.assert_allclose(d["limit_spread"][wanted], np.hypot(0.5, 0.6), atol=0.06)
    assert d["limit_gap"].max() < 0.02
    keen = f[MIDDLE].to_numpy() > np.log(100)
    assert (d["final_middle"][keen] > d["limit_middle"][keen]).all()                                 # the push raises the bids of a team that wants him
    louder = f.assign(**{MIDDLE: f[MIDDLE] + 1})
    both = distributions(pool([forecast(x, NUMBERS, None, draws=500) for x in (f, louder)])[0])            # two models that disagree by 1: the spread holds it
    np.testing.assert_allclose(both["value_middle"], f[MIDDLE] + 0.5)
    high = distributions(forecast(f, NUMBERS, None, draws=2000, mocks={(2024, k): 5000.0 for k in range(60)}, miss=0.5)[0])
    assert (high["value_middle"] > d["value_middle"]).mean() > 0.95 and (high["value_spread"] < d["value_spread"]).mean() > 0.95   # a dear mock raises the values and narrows them
    np.testing.assert_allclose(both["value_spread"], np.sqrt(0.5 ** 2 + 0.6 ** 2 + 0.25))


def test_a_mock_price_is_weighed_by_bayes_rule():
    rng = np.random.default_rng(0)
    ours = rng.normal(2.0, 0.6, 200000)
    kept = ours[believe(ours, 3.0, 0.8, rng)]
    precision = 1 / 0.6 ** 2 + 1 / 0.8 ** 2
    assert kept.mean() == pytest.approx((2.0 / 0.6 ** 2 + 3.0 / 0.8 ** 2) / precision, abs=0.01)
    assert kept.std() == pytest.approx(precision ** -0.5, abs=0.01)
    f = lots()
    plain, told = (table(forecast(f, NUMBERS, None, draws=300, mocks=m, miss=0.5)[1]) for m in (None, {(2024, 3): 2000.0}))
    assert told["expected"][3] > plain["expected"][3] and told["chance_sold"][3] >= plain["chance_sold"][3]
    assert (told["expected"].drop(3) == plain["expected"].drop(3)).all()


def test_hands_and_bar_are_learned():
    f = lots(L=1500)
    f["basePrice"] = np.repeat(np.random.default_rng(1).choice([20.0, 50.0, 100.0, 200.0], 1500), 6)
    f["done"] = f["auction_order"] / 1500
    f[MIDDLE] += np.log(f["basePrice"] / 50)
    f[PRICE] = f["basePrice"].to_numpy()[:, None] * (f[PRICE].to_numpy() / 50)
    f[WORTH] = f[PRICE].to_numpy()
    made = {**NUMBERS, "bar": {"p": 0.4, "g": 0.75, "h": 1.0}}
    samples = forecast(f, made, None, draws=1, seed=7)[1]                                                  # one auction of every player
    y, hands = (np.repeat([v[j][0] for v in samples.values()], 6) for j in (1, 2))
    got = learn_bar(f, ~np.isnan(y), hands > 0)
    base, done = np.array([20.0, 50.0, 200.0]), np.array([0.2, 0.5, 0.8])
    np.testing.assert_allclose(bar_of(base, done, got), bar_of(base, done, made["bar"]), atol=0.2)
    assert match_hands(f, hands, made) == pytest.approx(4.0, abs=2.0)


STEPS_OF_2024 = validate_increment_table(pd.DataFrame({"season": 2024, "from_lakh": [0, 100, 200, 1000], "to_lakh": [100, 200, 1000, None], "increment_lakh": [5, 10, 20, 25]}))


def test_a_price_goes_to_the_nearest_bid():
    np.testing.assert_allclose(bids(STEPS_OF_2024, 2024, 75, 130), [75, 80, 85, 90, 95, 100, 110, 120, 130])
    np.testing.assert_allclose(nearest_bid(STEPS_OF_2024, 2024, 50, [50, 52, 52.5, 104, 106, 211, 989, 991, 1012, 1013, np.nan]), [50, 50, 55, 100, 110, 220, 980, 1000, 1000, 1025, np.nan])
    with pytest.raises(KeyError):
        nearest_bid(STEPS_OF_2024, 2025, 50, [60])


def test_the_range_is_the_shortest_that_holds_its_share():
    assert shortest_range([1, 2, 2, 2, 2, 2, 2, 2, 2, 50]) == (2, 2)
    assert shortest_range([30] * 5 + [40, 60, 90, 200, 400]) == (30, 90)                         # half the sales at the base price
    assert shortest_range([1, 10, 11, 12, 13, 14, 15, 16, 17, 100]) == (10, 17)                  # it may leave out both ends
    assert shortest_range([1, 2, 4, 8, 16]) == (1, 8)                                            # 2 to 16 is as short: the cheaper one
    prices = np.exp(np.random.default_rng(0).normal(size=1001))
    low, high = shortest_range(prices)
    assert ((prices >= low) & (prices <= high)).sum() == 801 and high / low <= np.quantile(prices, 0.9) / np.quantile(prices, 0.1)


def test_bid_steps_move_the_prices_and_nothing_else():
    f = lots()
    (t, between), (u, stepped) = (forecast(f, NUMBERS, i, draws=300) for i in (None, STEPS_OF_2024))
    a, b = table(between), table(stepped)
    legal = bids(STEPS_OF_2024, 2024, 50, 4000)
    for c in ("typical", "low", "high"):
        assert np.isclose(b[c].to_numpy()[:, None], legal).any(axis=1).all() and not np.isclose(a[c].to_numpy()[:, None], legal).any(axis=1).all()
    assert np.abs(b["typical"] - a["typical"]).max() <= 12.5 + 1e-6                                  # at most half a step; the shortest range may move on to another one
    for c in ("chance_sold", "chance_war", "hands_in_a_war"):
        np.testing.assert_allclose(a[c], b[c])
    np.testing.assert_allclose(t[["chance_hand", "chance_buys", *LIMIT, *FINAL]], u[["chance_hand", "chance_buys", *LIMIT, *FINAL]])
