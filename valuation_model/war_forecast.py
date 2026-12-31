"""
From values to prices: every sold-or-unsold lot auctioned many times.

In one simulated auction of a player

    value    v_j = middle_j + tau * z + sigma_j * z_j        z shared by all teams, z_j each team's own
    limit    the highest price whose value is still below v_j (the bidding rule), at most what the team can pay
    war      valuation_model/war_push.play: who fights, who raises a hand, how far everyone is pushed
    price    the second-highest pushed limit in a war, the base price otherwise, unsold if no limit reaches base;
             moved to the nearest bid the auction allows

Learned here, from earlier auctions: the bar (`learn_bar`) and `keen` (`match_hands`).
"""

import numpy as np
import pandas as pd
from scipy.stats import norm

from input_creation_2.bid_increments import nearest_bid
from input_creation_2.seasons import auction_kind
from valuation_model.war_push import BAR, POINTS, bar_of, bid_step, play

PRICE, WORTH = [f"price_{j}" for j in range(POINTS)], [f"worth_{j}" for j in range(POINTS)]
STEPS = 25                     # points between the base price and the most a team can pay, at which a distribution is read
LIMIT, FINAL = [f"limit_{k}" for k in range(STEPS)], [f"final_{k}" for k in range(STEPS)]
MIDDLE, SIGMA, TAU = "predicted_mu_effective", "predicted_sigma", "predicted_tau"


def limits(g, base, z, own):
    """(N, K) log(limit / base) of the teams `g` (rows of one player), -inf below the base price; and their room (K,)."""
    value = g[MIDDLE].to_numpy(float) + g[TAU].to_numpy(float) * z[:, None] + g[SIGMA].to_numpy(float) * own
    price, worth = np.log(g[PRICE].to_numpy(float) / base), np.log(g[WORTH].to_numpy(float))
    y = np.column_stack([np.interp(value[:, j], worth[j], price[j], left=-np.inf) for j in range(len(g))])
    return y, price[:, -1]


def _lots(teams):
    """((year, lot), rows, base price, share of the auction over) of every player with a team that can bid."""
    able = teams[teams[PRICE[0]].notna()]
    for (year, lot), g in able.groupby(["auction_year", "auction_order"], sort=True):
        yield (int(year), int(lot)), g, float(g["basePrice"].iloc[0]), float(g["done"].iloc[0])


def draws_of(key, draws, K, seed=0):
    rng = np.random.default_rng([seed, *key])
    return rng.standard_normal(draws), rng.standard_normal((draws, K)), rng.gumbel(size=(draws, K))


def kind_numbers(numbers, year):
    """a, b, c, keen of the curve for this kind of auction."""
    return {"a": numbers["a"], "b": numbers["b"], "c": numbers["c"][auction_kind(year)],
            "keen": numbers.get("keen", 0.0)}


def learn_bar(teams, sold, war, draws=200):
    """
    {"p", "g", "h"} of the bar: the numbers under which who had a war and who
    went at the base price is most likely. Every auction counts the same, or the
    few mega auctions, with three times the players, would decide it. sold, war:
    per row of `teams`, whether that player was sold and whether he had a war.
    """
    rows = []
    for key, g, b, d in _lots(teams.assign(_sold=np.asarray(sold, bool), _war=np.asarray(war, bool))):
        if g["_sold"].iloc[0] and len(g) >= 2:
            z, own, _ = draws_of(key, draws, len(g))
            y = np.sort(limits(g, b, z, own)[0], axis=1)
            rows.append((key[0], b, d, g["_war"].iloc[0], y[:, -2], (y[:, -1] > -np.inf).sum()))
    if not rows:
        return BAR
    year, base, done, real, second, reached = map(np.array, zip(*rows))
    weight = 1 / pd.Series(year).map(pd.Series(year).value_counts()).to_numpy(float)
    step, best = bid_step(base) / base, (np.inf, None)
    for g in (0.0, 0.25, 0.5, 0.75, 1.0, 1.25):
        for h in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0):
            shape = (100.0 / base) ** g * np.exp(h * (done - 0.5))
            for p in (0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7, 0.8, 1.0, 1.25, 1.5):
                above = second >= np.log1p(np.maximum(p * shape, step))[:, None]
                chance = np.clip(above.sum(1) / np.maximum(reached, 1), 0.01, 0.99)
                miss = -(weight * np.log(np.where(real, chance, 1 - chance))).sum()
                if miss < best[0]:
                    best = (miss, {"p": p, "g": g, "h": h})
    return best[1]


def match_hands(teams, real_hands, numbers, draws=100, most=30.0):
    """
    keen: the number with which simulated wars of the players who really had a
    war get as many hands, on average, as the real ones. real_hands: per row
    of `teams`, 0 without a war.
    """
    ready = []
    for key, g, base, done in _lots(teams.assign(_hands=np.asarray(real_hands, float))):
        if g["_hands"].iloc[0] > 0 and len(g) >= 2:
            z, own, noise = draws_of(key, draws, len(g))
            y, room = limits(g, base, z, own)
            ready.append((y, room, bar_of(base, done, numbers.get("bar")), noise, kind_numbers(numbers, key[0]), g["_hands"].iloc[0]))
    if not ready:
        return 0.0
    real = np.mean([r[-1] for r in ready])

    def ours(keen):
        out = []
        for y, room, b, noise, n, _ in ready:
            fights, hands, _, _ = play(y, room, b, {**n, "keen": keen}, noise)
            war = fights.sum(axis=1) >= 2
            if war.any():
                out.append(hands[war].sum(axis=1).mean())
        return np.mean(out)

    low, high = 0.0, most
    if ours(low) <= real:
        return low
    for _ in range(12):
        middle = (low + high) / 2
        low, high = (middle, high) if ours(middle) > real else (low, middle)
    return (low + high) / 2


def mock_miss(mock, real):
    """How far mock prices missed the real ones in earlier auctions, as a spread in log price; None with fewer than 10."""
    mock, real = np.asarray(mock, float), np.asarray(real, float)
    ok = np.isfinite(mock) & np.isfinite(real)
    return float(np.sqrt(np.mean(np.log(mock[ok] / real[ok]) ** 2))) if ok.sum() >= 10 else None


def believe(log_price, log_mock, miss, rng):
    """
    Bayes' rule on the simulated auctions of one player. An auction that ended
    at p counts exp(-(log mock - log p)^2 / (2 miss^2)) times; one without a sale
    counts as the base price (0). Returns which auctions to keep, as many as
    before, some of them more than once. miss None: as wide as our own prices.
    """
    p = np.nan_to_num(log_price)
    spread = miss or max(p.std(), 0.2)
    w = -((log_mock - p) ** 2) / (2 * spread ** 2)
    w = np.exp(w - w.max())
    at = (np.arange(len(p)) + rng.random()) / len(p)
    return np.minimum(np.searchsorted(np.cumsum(w) / w.sum(), at), len(p) - 1)


def forecast(teams, numbers, increments, draws=1000, seed=0, mocks=None, miss=None):
    """
    Every player of `teams` auctioned `draws` times. numbers: a, b, c, keen and
    bar of auction_model.train. mocks: {(year, lot): mock price in lakh} and
    miss (mock_miss) let a mock price say which of these auctions to believe.
    increments: the auctions' bid steps (input_creation_2/bid_increments.py); every price
    is then moved to the nearest bid. None leaves the prices between two bids.
    Returns (teams, samples).
    teams:   the rows that can bid, with each team's chance to raise a hand and to buy, what it
             pays for him on average (nothing when it does not buy), and the chance that its limit (LIMIT) and its final bid (FINAL: the limit after the push it
             gets once rivals fight) reach each of STEPS prices, evenly spaced in log price from
             the base price to the most it can pay. `distributions` turns these into normals.
    samples: {(year, lot): (base, log(price / base) or nan when unsold, hands in a war or 0)}.
    """
    out, samples = [], {}
    for key, g, base, done in _lots(teams):
        z, own, noise = draws_of(key, draws, len(g), seed)
        y, room = limits(g, base, z, own)
        fights, hands, push, final = play(y, room, bar_of(base, done, numbers.get("bar")), kind_numbers(numbers, key[0]), noise)
        war, sold = fights.sum(axis=1) >= 2, (y > -np.inf).any(axis=1)
        second = np.partition(final, -2, axis=1)[:, -2] if len(g) > 1 else np.full(draws, -np.inf)
        buyer = np.where(war[:, None], final, y).argmax(axis=1)
        buys = (np.arange(len(g))[None] == buyer[:, None]) & sold[:, None]
        log_price, count, hands = np.where(war, second, np.where(sold, 0.0, np.nan)), np.where(war, hands.sum(axis=1), 0), np.where(war[:, None], hands | buys, buys)
        middle, spread = g[MIDDLE].to_numpy(float), np.hypot(g[TAU], g[SIGMA]).to_numpy(float)
        if mocks and np.isfinite(mocks.get(key, np.nan)):
            kept = believe(log_price, np.log(max(mocks[key], base) / base), miss, np.random.default_rng([seed, *key, 1]))
            log_price, count, hands, buys, y, final = log_price[kept], count[kept], hands[kept], buys[kept], y[kept], final[kept]
            value = middle + g[TAU].to_numpy(float) * z[kept, None] + g[SIGMA].to_numpy(float) * own[kept]
            middle, spread = value.mean(axis=0), value.std(axis=0)
        if increments is not None:
            log_price = np.log(nearest_bid(increments, key[0], base, base * np.exp(log_price)) / base)
        samples[key] = (base, log_price, count)
        at = np.linspace(0, 1, STEPS)[:, None, None] * room - 1e-9
        reach = np.concatenate([(x >= at).mean(axis=1) for x in (y, final)])
        pays = (buys * base * np.exp(np.nan_to_num(log_price))[:, None]).mean(axis=0)
        chances = np.vstack([hands.mean(axis=0), buys.mean(axis=0), pays, (y > -np.inf).mean(axis=0), middle, spread, reach]).T
        out.append(pd.concat([g, pd.DataFrame(chances, index=g.index, columns=["chance_hand", "chance_buys", "pays", "wants_him", "value_middle", "value_spread", *LIMIT, *FINAL])], axis=1))
    return pd.concat(out, ignore_index=True), samples


def pool(forecasts):
    """
    Several training runs as one forecast: all their simulated auctions together.
    The spread of the pooled value also holds how much the runs disagree about its
    middle: spread^2 = mean(spread^2) + variance of the middles.
    """
    teams, samples = [f[0] for f in forecasts], [f[1] for f in forecasts]
    key, mean = ["auction_year", "auction_order", "team"], ["chance_hand", "chance_buys", "pays", "wants_him", "value_middle", "value_spread", *LIMIT, *FINAL, MIDDLE, SIGMA, TAU]
    grouped = pd.concat([t[key + mean].assign(square=t["value_spread"] ** 2) for t in teams]).groupby(key)
    average = grouped[[*mean, "square"]].mean()
    average["value_spread"] = np.sqrt(average.pop("square") + grouped["value_middle"].var(ddof=0))
    together = {k: (samples[0][k][0], *(np.concatenate([s[k][j] for s in samples]) for j in (1, 2))) for k in samples[0]}
    return teams[0].drop(columns=mean).merge(average.reset_index(), on=key, validate="1:1"), together


def distributions(teams):
    """
    One normal distribution on log(price in lakh) for each team and player:
    value: middle m and spread sqrt(tau^2 + sigma^2), exactly normal for one
    model without a mock price; a mock price moves both, as in `believe`.
    limit, final: the normal closest to the simulated limits and final bids,
    fitted on their chances to reach a price (a straight line on the probit
    scale). Below the base price the team does not bid; above the most it can
    pay it stops there. gap: the largest difference between the normal's chance
    and the simulated one, at any price.
    """
    m, total = teams["value_middle"].to_numpy(float), teams["value_spread"].to_numpy(float)
    low, high = np.log(teams[PRICE[0]].to_numpy(float)), np.log(teams[PRICE[-1]].to_numpy(float))
    out = {"value_middle": m, "value_spread": total}
    for name, columns in (("limit", LIMIT), ("final", FINAL)):
        reach, fitted = teams[columns].to_numpy(float), np.full((len(teams), 3), np.nan)
        for i, p in enumerate(reach):
            x = np.linspace(low[i], high[i], STEPS)[:-1]                       # the last price is a cut, not a tail
            p = p[:-1]
            ok = (p > 0.01) & (p < 0.99)
            middle, spread = m[i], total[i]
            if ok.sum() >= 3:
                z = norm.isf(p[ok])
                w = norm.pdf(z) / np.sqrt(p[ok] * (1 - p[ok]))
                level, slope = np.linalg.lstsq(np.c_[np.ones(ok.sum()), x[ok]] * w[:, None], z * w, rcond=None)[0]
                if 0.2 < 1 / slope < 4:
                    middle, spread = -level / slope, 1 / slope
            fitted[i] = middle, spread, np.abs(norm.sf((x - middle) / spread) - p).max()
        out |= {f"{name}_middle": fitted[:, 0], f"{name}_spread": fitted[:, 1], f"{name}_gap": fitted[:, 2]}
    return pd.DataFrame(out, index=teams.index)


def shortest_range(prices, share=0.8):
    """
    (low, high): the shortest range that holds `share` of the prices, both ends among them. Short means
    a small ratio high / low, as all price errors are ratios. Many simulated sales end exactly at the
    base price. From the 10% to the 90% point such a forecast would start at the base price and still
    leave out the dearest tenth only, so it would hold about 90%. Of equally short ranges the cheapest.
    """
    x = np.sort(np.asarray(prices, float))
    k = int(np.ceil(share * len(x) - 1e-9))                 # so many prices are inside
    width = np.log(x[k - 1:] / x[:len(x) - k + 1])
    i = int(np.flatnonzero(width <= width.min() + 1e-9)[0])
    return x[i], x[i + k - 1]


def table(samples):
    """
    One row per player: chance of a sale and of a war, and prices in lakh if he is sold. The typical price
    (the median) and the ends of the range, low and high (shortest_range), are each one of the simulated prices.
    """
    at = lambda p, q: np.quantile(p, q, method="inverted_cdf")
    rows = []
    for (year, lot), (base, y, hands) in samples.items():
        sold, war = ~np.isnan(y), hands > 0
        p = base * np.exp(y[sold]) if sold.any() else np.array([base])
        low, high = shortest_range(p)
        rows.append({"auction_year": year, "auction_order": lot, "base": base, "chance_sold": sold.mean(),
                     "chance_war": war.sum() / max(sold.sum(), 1), "typical": at(p, 0.5), "expected": p.mean(),
                     "low": low, "high": high, "chance_ten_crore": (p >= 999.99).mean(),
                     "price_in_a_war": float(at(base * np.exp(y[war]), 0.5)) if war.any() else np.nan,
                     "hands_in_a_war": hands[war].mean() if war.any() else np.nan})
    return pd.DataFrame(rows)
