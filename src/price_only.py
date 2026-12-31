"""
The price-only network: a standard regression from a player to his price.

    log(price) = network(player facts, role tags)

It is the comparison for the valuation model and knows nothing of an auction: no
teams, no purses, no squads or needs, nobody else's place in the list, no limits
and no bidding. What it sees of a player is what the valuation model sees of him
(career, recent form, IPL record, age, capped or not, overseas or not, base price),
his previous price (last salary) and his role tags; the prices it learns from are
those of the players sold in earlier auctions. Only the home-ground numbers are
left out, because they belong to a team.

One hidden layer of 32 and squared error, like the valuation model in size, with a
penalty on large weights that does best on the earlier auctions. Money is a share of
the season's purse. How long to train is chosen on the earlier auctions, leaving out
one of them at a time. The errors it makes on those left-out
auctions are the range of its forecast. A price is never below the base price.
"""
import numpy as np
import pandas as pd
import torch

from src.auction_model_report import MEGA, range_error
from src.auction_model_run import fold
from src.training import normalise_prices, price_scale
from valuation_model.models import build_mlp
from valuation_model.scaling import BlockScaler
from valuation_model.war_forecast import shortest_range

HIDDEN, DROPOUT, RATE, SHRINK = 32, 0.1, 1e-3, 0.05        # SHRINK: penalty on the squared weights
MOST, EVERY, RUNS = 800, 25, 5              # longest training in steps, how often to look, networks averaged
THREADS = 4                                 # sums are split over the threads, so another number changes the last digits


def inputs_of(frame):
    """(player facts, role tags) the network sees."""
    return ([c for c in frame.attrs["player_feature_columns"] if not c.startswith("venue_")],
            list(frame.attrs["role_columns"]))


def players_of(frame):
    """One row per sold player, with paid and base in lakh and y = log(price), money in shares of the purse."""
    one = frame.drop_duplicates(["auction_year", "auction_order"])
    one = one[one["auctionPrice"].notna()].reset_index(drop=True)
    one.attrs = dict(frame.attrs)
    scale = price_scale(one)
    out = normalise_prices(one, scale)
    out["paid"], out["base"] = one["auctionPrice"].astype(float), one["basePrice"].astype(float)
    out["scale"], out["y"] = scale, np.log(out["paid"] * scale)
    return out


def _fit(x, y, seed, steps, look=None):
    """The network after `steps` steps, or its forecasts of `look` after every EVERY steps."""
    torch.manual_seed(seed)
    body, width = build_mlp(x.shape[1], (HIDDEN,), dropout=DROPOUT)
    net = torch.nn.Sequential(body, torch.nn.Linear(width, 1))
    torch.nn.init.zeros_(net[1].weight)
    torch.nn.init.constant_(net[1].bias, float(y.mean()))
    adam, seen = torch.optim.Adam(net.parameters(), lr=RATE), []
    for step in range(1, steps + 1):
        net.train()
        adam.zero_grad()
        size = sum(w.pow(2).sum() for w in net.parameters() if w.dim() > 1)
        (((net(x)[:, 0] - y) ** 2).mean() + SHRINK * size).backward()
        adam.step()
        if look is not None and step % EVERY == 0:
            net.eval()
            with torch.no_grad():
                seen.append(net(look)[:, 0].numpy())
    net.eval()
    return net if look is None else np.array(seen)


def _tensors(train, other):
    facts, roles = inputs_of(train)
    scaler = BlockScaler().fit(train, facts)
    return [torch.tensor(np.hstack([np.asarray(scaler.transform(f)), f[roles].to_numpy(float)]), dtype=torch.float32) for f in (train, other)]


def forecast(before, now, runs=RUNS):
    """
    before, now: rows of the earlier auctions and of the held-out one. Returns one row per sold
    player of `now` in the columns auction_model_report.prices reads, and the number of steps.
    """
    train, test = players_of(before), players_of(now)
    y, years = torch.tensor(train["y"].to_numpy(), dtype=torch.float32), train["auction_year"].to_numpy()
    left_out = np.zeros((MOST // EVERY, len(train)))
    for year in sorted(set(years)):
        a, b = years != year, years == year
        part, rest = (train[m].reset_index(drop=True) for m in (a, b))
        part.attrs = rest.attrs = train.attrs
        x, look = _tensors(part, rest)
        left_out[:, b] = np.mean([_fit(x, y[a], s, MOST, look) for s in range(runs)], axis=0)
    miss = np.array([np.mean([((row - y.numpy())[years == q] ** 2).mean() for q in sorted(set(years))]) for row in left_out])
    best = int(miss.argmin())
    errors = y.numpy() - left_out[best]
    x, look = _tensors(train, test)
    said = np.mean([_fit(x, y, s, (best + 1) * EVERY)(look)[:, 0].detach().numpy() for s in range(runs)], axis=0)
    base = test["base"].to_numpy()
    prices = np.maximum(np.exp(said[:, None] + errors) / test["scale"].to_numpy()[:, None], base[:, None])       # (players, errors)
    war = np.where(prices > base[:, None] * 1.0001, prices, np.nan)
    with np.errstate(all="ignore"):
        in_war = np.nanmedian(war, axis=1)
    low, high = np.array([shortest_range(p) for p in prices]).T
    out = pd.DataFrame({"auction_year": test["auction_year"], "auction_order": test["auction_order"], "player": test["playerName"], "base": base, "paid": test["paid"],
                        "typical": np.median(prices, axis=1), "expected": prices.mean(axis=1), "low": low, "high": high,
                        "chance_ten_crore": (prices >= 999.99).mean(axis=1), "chance_war": np.isfinite(war).mean(axis=1), "chance_sold": 1.0, "price_in_a_war": in_war})
    out["range_error"] = [range_error(np.log(p / b), np.log(x / b)) for p, b, x in zip(prices, base, out["paid"])]
    return out, (best + 1) * EVERY, pd.Series(miss, index=(np.arange(len(miss)) + 1) * EVERY)


def same_base(prep, years):
    """
    The simplest forecast with a range: what sold players with about the same base price (under 50 lakh,
    50 to 100, 100 to 200, 200 and up) went for in the earlier auctions of the same kind, mini or mega,
    as a multiple of the base price. Same columns as a forecast, as far as the price ranges need them.
    """
    one = pd.concat(prep[:2]).drop_duplicates(["auction_year", "auction_order"])
    one = one[one["auctionPrice"].notna()]
    d = pd.DataFrame({"auction_year": one["auction_year"], "auction_order": one["auction_order"], "player": one["playerName"], "base": one["basePrice"].astype(float), "paid": one["auctionPrice"].astype(float)})
    group, mega, rows = np.digitize(d["base"], [50, 100, 200]), d["auction_year"].isin(MEGA), []
    for i, r in enumerate(d.itertuples()):
        if r.auction_year in years:
            past = d[(d["auction_year"] < r.auction_year) & (mega == mega.iloc[i]) & (group == group[i])]
            prices = (past["paid"] / past["base"] * r.base).to_numpy()
            rows.append([*r[1:], np.median(prices), *shortest_range(prices)])
    return pd.DataFrame(rows, columns=[*d.columns, "typical", "low", "high"])


def forecast_all(prep, years):
    """The held-out auctions in `years`, each from the ones before it."""
    before = torch.get_num_threads()
    torch.set_num_threads(THREADS)
    try:
        return pd.concat([forecast(*fold(prep, year)[:2])[0] for year in years], ignore_index=True)
    finally:
        torch.set_num_threads(before)
