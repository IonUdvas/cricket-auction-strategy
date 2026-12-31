"""
Forecasts of held-out auctions against what really happened, from the fits of
src/auction_model_run.py. A forecast is a pair (players, teams): one row per player
with chances and prices (lakh), and one per player and team with that team's
chance to raise a hand and to buy.
"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from input_creation_2.seasons import MEGA_AUCTIONS as MEGA
from valuation_model.mock_prices import attach_mock_prices, load_mock_prices
from valuation_model.war_forecast import PRICE, SIGMA, TAU, distributions, forecast, mock_miss, pool, table
from valuation_model.war_push import push_size

KEY = ["auction_year", "auction_order"]


def load_fits(folder):
    """{(auction, seed): result of auction_model.train}."""
    fits = [pickle.loads(p.read_bytes()) for p in sorted((Path(folder) / "fits").glob("*.pkl"))]
    for f in fits:
        f["teams"].attrs = {}                    # notes of the training that pandas would copy with every step
    return {f["job"]: f for f in fits}


def real_of(teams):
    """What happened to each player: name, base, paid (nan when unsold), how many teams raised a hand, share of the auction over."""
    g = teams.sort_values(KEY).groupby(KEY)
    r = g.agg(player=("playerName", "first"), base=("basePrice", "first"), paid=("auctionPrice", "max"),
              real_hands=("hands", "max"), done=("done", "first")).reset_index()
    r["paid"] = r["paid"].astype(float)
    bid = teams["observation_type"].isin(["interval", "right"])
    r["real_hands"] = bid.groupby([teams[k] for k in KEY]).sum().reindex(pd.MultiIndex.from_frame(r[KEY])).to_numpy()
    return r


def forecast_all(fits, years, *, increments, mocks=None, draws=1000, keep=None):
    """
    (players, teams) of every auction in `years`, the training runs (seeds) put
    together with the same weight. increments: the bid steps of every auction
    (bid_increments.load_increment_table); every price is moved to the nearest bid.
    mocks: {(year, lot): mock price in lakh}; how far to trust them is learned from the auctions before. keep: a dict that gets the
    simulated auctions themselves, {(year, lot): (base price, log(price / base price) or nan, hands)}.
    """
    players, teams, seen = [], [], []
    for year in years:
        runs = [f for (y, _), f in sorted(fits.items()) if y == year]
        if not runs:
            raise KeyError(f"no fit for {year}")
        miss = None
        if mocks and seen:
            past = pd.concat(seen)
            miss = mock_miss([mocks.get(k, np.nan) for k in zip(past["auction_year"], past["auction_order"])], past["paid"].fillna(past["base"]))
        t, samples = pool([forecast(f["teams"], f["numbers"], increments, draws, seed=n, mocks=mocks, miss=miss) for n, f in enumerate(runs)])
        real = real_of(runs[0]["teams"])
        if keep is not None:
            keep.update(samples)
        p = real.merge(table(samples).drop(columns="base"), on=KEY, how="left", validate="1:1")
        nobody = p["chance_sold"].isna()                       # no team could bid
        p["chance_sold"], p["chance_war"] = p["chance_sold"].fillna(0.0), p["chance_war"].fillna(0.0)
        for c in ("typical", "expected", "low", "high"):
            p[c] = p[c].where(~nobody, p["base"])
        p["chance_ten_crore"] = p["chance_ten_crore"].fillna(0.0)
        p["range_error"] = [range_error(samples[k][1], np.log(x / b)) if k in samples and np.isfinite(x) else np.nan
                            for k, x, b in zip(zip(p["auction_year"], p["auction_order"]), p["paid"], p["base"])]
        p["mock_miss"] = miss if mocks else np.nan
        players.append(p); teams.append(t); seen.append(real)
    return pd.concat(players, ignore_index=True), pd.concat(teams, ignore_index=True)


def range_error(log_price, real):
    """CRPS: how far the whole range of simulated prices is from the real one."""
    p = np.sort(log_price[~np.isnan(log_price)])
    if not len(p):
        return abs(real)
    n = len(p)
    return np.abs(p - real).mean() - ((2 * np.arange(1, n + 1) - 1 - n) * p).sum() / n ** 2


def pairs_right(yes, score):
    """One of each kind: how often the 'yes' has the higher score. 0.5 is guessing."""
    yes, score = np.asarray(yes, bool), np.asarray(score, float)
    a, b = score[yes], score[~yes]
    return np.nan if not len(a) or not len(b) else ((a[:, None] > b).mean() + (a[:, None] == b).mean() / 2)


def by_auction(p, measure):
    return float(np.nanmean([measure(g) for _, g in p.groupby("auction_year")]))


def base_and_war(p):
    """Sold players: who goes at base and who has a war."""
    s = p[p["paid"].notna() & p["chance_war"].notna()]
    war, chance = (s["paid"] > s["base"] * 1.0001).to_numpy(), s["chance_war"].to_numpy(float)
    called = chance >= 0.5
    c = np.clip(chance, 0.01, 0.99)
    return {"players": len(s), "base-price players kept at base": (~called[~war]).mean(), "wars found": called[war].mean(),
            "called right": (called == war).mean(), "wars expected": chance.sum(), "wars, real": war.sum(),
            "war above base, pairs right": by_auction(s, lambda g: pairs_right(g["paid"] > g["base"] * 1.0001, g["chance_war"])),
            "log loss": -np.log(np.where(war, c, 1 - c)).mean()}


def sold_or_not(p):
    sold, chance = p["paid"].notna().to_numpy(), p["chance_sold"].to_numpy(float)
    c = np.clip(chance, 0.01, 0.99)
    return {"players": len(p), "unsold players called unsold": (chance[~sold] < 0.5).mean(), "sold players called sold": (chance[sold] >= 0.5).mean(),
            "sold expected": chance.sum(), "sold, real": sold.sum(), "sold above unsold, pairs right": by_auction(p, lambda g: pairs_right(g["paid"].notna(), g["chance_sold"])),
            "log loss": -np.log(np.where(sold, c, 1 - c)).mean()}


OUTCOMES = ["unsold", "base price", "war"]


def outcome(p):
    """(real, forecast) of every player, 0 unsold, 1 sold at the base price, 2 a war. The forecast is the likeliest of the three."""
    sold, war = p["chance_sold"].to_numpy(float), p["chance_war"].to_numpy(float)
    ours = np.column_stack([1 - sold, sold * (1 - war), sold * war]).argmax(axis=1)
    paid, base = p["paid"].to_numpy(float), p["base"].to_numpy(float)
    return np.where(np.isnan(paid), 0, np.where(paid > base * 1.0001, 2, 1)), ours


def confusion(p):
    """Players of every auction by what really happened (rows) and what was forecast (columns)."""
    out = {}
    for year, g in p.groupby("auction_year"):
        real, ours = outcome(g)
        out[year] = pd.DataFrame([[((real == i) & (ours == j)).sum() for j in range(3)] for i in range(3)],
                                 index=pd.Index(OUTCOMES, name="real"), columns=pd.Index(OUTCOMES, name="forecast"))
    return pd.concat(out, names=["auction"])


def follow_mocks(p, mock_list, years=(2026, 2027)):
    """
    The mock auctions taken as the forecast. mock_list: one row per player and mock with
    auction_year, player, mock_price_lakh (empty when that mock did not sell him). A player is
    sold if any mock sold him, at the geometric mean of his mock prices; every other player of
    the auction is unsold in the mocks, and where he was really sold his base price stands in.
    """
    q = p[p["auction_year"].isin(years)].reset_index(drop=True)
    mock = attach_mock_prices(q[["auction_year", "player"]], load_mock_prices(mock_list), name="player")["mock_price"].to_numpy(float)
    base, sold = q["base"].to_numpy(float), np.isfinite(mock)
    price = np.where(sold, np.maximum(np.nan_to_num(mock), base), base)
    return q.assign(chance_sold=sold.astype(float), chance_war=(price > base * 1.0001).astype(float), typical=price, expected=price, low=price, high=price,
                    chance_ten_crore=(price >= 999.99).astype(float), price_in_a_war=price, range_error=np.abs(np.log(q["paid"].astype(float) / price)))


def next_to_each_other(versions, years):
    """One row per auction and method: how near its prices are. versions: {name: players}."""
    out = {}
    for name, p in versions.items():
        for y in years:
            s = p[(p["auction_year"] == y) & p["paid"].notna()]
            if len(s):
                out[y, name] = {"sold players": len(s), "price error": np.abs(np.log(s["typical"] / s["paid"])).mean(), "range error": s["range_error"].mean(),
                                "Spearman": s["expected"].corr(s["paid"], method="spearman"), "money, forecast / real": s["expected"].sum() / s["paid"].sum(),
                                "10 crore sales, forecast": s["chance_ten_crore"].sum(), "10 crore sales, real": (s["paid"] >= 999.99).sum()}
    return pd.DataFrame(out).T.sort_index(level=0, sort_remaining=False)


def difference(p, q, parts, draws=2000):
    """
    Forecast p minus forecast q on the same sold players, with the 95% interval of the difference
    when the players of every auction are drawn again at random. parts: {name: auctions}.
    """
    from scipy.stats import rankdata
    rng, need = np.random.default_rng(0), ["typical", "expected", "range_error", "paid"]
    both = p[p["paid"].notna()][[*KEY, *need]].merge(q[[*KEY, *need]], on=KEY, suffixes=("", "_q"), validate="1:1")
    off = lambda d, end: np.abs(np.log(d["typical" + end] / d["paid"])).to_numpy(float)
    rank = lambda a, b: np.corrcoef(rankdata(a), rankdata(b))[0, 1]
    out = {}
    for name, years in parts.items():
        d = [both[both["auction_year"] == y] for y in years]
        gaps = {"price error": [off(x, "") - off(x, "_q") for x in d], "range error": [(x["range_error"] - x["range_error_q"]).to_numpy(float) for x in d]}
        ranks = [(x["expected"].to_numpy(float), x["expected_q"].to_numpy(float), x["paid"].to_numpy(float)) for x in d]
        spearman = lambda pick: np.mean([rank(a[i], r[i]) - rank(b[i], r[i]) for a, b, r in ranks for i in [pick(len(r))]])
        again = lambda n: rng.integers(0, n, n)
        value = {k: (np.concatenate(g).mean(), [np.concatenate([x[again(len(x))] for x in g]).mean() for _ in range(draws)]) for k, g in gaps.items()}
        value["Spearman"] = (spearman(np.arange), [spearman(again) for _ in range(draws // 4)])
        out[name] = {k: {"difference": v, "low": np.quantile(x, 0.025), "high": np.quantile(x, 0.975)} for k, (v, x) in value.items()}
    return pd.concat({k: pd.DataFrame(v).T for k, v in out.items()})


def looks_real(p, samples):
    """Simulated auctions next to the real one: how players go, how many teams fight, and how the prices spread (crore)."""
    out = {}
    for year, g in p.groupby("auction_year"):
        keys = [k for k in zip(g["auction_year"], g["auction_order"]) if k in samples]
        price = np.array([samples[k][0] * np.exp(samples[k][1]) / 100 for k in keys])               # (players, simulated auctions)
        hands = np.array([samples[k][2] for k in keys])
        real, _ = outcome(g)
        paid, war = g["paid"].dropna() / 100, hands > 0
        rows = {"players unsold": ((len(g) - np.isfinite(price).sum(axis=0)), (real == 0).sum()), "players sold at the base price": ((np.isfinite(price) & ~war).sum(axis=0), (real == 1).sum()),
                "players in a war": (war.sum(axis=0), (real == 2).sum()), "teams that raise a hand in a war": (np.where(war, hands, 0).sum(axis=0) / np.maximum(war.sum(axis=0), 1), g.loc[real == 2, "real_hands"].mean()),
                "money spent": (np.nansum(price, axis=0), paid.sum())}
        for name, q in (("median price", 0.5), ("price, 75th percentile", 0.75), ("price, 90th percentile", 0.9), ("dearest player", 1.0)):
            rows[name] = (np.nanquantile(price, q, axis=0), paid.quantile(q))
        out[year] = pd.DataFrame({k: {"simulated": np.mean(a), "low": np.quantile(a, 0.1), "high": np.quantile(a, 0.9), "real": b} for k, (a, b) in rows.items()}).T
    return pd.concat(out, axis=1)


def spending(p, t):
    """What every team spends, forecast and real, in crore. Purses and squads are the real ones at every player."""
    t = t.assign(paid=t["auctionPrice"].astype(float).where(t["winner"].astype(bool), 0.0))
    return (t.groupby(["auction_year", "team"]).agg(forecast=("pays", "sum"), real=("paid", "sum")) / 100).unstack("auction_year").swaplevel(axis=1).sort_index(axis=1, sort_remaining=False)


def calibration(p, edges=(0, 0.2, 0.4, 0.6, 0.8, 1.0)):
    """Of the players given a chance of so much, how many were really sold, and how many of the sold ones really had a war."""
    s = p[p["paid"].notna()]
    out = {}
    for what, chance, real in (("sold", p["chance_sold"], p["paid"].notna()), ("war, if sold", s["chance_war"], s["paid"] > s["base"] * 1.0001)):
        d = pd.DataFrame({"chance given": chance.astype(float), "really happened": real.astype(float)})
        out[what] = d.groupby(pd.cut(d["chance given"], edges, include_lowest=True), observed=True).agg(**{"players": ("chance given", "size"), "chance given": ("chance given", "mean"), "really happened": ("really happened", "mean")}).rename_axis("chance")
    return pd.concat(out)


def prices(p):
    s = p[p["paid"].notna()]
    war = s["paid"] > s["base"] * 1.0001
    off = np.abs(np.log(s["typical"] / s["paid"]))
    in_war = np.abs(np.log(s["price_in_a_war"] / s["paid"]))[war] if "price_in_a_war" in s else pd.Series(dtype=float)
    return {"Spearman": by_auction(s, lambda g: g["expected"].corr(g["paid"], method="spearman")), "money, ours / real": s["expected"].sum() / s["paid"].sum(),
            "10 crore sales expected": s["chance_ten_crore"].sum(), "10 crore sales, real": (s["paid"] >= 999.99).sum(), "price error": off.mean(),
            "price error, base-price players": off[~war].mean(), "price error in a war": in_war.mean(), "range error": s["range_error"].mean()}


def ranges(p):
    """The price ranges of the sold players: how many real prices are inside, and how wide they are in crore."""
    s = p[p["paid"].notna()]
    width = (s["high"] - s["low"]) / 100
    return {"sold players": len(s), "real price inside": ((s["paid"] >= s["low"] * 0.9999) & (s["paid"] <= s["high"] * 1.0001)).mean(), "typical width, crore": width.median(), "average width, crore": width.mean()}


def range_table(versions, groups):
    """`ranges` of every method in versions ({name: players}) for every group of auctions ({name: years}) it has forecast in full."""
    out = {(group, name): ranges(p[p["auction_year"].isin(years)]) for group, years in groups.items() for name, p in versions.items() if years and set(years) <= set(p["auction_year"])}
    return pd.DataFrame(out).T.rename_axis(["auctions", "method"])


def teams_right(p, t):
    """Who raises a hand and who buys."""
    t = t.copy().assign(bid=t["observation_type"].isin(["interval", "right"]), bought=t["winner"].astype(bool))
    t = t.merge(p[[*KEY, "paid", "chance_sold"]], on=KEY)
    g = t.groupby(KEY)
    t["place"], t["place_buys"], t["n"] = g["chance_hand"].rank(ascending=False, method="first"), g["chance_buys"].rank(ascending=False, method="first"), g["team"].transform("size")
    b, w = t[t["bid"]], t[t["bought"]]
    pairs = [pairs_right(x["bid"], x["chance_hand"]) for _, x in t.groupby(KEY)]
    each = t[t["paid"].notna()].groupby(KEY).agg(ours=("chance_hand", "sum"), real=("bid", "sum"), sold=("chance_sold", "first"))
    low = t["chance_hand"] < 0.05
    return {"real bidders in our top 3": (b["place"] <= 3).mean(), "... by guessing": np.minimum(3 / b["n"], 1).mean(), "buyer in our top 3": (w["place_buys"] <= 3).mean(),
            "... by guessing ": np.minimum(3 / w["n"], 1).mean(), "bidder above non-bidder, pairs right": np.nanmean(pairs),
            "teams we give under 5%: how many bid": t.loc[low, "bid"].mean(), "hands per sold player, ours": each["ours"].sum() / each["sold"].sum(), "hands per sold player, real": each["real"].mean()}


def split(p):
    mega = p["auction_year"].isin(MEGA)
    return {"mini auctions": p[~mega], "mega auctions": p[mega]}


def compare(versions, measure, teams=False):
    """One column per version, mini and mega apart. versions: {name: (players, teams)}."""
    out = {}
    for name, (p, t) in versions.items():
        for kind, part in split(p).items():
            if len(part):
                out[kind, name] = measure(part, t[t["auction_year"].isin(part["auction_year"].unique())]) if teams else measure(part)
    d = pd.DataFrame(out)
    return d.reindex(columns=[c for k in ("mini auctions", "mega auctions") for c in d.columns if c[0] == k])


def at_base(p):
    """The simplest forecast there is, to compare with: every player goes at his base price."""
    base, paid = p["base"].astype(float), p["paid"].astype(float)
    return p.assign(typical=base, expected=base, chance_ten_crore=(base >= 999.99).astype(float), price_in_a_war=base, range_error=np.abs(np.log(paid / base)))


def learned(fits):
    """The numbers learned for every auction, averaged over the training runs."""
    rows = []
    for (year, _), f in fits.items():
        n = f["numbers"]
        kind = "mega" if year in MEGA else "mini"
        size = lambda k: push_size(k - 1.0, n["a"], n["b"], n["c"][kind])
        extra = lambda base, done=0.5: n["bar"]["p"] * (100 / base) ** n["bar"]["g"] * np.exp(n["bar"]["h"] * (done - 0.5))
        rows.append({"auction": year, "a": n["a"], "b": n["b"], "c mini": n["c"]["mini"], "c mega": n["c"]["mega"],
                     "push at 2 hands": size(2), "at 3": size(3), "at 5": size(5), "extra for a war, base 20 lakh": extra(20), "50 lakh": extra(50), "1 crore": extra(100), "2 crore": extra(200),
                     "1 crore, first player": extra(100, 0.0), "1 crore, last player": extra(100, 1.0), "keen": n["keen"], "plan share, mini": n["f"]["mini"], "plan share, mega": n["f"]["mega"],
                     "bid loss, new auction": f["history"]["bid loss, new auction"].iloc[-1]})
    return pd.DataFrame(rows).groupby("auction").mean()


def venue(fits):
    """What the home-ground numbers do, in the first training run of every auction that was saved with them."""
    rows = {y: fits[y, s]["venue"] for y, s in sorted(fits, reverse=True) if fits[y, s].get("venue")}
    return pd.DataFrame(rows).T.sort_index()


def situations(p, t):
    """Share of teams that raise a hand in each situation, ours and real."""
    t = t.assign(bid=t["observation_type"].isin(["interval", "right"]))
    over, held = t["isPlayerOverseas"].astype(float) > 0, pd.cut(t["overseas_bought"].astype(float), [-1, 4, 6, 8], labels=["0 to 4", "5 or 6", "7 or 8"])
    per = t["remaining_purse"].astype(float) / t["remaining_slots"].astype(float).clip(lower=1)
    cut = lambda x, edges, names: pd.cut(x.astype(float), edges, labels=names)
    groups = {"players short in his role": cut(t["focus_team_needed_max"], [-1, 0, 1, 2, 99], ["0", "1", "2", "3 or more"]),
              "overseas held, overseas player": held.where(over), "overseas held, Indian player": held.where(~over),
              "places left": cut(t["remaining_slots"], [-1, 1, 4, 8, 99], ["1", "2 to 4", "5 to 8", "9 or more"]),
              "money per place left": cut(per, [-1, 100, 200, 400, 1e9], ["under 1 crore", "1 to 2 crore", "2 to 4 crore", "over 4 crore"]),
              "part of the auction": cut(t["done"], [-0.1, 0.25, 0.5, 0.75, 1], ["first quarter", "second", "third", "last quarter"])}
    kind = np.where(t["auction_year"].isin(MEGA), "mega", "mini")
    out = {k: t.assign(group=g, kind=kind).dropna(subset=["group"]).groupby(["kind", "group"], observed=True).agg(ours=("chance_hand", "mean"), real=("bid", "mean"), cases=("bid", "size")).unstack("kind")
           for k, g in groups.items()}
    return pd.concat(out, names=["what", "group"]).swaplevel(axis=1).sort_index(axis=1, level=0, sort_remaining=False)


def need_in_bids(t, draws=2000):
    """
    In the recorded bids: how much more often a team bids for a sold player for every further place it
    is short of in his role, against the other teams that could bid for the same player. In
    percentage points per auction, with the 95% interval when the players are drawn again at random.
    """
    rng, out = np.random.default_rng(0), {}
    t = t[t[PRICE[0]].notna() & t.groupby(KEY)["winner"].transform("any")]
    for year, g in t.groupby("auction_year"):
        lot = g["auction_order"]
        need, bid = g["focus_team_needed_max"].astype(float), g["observation_type"].isin(["interval", "right"]).astype(float)
        need, bid = need - need.groupby(lot).transform("mean"), bid - bid.groupby(lot).transform("mean")
        above, below = (x.groupby(lot).sum().to_numpy() for x in (need * bid, need ** 2))
        again = rng.integers(0, len(above), (draws, len(above)))
        slopes = above[again].sum(axis=1) / below[again].sum(axis=1)
        out[year] = {"players": len(above), "points per place short": 100 * above.sum() / below.sum(),
                     "low": 100 * np.quantile(slopes, 0.025), "high": 100 * np.quantile(slopes, 0.975)}
    return pd.DataFrame(out).T.rename_axis("auction")


def team_distributions(t):
    """
    Every team's distribution for every player, as normals on log price: a middle
    in lakh and a spread (0.7 means that one spread up doubles the price).
    """
    d = distributions(t)
    out = t[["auction_year", "auction_order", "playerName", "team", "basePrice"]].copy()
    out.columns = ["auction", "place in the auction", "player", "team", "base price"]
    out["most it can pay"] = t["price_7"].round()
    for k in ("value", "limit", "final"):
        out[f"{k}: middle"], out[f"{k}: spread"] = np.exp(d[f"{k}_middle"]).round(1), d[f"{k}_spread"].round(3)
    out["spread shared by all teams"], out["spread of its own"] = t[TAU].round(3), t[SIGMA].round(3)
    out["chance it bids at all"], out["final: largest gap to the normal"] = t["wants_him"].round(4), d["final_gap"].round(3)
    return out.sort_values(["auction", "place in the auction", "team"])
