"""
Bid steps: how far above the standing bid the next bid must be, by price and season.

The replay uses them for the upper end of a team that was outbid: outbid at N, it declined to bid
N + step, so it values the player below N + step. The forecast moves every price to the nearest
bid of that auction (`nearest_bid`).

The table is a file of the inputs dataset, auction/bid_increments.csv, one row per season and band:

    season, from_lakh (inclusive), to_lakh (exclusive, blank = no end), increment_lakh, source

It was measured on the bids of each season, because the steps change: 2019 and 2026 used 20 lakh
all the way above 2 crore, 2018 and 2024 kept 20 lakh up to 10 crore.
"""

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ("season", "from_lakh", "to_lakh", "increment_lakh")


def validate_increment_table(table):
    """Check the shape of the table; returns it cleaned, or raises."""
    missing = [c for c in REQUIRED_COLUMNS if c not in table.columns]
    if missing:
        raise ValueError(f"bid increment table is missing {missing}; "
                         f"got {list(table.columns)}")

    t = table.copy()
    t["season"] = pd.to_numeric(t["season"], errors="raise").astype(int)
    for c in ("from_lakh", "to_lakh", "increment_lakh"):
        t[c] = pd.to_numeric(t[c], errors="coerce")
    t["to_lakh"] = t["to_lakh"].fillna(np.inf)

    if t["from_lakh"].isna().any() or t["increment_lakh"].isna().any():
        raise ValueError("bid increment table has a blank from_lakh or "
                         "increment_lakh")
    if (t["increment_lakh"] <= 0).any():
        raise ValueError("every increment must be positive")
    if (t["to_lakh"] <= t["from_lakh"]).any():
        raise ValueError("every band must have to_lakh > from_lakh")

    for season, g in t.sort_values("from_lakh").groupby("season"):
        starts = g["from_lakh"].to_numpy()
        ends = g["to_lakh"].to_numpy()
        if (starts[1:] < ends[:-1]).any():
            raise ValueError(f"season {season}: bands overlap")
        if (starts[1:] > ends[:-1]).any():
            raise ValueError(f"season {season}: bands leave a gap")
    return t.reset_index(drop=True)


def load_increment_table(path):
    return validate_increment_table(pd.read_csv(path))


def increment_for(table, season, amount_lakh):
    """The step above `amount_lakh` in `season`, or NaN if not covered."""
    if amount_lakh is None or pd.isna(amount_lakh):
        return np.nan
    rows = table[(table["season"] == int(season))
                 & (table["from_lakh"] <= amount_lakh)
                 & (table["to_lakh"] > amount_lakh)]
    return float(rows["increment_lakh"].iloc[0]) if len(rows) else np.nan


def increment_fn(table, season):
    """The step above an amount in `season`, as a function of the amount in lakh."""
    rows = table[table["season"] == int(season)].sort_values("from_lakh")
    if rows.empty:
        raise KeyError(f"the bid increment table has no season {season}")
    return lambda amount: increment_for(rows, season, amount)


def bids(table, season, base, top):
    """Every bid a player can get in `season`, from his base price to the first one at or above `top`, in lakh."""
    rows = table[table["season"] == int(season)].sort_values("from_lakh")
    if rows.empty:
        raise KeyError(f"the bid increment table has no season {season}")
    start, step = rows["from_lakh"].to_numpy(float), rows["increment_lakh"].to_numpy(float)
    out = [float(base)]
    while out[-1] < top:
        out.append(out[-1] + step[np.searchsorted(start, out[-1], side="right") - 1])
    return np.array(out)


def nearest_bid(table, season, base, price):
    """Prices in lakh moved to the nearest bid the auction allows; nan (unsold) stays nan."""
    price = np.array(price, float)
    sold = np.isfinite(price)
    if sold.any():
        p = price[sold]
        ladder = bids(table, season, base, p.max() - 1e-6)
        above = np.searchsorted(ladder, p - 1e-6)
        below = np.maximum(above - 1, 0)
        price[sold] = np.where(p - ladder[below] < ladder[above] - p, ladder[below], ladder[above])
    return price
